import asyncio
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from ratatosk import problems
from ratatosk.buckets import BUCKETS, pick_bucket
from ratatosk.engine import Engine
from ratatosk.gpuqueue import P_IMAGE, P_LLM, GpuQueue, Job
from ratatosk.models import Model
from ratatosk.priority import Rank
from ratatosk.settings import Settings

RECENT_SECONDS = 600
IMAGE_HOLD_MAX_SECONDS = 1800  # a wedged ComfyUI must not hold the GPU forever


class GpuBusy(Exception):
    pass


def _as_rank(value: "Rank | int") -> Rank:
    return value if isinstance(value, Rank) else Rank(value, False, "")


class Scheduler:
    """Decides what has to move out of GPU memory before the next job runs."""

    def __init__(self, settings: Settings, queue: GpuQueue, engine: Engine, images: Any,
                 clock: Callable[[], float] = time.monotonic, poll_seconds: float = 1.0):
        self.settings, self.queue, self.engine, self.images = settings, queue, engine, images  # images: free(), and pending() / interrupt() as the default backend
        self.clock, self.poll_seconds = clock, poll_seconds
        # At start an image program may still hold memory from before, so the first text job frees it.
        self.last_kind: str | None = "image"
        self._recent: list[tuple[float, int]] = []
        self._last_activity = clock()
        self.tuned: Callable[[str, int], tuple] | None = None  # the settings a benchmark found for (model id, context size)

    def limit_bucket(self) -> int:
        return BUCKETS[-1]

    def touch(self) -> None:
        """Count now as the last time the engine was used (the idle timer starts from here)."""
        self._last_activity = self.clock()

    async def make_room(self) -> None:
        """If the last thing on the GPU was an image program, ask them all to let go before the engine starts."""
        if self.last_kind == "image":
            try:
                await self.images.free()
            except Exception as exc:  # an image program down or busy; carry on, a failed engine start will say if memory is short
                problems.note("asking the image programs to free the GPU", exc)

    async def run_llm(self, rank: "Rank | int", model: Model, needed: int, handler: Callable[[str], Awaitable[Any]],
                      prompt_tokens: int = 0) -> Any:
        rank = _as_rank(rank)

        async def run():
            now = self.clock()
            current = self.engine.loaded[1] if self.engine.loaded else None
            bucket = pick_bucket(needed, current, self._recent, now, self.limit_bucket())
            if bucket is None:
                raise ValueError("the needed context is larger than the largest bucket")
            await self.make_room()
            extra = tuple(self.tuned(model.id, bucket)) if self.tuned else ()
            try:
                await (self.engine.ensure(Path(model.path), bucket, model.mmproj, extra) if extra
                       else self.engine.ensure(Path(model.path), bucket, model.mmproj))
            except BaseException:
                self.last_kind = None
                raise
            self.last_kind = "llm"
            self._recent = [(t, n) for t, n in self._recent if now - t <= RECENT_SECONDS] + [(now, needed)]
            try:
                return await handler(self.engine.url)
            finally:
                self._last_activity = self.clock()

        return await self.queue.submit(Job(f"llm:{model.id}", rank.priority, run, preempt=rank.preempt, owner=rank.label, door=rank.door, who=rank.who, tokens=prompt_tokens))

    async def run_image(self, handler: Callable[[], Awaitable[Any]], rank: "Rank | int" = P_IMAGE, backend: Any = None, grace: float = 0) -> Any:
        """`backend` is the image door's program (anything with pending() and interrupt()); without one, `self.images` stands in."""
        rank, backend = _as_rank(rank), backend or self.images
        started = asyncio.Event()

        async def run():
            started.set()
            if self.engine.pid is not None:
                await self.engine.stop()
            free_others = getattr(self.images, "free_others", None)
            if free_others:  # another image program may be holding the memory this one needs
                await free_others(backend)
            self.last_kind = "image"
            try:
                return await handler()
            finally:
                self._last_activity = self.clock()

        async def after():
            if grace:  # the program accepted the job but may not have started it yet: give it time to show as busy
                until = self.clock() + grace
                while await backend.pending() == 0 and self.clock() < until:
                    await asyncio.sleep(self.poll_seconds)
            deadline = self.clock() + IMAGE_HOLD_MAX_SECONDS
            while await backend.pending() > 0 and self.clock() < deadline:
                await asyncio.sleep(self.poll_seconds)
            self._last_activity = self.clock()

        job = Job("image", rank.priority, run, after, preempt=rank.preempt, owner=rank.label, door=rank.door, who=rank.who, on_preempt=lambda: backend.interrupt())
        task = asyncio.ensure_future(self.queue.submit(job))
        try:
            waiter = asyncio.ensure_future(started.wait())
            done, _ = await asyncio.wait({task, waiter}, timeout=self.settings.image_wait_seconds, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if not done:
                raise GpuBusy(f"the GPU was busy for more than {self.settings.image_wait_seconds} s")
            return await task  # also raises at once if the job was dropped while it waited
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)  # leave the queue clean before reporting
            raise

    def _idle_long_enough(self) -> bool:
        return self.clock() - self._last_activity >= self.settings.idle_minutes * 60

    async def idle_check(self) -> None:
        """Stop the engine when nothing has used it for `idle_minutes`.

        The stop runs as an ordinary P_LLM job, not a preemptible P_TUNE one: a chat that arrives while the
        engine is shutting down must wait for the shutdown to finish, not cut it off half way."""
        snap = self.queue.snapshot()
        quiet = snap["running"] is None and not snap["pending"]
        if self.engine.pid is None or not quiet or not self._idle_long_enough():
            return

        async def stop_if_still_idle():
            if self._idle_long_enough():  # a job may have run between the check and this job's turn
                await self.engine.stop()

        await self.queue.submit(Job("idle-stop", P_LLM, stop_if_still_idle))

    async def unload(self) -> bool:
        """Stop the engine now, whatever the idle timer says. A running request finishes first; it is not cut off."""
        was_loaded = False

        async def stop():
            nonlocal was_loaded
            was_loaded = self.engine.pid is not None
            await self.engine.stop()

        await self.queue.submit(Job("unload", P_LLM, stop))
        return was_loaded

    async def idle_loop(self, check_seconds: float = 30) -> None:
        while True:
            await asyncio.sleep(check_seconds)
            try:
                await self.idle_check()
            except Exception as exc:  # retried at the next interval
                problems.note("unloading the idle model", exc)
