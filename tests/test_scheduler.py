import asyncio
from pathlib import Path

import pytest

from ratatosk.engine import EngineError
from ratatosk.gpuqueue import P_LLM, GpuQueue, Job
from ratatosk.models import Model
from ratatosk.scheduler import GpuBusy, Scheduler
from ratatosk.settings import Settings

MODEL = Model("m", Path("/m/a.gguf"), 1, Path("/m"))


class FakeEngine:
    url = "http://engine"

    def __init__(self, calls):
        self.calls, self.loaded, self.fail, self.running, self.stop_delay = calls, None, False, False, 0

    @property
    def pid(self):
        return 1 if self.running else None

    async def ensure(self, model, ctx, mmproj=None):
        self.calls.append(("ensure", ctx))
        self.last_mmproj = mmproj
        if self.fail:
            raise EngineError("no memory")
        self.loaded, self.running = (model, ctx), True

    async def stop(self):
        self.calls.append(("stop",))
        if self.stop_delay:  # a terminating llama-server takes a moment to release the GPU
            await asyncio.sleep(self.stop_delay)
            self.calls.append(("stopped",))
        self.loaded, self.running = None, False


class FakeComfy:
    def __init__(self, calls, pending=()):
        self.calls, self._pending = calls, list(pending)

    async def free(self):
        self.calls.append(("free",))

    async def pending(self):
        self.calls.append(("pending",))
        return self._pending.pop(0) if self._pending else 0


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


async def ok(url):
    return "ok:" + url


@pytest.fixture
async def rig():
    calls = []
    queue = GpuQueue()
    queue.start()
    clock = Clock()
    engine, comfy = FakeEngine(calls), FakeComfy(calls)

    def make(settings=None, pending=()):
        comfy._pending = list(pending)
        return Scheduler(settings or Settings(), queue, engine, comfy, clock=clock, poll_seconds=0.01)

    yield make, calls, engine, clock, queue
    await queue.stop()


async def image_ok():
    return "image"


async def test_llm_after_image_frees_comfy_first(rig):
    make, calls, *_ = rig
    s = make()
    await s.run_image(image_ok)
    calls.clear()
    assert await s.run_llm(P_LLM, MODEL, 5000, ok) == "ok:http://engine"
    assert calls == [("free",), ("ensure", 8192)]


async def test_image_after_llm_stops_engine_first(rig):
    make, calls, *_ = rig
    s = make()
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    calls.clear()

    async def handler():
        calls.append(("handler",))

    await s.run_image(handler)
    assert calls[:2] == [("stop",), ("handler",)]


async def test_llm_after_llm_does_neither(rig):
    make, calls, *_ = rig
    s = make()
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    calls.clear()
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    assert ("free",) not in calls and ("stop",) not in calls


async def test_the_models_vision_file_reaches_the_engine(rig):
    make, calls, engine, *_ = rig
    s = make()
    vision = Model("v", Path("/m/v.gguf"), 1, Path("/m"), Path("/m/mmproj.gguf"))
    await s.run_llm(P_LLM, vision, 5000, ok)
    assert engine.last_mmproj == Path("/m/mmproj.gguf")
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    assert engine.last_mmproj is None  # a text-only model is started without one


async def test_bucket_used(rig):
    make, calls, *_ = rig
    s = make()
    await s.run_llm(P_LLM, MODEL, 11280, ok)
    assert ("ensure", 16384) in calls


async def test_idle_stops_engine(rig):
    make, calls, engine, clock, _ = rig
    s = make()
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    clock.t += 29 * 60
    await s.idle_check()
    assert engine.running
    clock.t += 2 * 60
    await s.idle_check()
    assert not engine.running


async def test_a_chat_arriving_during_the_idle_stop_waits_for_it_and_the_idle_loop_survives(rig):
    make, calls, engine, clock, _ = rig
    s = make()
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    clock.t += 31 * 60
    engine.stop_delay = 0.2
    idle = asyncio.create_task(s.idle_loop(check_seconds=0.01))
    await asyncio.sleep(0.08)  # the idle stop is now in the middle of stopping the engine
    calls.clear()
    assert await s.run_llm(P_LLM, MODEL, 5000, ok) == "ok:http://engine"
    assert calls.index(("stopped",)) < calls.index(("ensure", 8192))  # the stop finished before the engine restarted
    assert calls.count(("stopped",)) == 1  # one stop, run to completion, not cut off and not repeated
    assert not idle.done()  # one interrupted check must not end idle stopping for good
    idle.cancel()


async def test_idle_loop_survives_a_failing_check(rig):
    make, calls, engine, clock, _ = rig
    s = make()
    boom = {"n": 0}
    real = s.idle_check

    async def flaky():
        boom["n"] += 1
        if boom["n"] == 1:
            raise RuntimeError("first check fails")
        await real()

    s.idle_check = flaky
    idle = asyncio.create_task(s.idle_loop(check_seconds=0.01))
    await asyncio.sleep(0.1)
    assert boom["n"] > 1 and not idle.done()
    idle.cancel()


async def test_engine_failure_fails_job_and_queue_continues(rig):
    make, calls, engine, *_ = rig
    s = make()
    engine.fail = True
    with pytest.raises(EngineError):
        await s.run_llm(P_LLM, MODEL, 5000, ok)
    engine.fail = False
    assert await s.run_llm(P_LLM, MODEL, 5000, ok) == "ok:http://engine"


async def test_image_holds_slot_until_comfy_idle(rig):
    make, calls, *_ = rig
    s = make(pending=[2, 1, 0])
    await s.run_image(image_ok)
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    assert calls.index(("ensure", 8192)) > max(i for i, c in enumerate(calls) if c == ("pending",))
    assert calls.count(("pending",)) == 3


async def test_image_wait_exceeded_raises_gpubusy(rig):
    make, calls, engine, clock, queue = rig
    s = make(Settings(image_wait_seconds=0.05))
    gate = asyncio.Event()

    async def slow(url):
        await gate.wait()

    long_job = asyncio.create_task(s.run_llm(P_LLM, MODEL, 5000, slow))
    await asyncio.sleep(0.02)
    with pytest.raises(GpuBusy):
        await s.run_image(image_ok)
    assert queue.snapshot()["pending"] == []  # the timed-out request is not left in the queue
    gate.set()
    await long_job
    assert await s.run_llm(P_LLM, MODEL, 5000, ok) == "ok:http://engine"


async def test_an_image_job_frees_the_other_image_programs_but_not_its_own():
    from ratatosk.imagebackend import ImageBackends

    class Program:
        def __init__(self, name, calls):
            self.name, self.calls = name, calls

        async def free(self):
            self.calls.append(("free", self.name))

        async def pending(self):
            return 0

    calls = []
    comfy, forge = Program("comfy", calls), Program("forge", calls)
    queue = GpuQueue()
    queue.start()
    try:
        scheduler = Scheduler(Settings(), queue, FakeEngine(calls), ImageBackends(lambda: [comfy, forge]), poll_seconds=0.01)

        async def draw():
            calls.append(("draw",))

        await scheduler.run_image(draw, backend=forge)
        assert calls == [("free", "comfy"), ("draw",)]  # ComfyUI let go before Forge started; Forge was left alone
    finally:
        await queue.stop()


async def test_a_job_the_program_has_accepted_but_not_started_still_holds_the_gpu():
    calls = []
    answers = [0, 0, 1, 0]  # idle, idle, busy, idle: the program starts a moment after it accepted the job

    class Program:
        async def free(self):
            pass

        async def pending(self):
            calls.append("pending")
            return answers.pop(0) if answers else 0

    queue = GpuQueue()
    queue.start()
    try:
        program = Program()
        scheduler = Scheduler(Settings(), queue, FakeEngine([]), program, poll_seconds=0.01)

        async def draw():
            return "ok"

        await scheduler.run_image(draw, backend=program, grace=2)
        seen = []

        async def next_job():
            seen.append(len(calls))

        await queue.submit(Job("next", P_LLM, next_job))
        assert seen == [4]  # the next job waited for the busy phase to start and finish
    finally:
        await queue.stop()


async def test_unload_stops_the_engine_at_once_but_lets_a_running_request_finish(rig):
    make, calls, engine, clock, _ = rig
    s = make()
    await s.run_llm(P_LLM, MODEL, 5000, ok)
    assert engine.running and clock.t == 0  # nowhere near the idle timeout
    gate = asyncio.Event()

    async def slow(url):
        await gate.wait()

    running = asyncio.create_task(s.run_llm(P_LLM, MODEL, 5000, slow))
    await asyncio.sleep(0.05)
    unloading = asyncio.create_task(s.unload())
    await asyncio.sleep(0.05)
    assert engine.running and not unloading.done()  # waits behind the request
    gate.set()
    await running
    assert await unloading is True and not engine.running
    assert await s.unload() is False  # nothing left to unload
