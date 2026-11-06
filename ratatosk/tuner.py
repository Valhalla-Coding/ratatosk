"""Benchmarking: find the engine settings that make a typical chat request fastest for one model at one context size.

It loads the model with a few different settings (cache type, CPU threads, flash attention), measures real speed with
a fixed prompt, and keeps the best. The search is a coordinate descent: each step varies one setting on top of the
best found so far. It runs as the lowest-priority job, so any request stops it, and it can resume where it stopped."""
import asyncio
import os
import time
from pathlib import Path
from typing import Awaitable, Callable

import aiohttp
from aiohttp import web

from ratatosk.buckets import BUCKETS
from ratatosk.engine import EngineError
from ratatosk.gpuqueue import P_TUNE, Job

TYPICAL_PROMPT, TYPICAL_REPLY = 4000, 300  # a roleplay request: long prompt, short reply; both speeds matter
BENCH_PROMPT_TOKENS, BENCH_REPLY_TOKENS = 1500, 64
GAIN = 0.05  # a setting must make a typical request at least this much faster to be applied by itself
PARAGRAPH = ("The old lighthouse keeper climbed the spiral stairs each evening, counting the iron steps as his father had taught him, "
             "and trimmed the wick while the harbour bells rang across the water. ")


def merge(base: list[str], extra: list[str]) -> list[str]:
    """Settings as flag/value pairs; a flag in `extra` replaces the same flag in `base`."""
    flags = set(extra[::2])
    kept = [x for i in range(0, len(base), 2) for x in base[i:i + 2] if base[i] not in flags]
    return kept + list(extra)


def kv(kind: str) -> list[str]:
    return ["--cache-type-k", kind, "--cache-type-v", kind]


def stages(default_threads: int) -> list[list[tuple[str, list[str], bool]]]:
    """What to try, in order: (name, settings, informational). An informational result is measured and shown but never
    applied by itself, because a speed test cannot see what it costs in quality."""
    cores = os.cpu_count() or 2
    threads = sorted({max(1, cores // 4), max(1, cores // 2), cores} - {default_threads})
    return [[("q8_0 cache", kv("q8_0"), False), ("q4_0 cache", kv("q4_0"), True)],
            [(f"{n} threads", ["--threads", str(n)], False) for n in threads],
            [("flash attention off", ["--flash-attn", "off"], False)]]


def typical_seconds(prompt_ps: float, gen_ps: float) -> float:
    return TYPICAL_PROMPT / max(prompt_ps, 0.01) + TYPICAL_REPLY / max(gen_ps, 0.01)


class Tuner:
    def __init__(self, settings, scheduler, engine, db, models_provider: Callable[[], list],
                 bench: Callable[[int], Awaitable[tuple[float, float]]] | None = None):
        self.settings, self.scheduler, self.engine, self.db, self.models = settings, scheduler, engine, db, models_provider
        self._bench = bench or self._real_bench
        self.state: dict | None = None  # what the page shows while a benchmark runs
        self._task: asyncio.Task | None = None

    # ---- applying a result at request time
    def applied(self, model_id: str, bucket: int) -> tuple:
        """The settings tuned for this model, from the closest context size that was tuned; none when the user switched it off."""
        if model_id in self.settings.tuned_off:
            return ()
        docs = [d for d in self.db.tunes(model_id) if d["applied"]]
        if not docs:
            return ()
        return tuple(min(docs, key=lambda d: abs(d["bucket"] - bucket))["applied"])

    # ---- running
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, model, bucket: int) -> None:
        if self.running():
            raise RuntimeError("a benchmark is already running")
        doc = self.db.tune_get(model.id, bucket)
        if not doc or doc["state"] == "done":  # a paused or failed one carries on; a finished one starts over
            doc = {"model": model.id, "bucket": bucket, "candidates": [], "applied": [], "applied_name": "default"}
        doc.update(state="running", message="Waiting for the GPU to be free.")
        self.db.tune_put(doc)
        self.state = {"model": model.id, "bucket": bucket, "current": "waiting", "done": len(doc["candidates"]),
                      "total": 1 + sum(len(s) for s in stages(self.settings.threads))}
        self._task = asyncio.ensure_future(self._job(model, bucket, doc))

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _job(self, model, bucket: int, doc: dict) -> None:
        try:
            await self.scheduler.queue.submit(Job(f"tune:{model.id}", P_TUNE, lambda: self._search(model, bucket, doc)))
        except asyncio.CancelledError:
            doc.update(state="paused", message="A request came in, or you stopped it. Start again to carry on from here.")
        except Exception as exc:  # ponytail: the message is shown in the benchmark window
            doc.update(state="error", message=str(exc))
        finally:
            self.db.tune_put(doc)
            self.state = None
            self.scheduler.touch()  # the idle timer starts from the end of the benchmark

    async def _search(self, model, bucket: int, doc: dict) -> None:
        done = {c["name"]: c for c in doc["candidates"]}
        total = self.state["total"] if self.state else 0

        async def get(name: str, args: list[str], informational: bool) -> dict:
            if name not in done:
                if self.state:
                    self.state.update(current=name, done=len(done), total=total)
                doc["message"] = f"Measuring: {name}."
                done[name] = {"name": name, "args": args, "informational": informational, **await self._measure(model, bucket, args)}
                doc["candidates"] = list(done.values())
                self.db.tune_put(doc)
            return done[name]

        await self.scheduler.make_room()
        base = await get("default", [], False)
        if base.get("error"):
            doc.update(state="error", message="The model would not start even with the default settings: " + base["error"])
            return
        best_args, best = [], base
        for stage in stages(self.settings.threads):
            winner = best
            for name, variation, informational in stage:
                c = await get(name, merge(best_args, variation), informational)
                if not c.get("error") and not informational and c["typical_s"] < winner["typical_s"]:
                    winner = c
            best, best_args = winner, winner["args"]
        gained = best["typical_s"] <= base["typical_s"] * (1 - GAIN)
        doc.update(state="done", applied=best["args"] if gained else [], applied_name=best["name"] if gained else "default",
                   message=(f"{best['name']} makes a typical request {100 * (1 - best['typical_s'] / base['typical_s']):.0f}% faster; it is now in use."
                            if gained else "Nothing beat the default by enough to change it."))

    async def _measure(self, model, bucket: int, args: list[str]) -> dict:
        started = time.monotonic()
        try:
            await self.engine.ensure(Path(model.path), bucket, model.mmproj, tuple(args))
        except EngineError as exc:
            return {"error": str(exc)}
        load_s = time.monotonic() - started
        try:
            prompt_ps, gen_ps = await self._bench(bucket)
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError, TypeError) as exc:
            return {"error": f"the speed test failed: {type(exc).__name__}"}
        return {"load_s": round(load_s, 1), "prompt_ps": round(prompt_ps, 1), "gen_ps": round(gen_ps, 1),
                "typical_s": round(typical_seconds(prompt_ps, gen_ps), 2)}

    async def _real_bench(self, bucket: int) -> tuple[float, float]:
        """Prompt speed and reply speed of the running engine, from the timings it reports for a fixed prompt."""
        per = await self.engine.count_tokens(PARAGRAPH) or max(1, len(PARAGRAPH) // 4)
        text = (PARAGRAPH + "\n") * max(1, min(BENCH_PROMPT_TOKENS, bucket // 4) // per)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
            async def ask(prompt: str, n: int) -> dict:
                body = {"prompt": prompt, "n_predict": n, "cache_prompt": False, "temperature": 0, "ignore_eos": True, "stream": False}
                async with session.post(f"{self.engine.url}/completion", json=body) as resp:
                    resp.raise_for_status()
                    return (await resp.json())["timings"]

            await ask("Hello", 8)  # the first request pays for warming up
            t = await ask(text, BENCH_REPLY_TOKENS)
        return float(t["prompt_per_second"]), float(t["predicted_per_second"])


def add_routes(app: web.Application, ctx, settings_path) -> None:
    tuner: Tuner = ctx.tuner

    def find(model_id) -> object | None:
        return next((m for m in ctx.models_provider() if m.id == model_id), None)

    async def listing(_):
        return web.json_response({"running": tuner.state, "buckets": [b for b in BUCKETS if b <= ctx.scheduler.limit_bucket()],
                                  "results": [d for m in ctx.models_provider() for d in tuner.db.tunes(m.id)]})

    async def body_of(request: web.Request) -> dict:
        try:
            body = await request.json()
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {}

    async def start(request: web.Request):
        body = await body_of(request)
        model, bucket = find(body.get("model")), body.get("bucket")
        if model is None or bucket not in BUCKETS:
            return web.json_response({"error": "send a model id and one of the context sizes"}, status=400)
        try:
            await tuner.start(model, bucket)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"started": model.id}, status=202)

    async def stop(_):
        await tuner.stop()
        return web.json_response({})

    async def apply(request: web.Request):
        body = await body_of(request)
        doc = tuner.db.tune_get(str(body.get("model")), body.get("bucket"))
        name = body.get("name")
        pick = next((c for c in (doc or {}).get("candidates", []) if c["name"] == name and not c.get("error")), None)
        if doc is None or (name != "default" and pick is None):
            return web.json_response({"error": "no such result"}, status=404)
        doc.update(applied=[] if name == "default" else pick["args"], applied_name=name)
        tuner.db.tune_put(doc)
        return web.json_response(doc)

    async def reset(request: web.Request):
        tuner.db.tune_delete(request.match_info["model"])
        return web.json_response({})

    app.router.add_get("/api/tune", listing)
    app.router.add_post("/api/tune/start", start)
    app.router.add_post("/api/tune/stop", stop)
    app.router.add_post("/api/tune/apply", apply)
    app.router.add_delete("/api/tune/{model}", reset)
    app.on_cleanup.append(lambda _: tuner.stop())
