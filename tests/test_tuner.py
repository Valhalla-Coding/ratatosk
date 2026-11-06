import asyncio
from pathlib import Path

import pytest

from ratatosk import tuner
from ratatosk.db import Db
from ratatosk.engine import Engine, EngineError
from ratatosk.gpuqueue import P_LLM, GpuQueue, Job
from ratatosk.models import Model
from ratatosk.scheduler import Scheduler
from ratatosk.settings import Settings
from ratatosk.tuner import Tuner, merge, stages, typical_seconds

MODEL = Model("m", Path("/m/a.gguf"), 1, Path("/m"))


def test_a_flag_in_the_new_settings_replaces_the_same_flag_in_the_old():
    assert merge(["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"], ["--threads", "4"]) == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--threads", "4"]
    assert merge(["--threads", "2", "--flash-attn", "off"], ["--threads", "6"]) == ["--flash-attn", "off", "--threads", "6"]


def test_a_typical_request_counts_both_the_prompt_and_the_reply():
    assert typical_seconds(400, 20) == pytest.approx(10 + 15)
    assert typical_seconds(1000, 10) > typical_seconds(400, 20) - 5  # a slow reply costs more than a slow prompt does here


def test_threads_are_tried_around_this_machines_core_count_without_repeating_the_default(monkeypatch):
    monkeypatch.setattr(tuner.os, "cpu_count", lambda: 8)
    names = [[n for n, _, _ in stage] for stage in stages(4)]
    assert names == [["q8_0 cache", "q4_0 cache"], ["2 threads", "8 threads"], ["flash attention off"]]
    assert [info for _, _, info in stages(4)[0]] == [False, True]  # the compressed cache is shown, never applied by itself


def test_the_real_engine_puts_tuned_settings_after_its_own_and_replaces_what_they_override():
    argv = Engine(Settings(threads=3, engine_dir="/e")).argv(Path("/m/a.gguf"), 8192, None, ("--threads", "6", "--cache-type-k", "q8_0"))
    assert argv[argv.index("--threads") + 1] == "6" and argv.count("--threads") == 1 and argv[-2:] == ["--cache-type-k", "q8_0"]
    assert argv[argv.index("--flash-attn") + 1] == "on" and "--fit" in argv  # what was not overridden stays


class FakeEngine:
    url = "http://engine"

    def __init__(self):
        self.extra, self.calls, self.fail_extra = (), [], None

    pid = None
    loaded = None

    async def ensure(self, model, ctx, mmproj=None, extra=()):
        if self.fail_extra is not None and list(extra) == self.fail_extra:
            raise EngineError("no memory for that")
        self.extra = tuple(extra)
        self.calls.append((ctx, tuple(extra)))

    async def stop(self):
        pass

    async def count_tokens(self, text):
        return None


class FakeImages:
    async def free(self):
        pass


SPEEDS = {  # settings -> (prompt tokens/s, reply tokens/s)
    (): (400, 20), ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0"): (400, 24),
    ("--cache-type-k", "q4_0", "--cache-type-v", "q4_0"): (400, 40),  # fastest, but only ever informational
    ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--threads", "4"): (400, 30),
    ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--threads", "8"): (400, 26),
}


@pytest.fixture
async def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(tuner.os, "cpu_count", lambda: 8)
    settings = Settings(threads=2, data_dir=str(tmp_path))
    queue = GpuQueue()
    queue.start()
    engine = FakeEngine()
    scheduler = Scheduler(settings, queue, engine, FakeImages())
    db = Db(tmp_path / "t.db")

    async def bench(bucket):
        return SPEEDS.get(engine.extra, (400, 10))  # anything not listed (flash attention off) is slow

    class Rig:
        pass

    r = Rig()
    r.settings, r.queue, r.engine, r.scheduler, r.db = settings, queue, engine, scheduler, db
    r.tuner = Tuner(settings, scheduler, engine, db, lambda: [MODEL], bench=bench)
    scheduler.tuned = r.tuner.applied

    async def finish():
        for _ in range(300):
            if not r.tuner.running():
                return
            await asyncio.sleep(0.02)
        raise AssertionError("the benchmark never finished")

    r.finish = finish
    yield r
    await r.tuner.stop()
    await queue.stop()


async def test_the_search_keeps_the_best_setting_at_each_step_and_applies_only_what_is_safe_and_faster(rig):
    await rig.tuner.start(MODEL, 16384)
    await rig.finish()
    doc = rig.db.tune_get("m", 16384)
    assert doc["state"] == "done"
    names = [c["name"] for c in doc["candidates"]]
    assert names == ["default", "q8_0 cache", "q4_0 cache", "2 threads", "8 threads", "flash attention off"] or \
        names == ["default", "q8_0 cache", "q4_0 cache", "4 threads", "8 threads", "flash attention off"]
    assert doc["applied"] == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--threads", "4"]  # q4_0 was faster and was not used
    assert doc["applied_name"] == "4 threads" and "faster" in doc["message"]
    assert rig.tuner.applied("m", 16384) == tuple(doc["applied"])
    assert rig.tuner.applied("m", 32768) == tuple(doc["applied"])  # a context size nobody tuned uses the closest one that was
    flash = next(c for c in doc["candidates"] if c["name"] == "flash attention off")
    assert flash["args"][-2:] == ["--flash-attn", "off"] and "--threads" in flash["args"]  # built on the best found so far


async def test_a_gain_under_five_percent_changes_nothing(rig, monkeypatch):
    monkeypatch.setitem(SPEEDS, ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0"), (400, 20.5))
    monkeypatch.setitem(SPEEDS, ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--threads", "4"), (400, 20.4))
    monkeypatch.setitem(SPEEDS, ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--threads", "8"), (400, 20.4))
    await rig.tuner.start(MODEL, 16384)
    await rig.finish()
    doc = rig.db.tune_get("m", 16384)
    assert doc["applied"] == [] and doc["applied_name"] == "default" and rig.tuner.applied("m", 16384) == ()


async def test_a_model_that_will_not_start_with_the_default_settings_ends_the_search_with_the_reason(rig):
    rig.engine.fail_extra = []
    await rig.tuner.start(MODEL, 8192)
    await rig.finish()
    doc = rig.db.tune_get("m", 8192)
    assert doc["state"] == "error" and "no memory for that" in doc["message"] and len(doc["candidates"]) == 1


async def test_a_setting_that_fails_to_load_is_recorded_and_skipped(rig):
    rig.engine.fail_extra = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    await rig.tuner.start(MODEL, 8192)
    await rig.finish()
    doc = rig.db.tune_get("m", 8192)
    q8 = next(c for c in doc["candidates"] if c["name"] == "q8_0 cache")
    assert "no memory" in q8["error"] and doc["state"] == "done" and "q8_0" not in " ".join(doc["applied"])


async def wait_for(check, what="the condition"):
    for _ in range(400):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"never happened: {what}")


async def test_a_request_pauses_the_benchmark_and_it_carries_on_by_itself_after_a_quiet_spell(rig, monkeypatch):
    monkeypatch.setattr(tuner, "QUIET_SECONDS", 3600)
    monkeypatch.setattr(tuner, "POLL_SECONDS", 0.02)
    hold = asyncio.Event()
    original = rig.tuner._bench

    async def gated(bucket):
        if rig.engine.extra and not hold.is_set():  # the first setting after the default holds until a request cuts in
            await asyncio.sleep(30)
        return await original(bucket)

    rig.tuner._bench = gated
    await rig.tuner.start(MODEL, 8192)
    await wait_for(lambda: (rig.db.tune_get("m", 8192) or {"candidates": []})["candidates"], "the default was measured")
    await rig.queue.submit(Job("chat", P_LLM, lambda: asyncio.sleep(0)))  # a real request arrives
    await wait_for(lambda: rig.db.tune_get("m", 8192)["state"] == "paused", "it paused")
    doc = rig.db.tune_get("m", 8192)
    assert [c["name"] for c in doc["candidates"]] == ["default"] and "carries on after" in doc["message"]
    assert rig.tuner.running() and rig.tuner.state["current"] == "waiting for a quiet moment"  # still on, just waiting
    hold.set()
    monkeypatch.setattr(tuner, "QUIET_SECONDS", 0)  # the quiet spell is over
    before = len(rig.engine.calls)
    await rig.finish()
    doc = rig.db.tune_get("m", 8192)
    assert doc["state"] == "done" and len(doc["candidates"]) == 6
    assert all(call[1] != () for call in rig.engine.calls[before:])  # the default was not measured a second time


async def test_stop_ends_a_paused_benchmark_for_good(rig, monkeypatch):
    monkeypatch.setattr(tuner, "QUIET_SECONDS", 3600)
    monkeypatch.setattr(tuner, "POLL_SECONDS", 0.02)

    async def slow(bucket):
        await asyncio.sleep(30)

    rig.tuner._bench = slow
    await rig.tuner.start(MODEL, 8192)
    await wait_for(lambda: rig.db.tune_get("m", 8192) and rig.db.tune_get("m", 8192)["state"] == "running" and rig.engine.calls, "measuring")
    await rig.queue.submit(Job("chat", P_LLM, lambda: asyncio.sleep(0)))
    await wait_for(lambda: rig.db.tune_get("m", 8192)["state"] == "paused", "it paused")
    await rig.tuner.stop()
    assert not rig.tuner.running() and rig.tuner.state is None
    assert rig.db.tune_get("m", 8192)["state"] == "paused" and "Stopped" in rig.db.tune_get("m", 8192)["message"]


async def test_benchmark_everything_runs_the_unfinished_models_smallest_first_and_skips_the_finished(rig):
    small, big, done = Model("small", Path("/m/s.gguf"), 10, Path("/m")), Model("big", Path("/m/b.gguf"), 99, Path("/m")), Model("done", Path("/m/d.gguf"), 5, Path("/m"))
    rig.db.tune_put({"model": "done", "bucket": 16384, "state": "done", "candidates": [], "applied": [], "applied_name": "default", "message": ""})
    todo = rig.tuner.unfinished([big, done, small], 16384)
    assert [m.id for m in todo] == ["small", "big"]
    await rig.tuner.start_many(todo, 16384)
    assert rig.tuner.state["of"] == 2
    await rig.finish()
    assert rig.db.tune_get("small", 16384)["state"] == "done" and rig.db.tune_get("big", 16384)["state"] == "done"
    assert rig.db.tune_get("done", 16384)["candidates"] == []  # left alone


async def test_switching_a_model_off_stops_its_tuned_settings_from_being_used(rig):
    await rig.tuner.start(MODEL, 16384)
    await rig.finish()
    assert rig.tuner.applied("m", 16384)
    rig.settings.tuned_off = ["m"]
    assert rig.tuner.applied("m", 16384) == ()


async def test_a_chat_request_starts_the_engine_with_the_tuned_settings(rig):
    await rig.tuner.start(MODEL, 8192)
    await rig.finish()
    rig.engine.calls.clear()
    await rig.scheduler.run_llm(1, MODEL, 5000, lambda url: asyncio.sleep(0))
    assert rig.engine.calls[-1][1] == rig.tuner.applied("m", 8192) != ()


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_the_real_speed_test_reads_the_timings_the_engine_reports(tmp_path):
    import sys
    fake = str(Path(__file__).parent / "fakes" / "fake_llama.py")
    port = free_port()
    settings = Settings(engine_port=port, data_dir=str(tmp_path))
    engine = Engine(settings, poll_seconds=0.1, argv_override=lambda m, c: [sys.executable, fake, "--model", str(m), "--ctx-size", str(c), "--port", str(port)])
    try:
        await engine.ensure(Path("/m/a.gguf"), 8192)
        assert await Tuner(settings, None, engine, None, lambda: [])._real_bench(8192) == (500.0, 25.0)
    finally:
        await engine.stop()


async def test_the_page_can_start_stop_choose_and_reset_a_benchmark(rig, aiohttp_client, tmp_path):
    from ratatosk.gateway_llm import AppContext
    from ratatosk.web import make_ui_app

    async def no_gpu():
        return None

    ctx = AppContext(rig.settings, rig.scheduler, rig.engine, rig.db, lambda: [MODEL], tuner=rig.tuner)
    client = await aiohttp_client(make_ui_app(ctx, tmp_path / "settings.json", gpu_reader=no_gpu))
    assert (await client.post("/api/tune/start", json={"model": "nope", "bucket": 8192})).status == 400
    assert (await client.post("/api/tune/start", json={"model": "m", "bucket": 1234})).status == 400
    assert (await client.post("/api/tune/start", json={"model": "m", "bucket": 8192})).status == 202
    assert (await client.post("/api/tune/start", json={"model": "m", "bucket": 16384})).status == 409  # one at a time
    await rig.finish()
    listing = await (await client.get("/api/tune")).json()
    assert listing["running"] is None and 8192 in listing["buckets"] and [r["bucket"] for r in listing["results"]] == [8192]
    chosen = await client.post("/api/tune/apply", json={"model": "m", "bucket": 8192, "name": "q4_0 cache"})  # the user picks the informational one
    assert (await chosen.json())["applied"] == ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"] and rig.tuner.applied("m", 8192)
    assert (await client.post("/api/tune/apply", json={"model": "m", "bucket": 8192, "name": "default"})).status == 200
    assert rig.tuner.applied("m", 8192) == ()
    assert (await client.post("/api/tune/apply", json={"model": "m", "bucket": 8192, "name": "no such"})).status == 404
    assert (await client.delete("/api/tune/m")).status == 200 and rig.db.tunes("m") == []


async def test_the_page_can_benchmark_everything_not_yet_done(rig, aiohttp_client, tmp_path):
    from ratatosk.gateway_llm import AppContext
    from ratatosk.web import make_ui_app

    async def no_gpu():
        return None

    ctx = AppContext(rig.settings, rig.scheduler, rig.engine, rig.db, lambda: [MODEL], tuner=rig.tuner)
    client = await aiohttp_client(make_ui_app(ctx, tmp_path / "settings.json", gpu_reader=no_gpu))
    resp = await client.post("/api/tune/start", json={"all": True, "bucket": 16384})
    assert resp.status == 202 and (await resp.json())["started"] == ["m"]
    await rig.finish()
    again = await client.post("/api/tune/start", json={"all": True, "bucket": 16384})
    assert again.status == 409 and "already" in (await again.json())["error"]  # nothing left to do
    other = await client.post("/api/tune/start", json={"all": True, "bucket": 8192})
    assert other.status == 202  # a different context size is a different job
    await rig.finish()
