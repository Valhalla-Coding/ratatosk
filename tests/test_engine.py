import json
import socket
import sys
import time
from pathlib import Path

import pytest

from ratatosk.engine import SERVER_SUFFIX, Engine, EngineError
from ratatosk.settings import Settings

FAKE = str(Path(__file__).parent / "fakes" / "fake_llama.py")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_argv(port):
    return lambda model, ctx: [sys.executable, FAKE, "--model", str(model), "--ctx-size", str(ctx), "--port", str(port)]


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    engines = []

    def make(**kwargs):
        port = free_port()
        settings = Settings(engine_port=port, data_dir=str(tmp_path))
        engine = Engine(settings, argv_override=fake_argv(port), poll_seconds=0.1, **kwargs)
        engines.append(engine)
        return engine

    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    yield make
    for e in engines:  # safety net: tests stop their engines themselves
        if e._proc and e._proc.returncode is None:
            e._proc.kill()


def test_argv_exact():
    settings = Settings(engine_dir="/e", engine_port=8081, threads=3)
    model = Path("/m/a.gguf")
    assert Engine(settings).argv(model, 16384) == [
        "/e/backend/llama-server" + SERVER_SUFFIX, "--model", str(model), "--ctx-size", "16384",
        "--host", "127.0.0.1", "--port", "8081", "--fit", "on", "--flash-attn", "on",
        "--parallel", "1", "--threads", "3",
    ]


def test_argv_with_a_vision_file():
    settings = Settings(engine_dir="/e", engine_port=8081, threads=3, image_max_tokens=1024)
    model, projector = Path("/m/a.gguf"), Path("/m/mmproj.gguf")
    plain = Engine(settings).argv(model, 16384)
    # the projector stays on the CPU by default: measured on Idun, on the GPU it halves the text speed (12.9 vs 25.1 tok/s)
    assert Engine(settings).argv(model, 16384, projector) == plain + [
        "--mmproj", str(projector), "--image-max-tokens", "1024", "--no-mmproj-offload"]
    assert "--mmproj" not in plain  # text-only models are started exactly as before
    on_gpu = Settings(engine_dir="/e", engine_port=8081, threads=3, image_max_tokens=1024, mmproj_on_gpu=True)
    assert "--no-mmproj-offload" not in Engine(on_gpu).argv(model, 16384, projector)


async def test_ensure_restarts_when_the_vision_file_changes(make_engine):
    engine = make_engine()
    try:
        await engine.ensure(Path("a.gguf"), 8192)
        pid = engine.pid
        await engine.ensure(Path("a.gguf"), 8192, Path("p.gguf"))
        assert engine.pid != pid  # the projector is part of what is loaded
        pid = engine.pid
        await engine.ensure(Path("a.gguf"), 8192, Path("p.gguf"))
        assert engine.pid == pid
    finally:
        await engine.stop()


async def test_ensure_starts_and_waits_for_health(make_engine, monkeypatch):
    monkeypatch.setenv("FAKE_START_DELAY", "1")
    engine = make_engine()
    started = time.monotonic()
    try:
        await engine.ensure(Path("a.gguf"), 8192)
        assert time.monotonic() - started >= 1
        assert engine.loaded == (Path("a.gguf"), 8192)
    finally:
        await engine.stop()


async def test_ensure_same_args_does_not_restart(make_engine):
    engine = make_engine()
    try:
        await engine.ensure(Path("a.gguf"), 8192)
        pid = engine.pid
        await engine.ensure(Path("a.gguf"), 8192)
        assert engine.pid == pid
    finally:
        await engine.stop()


async def test_ensure_new_ctx_restarts(make_engine):
    engine = make_engine()
    try:
        await engine.ensure(Path("a.gguf"), 8192)
        pid = engine.pid
        await engine.ensure(Path("a.gguf"), 16384)
        assert engine.pid != pid
        assert engine.loaded == (Path("a.gguf"), 16384)
    finally:
        await engine.stop()


async def test_ensure_failure_resets_state(make_engine, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT", "1")
    engine = make_engine()
    with pytest.raises(EngineError, match="code 1 while starting: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"):
        await engine.ensure(Path("a.gguf"), 8192)  # the engine's own reason, not only its exit code
    assert engine.loaded is None and engine.pid is None


async def test_ensure_health_timeout_fails_and_cleans_up(make_engine, monkeypatch):
    monkeypatch.setenv("FAKE_START_DELAY", "5")
    engine = make_engine(health_timeout=0.5)
    with pytest.raises(EngineError):
        await engine.ensure(Path("a.gguf"), 8192)
    assert engine.loaded is None and engine.pid is None


async def test_count_tokens(make_engine):
    engine = make_engine()
    assert await engine.count_tokens("one two three") is None  # not running
    try:
        await engine.ensure(Path("a.gguf"), 8192)
        assert await engine.count_tokens("one two three") == 3
    finally:
        await engine.stop()


async def test_count_chat_counts_what_the_template_adds(make_engine):
    engine = make_engine()
    call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "write", "arguments": "a b c d e f g h i j"}}]}
    body = {"messages": [{"role": "user", "content": "hi"}, call]}
    assert await engine.count_chat(body) is None  # not running
    try:
        await engine.ensure(Path("a.gguf"), 8192)
        assert await engine.count_chat(body) > await engine.count_tokens("hi") + 10  # the tool call's arguments count
    finally:
        await engine.stop()


async def test_stop_kills_process(make_engine):
    engine = make_engine()
    await engine.ensure(Path("a.gguf"), 8192)
    proc = engine._proc
    await engine.stop()
    assert proc.returncode is not None
    assert engine.loaded is None and engine.pid is None
    assert await engine.count_tokens("x") is None


async def test_cancelling_stop_half_way_leaves_the_dying_process_tracked(make_engine):
    import asyncio

    class Dying:
        pid, returncode = 99, None

        def __init__(self):
            self.gate = asyncio.Event()

        def terminate(self):
            pass

        async def wait(self):
            await self.gate.wait()
            self.returncode = 0

    engine = make_engine()
    proc = engine._proc = Dying()
    first = asyncio.create_task(engine.stop())
    await asyncio.sleep(0.05)
    first.cancel()  # a "drop everything" request cut the stop short
    await asyncio.gather(first, return_exceptions=True)
    assert engine._proc is proc  # still tracked, so the next start waits for it instead of racing it
    second = asyncio.create_task(engine.stop())
    await asyncio.sleep(0.05)
    assert not second.done()  # it really waits for the old process
    proc.gate.set()
    await asyncio.wait_for(second, 2)
    assert engine._proc is None
