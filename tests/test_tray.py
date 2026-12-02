import asyncio
import sys

from ratatosk import tray


def job(name, state, seconds=3.4):
    return {"name": name, "state": state, "seconds": seconds}


def test_idle_text_names_the_loaded_model():
    assert tray.status_text({"jobs": []}, None) == "Ratatosk: idle, no model loaded"
    assert tray.status_text({"jobs": []}, ("C:/m/qwen-9b.gguf", 8192)) == "Ratatosk: idle, qwen-9b loaded"


def test_busy_text_says_what_runs_and_how_many_wait():
    snap = {"jobs": [job("llm:qwen-9b", "running"), job("image", "waiting"), job("llm:x", "waiting")]}
    assert tray.status_text(snap, None) == "Ratatosk: writing with qwen-9b (3 s), 2 waiting"
    assert tray.status_text({"jobs": [job("image", "running")]}, None) == "Ratatosk: making a picture (3 s)"


def test_text_fits_the_windows_tooltip():
    text = tray.status_text({"jobs": [job("llm:" + "x" * 300, "running")]}, None)
    assert len(text) == tray.TIP_MAX and text.endswith("…")


async def test_no_tray_library_means_no_icon(monkeypatch):
    monkeypatch.setitem(sys.modules, "pystray", None)  # import pystray now fails
    assert tray.start(asyncio.get_running_loop(), lambda: None, "http://x", lambda: "t") is None
    tray.stop(None)
