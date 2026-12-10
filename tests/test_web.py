import asyncio
import time
from pathlib import Path

import pytest

from ratatosk.db import Db
from ratatosk.gateway_llm import AppContext
from ratatosk.gpuqueue import GpuQueue, Job
from ratatosk.scheduler import Scheduler
from ratatosk.updates import Updates
from ratatosk.settings import Settings, load_settings
from ratatosk.web import make_ui_app, parse_gpu


class FakeEngine:
    loaded = None
    pid = None
    starting = None
    live = None  # what progress() reports

    async def progress(self):
        return self.live


class FakeComfy:
    async def pending(self):
        return 0


class FakeBackend(FakeComfy):
    def __init__(self, route):
        self.route = route


async def fake_gpu():
    return {"used_mb": 100, "total_mb": 8192}


@pytest.fixture
async def rig(tmp_path, aiohttp_client):
    settings = Settings(data_dir=str(tmp_path))
    queue = GpuQueue()
    queue.start()
    engine, comfy = FakeEngine(), FakeComfy()
    ctx = AppContext(settings, Scheduler(settings, queue, engine, comfy), engine, Db(tmp_path / "r.db"), lambda: [],
                     {8188: FakeBackend(settings.routes[2])}, Updates(settings, None, "abc1234 2026-11-06"))
    path = tmp_path / "settings.json"

    class Rig:
        pass

    r = Rig()
    r.settings, r.engine, r.path, r.db, r.queue = settings, engine, path, ctx.db, queue
    r.client = await aiohttp_client(make_ui_app(ctx, path, gpu_reader=fake_gpu))
    yield r
    await queue.stop()


async def test_status_shape(rig):
    data = await (await rig.client.get("/api/status")).json()
    assert set(data) == {"build", "queue", "engine", "images", "gpu", "machine", "now", "problems", "recent", "doors", "update", "engine_update"}
    assert isinstance(data["build"], str) and data["build"]
    assert data["doors"]["11434"].items() >= {"today": 0, "last_seen": None, "busy": False}.items()
    assert data["doors"]["11434"]["name"] in {"General text", "Roleplay", "ComfyUI images"}
    assert data["doors"]["8188"]["name"] == "ComfyUI images" and data["images"] == {"8188": {"name": "ComfyUI images", "pending": 0}}
    assert data["queue"] == {"running": None, "pending": [], "jobs": []}
    assert data["engine"] is None and True
    assert data["gpu"] == {"used_mb": 100, "total_mb": 8192}
    ram = data["machine"]["ram"]
    assert ram["total"] >= ram["used"] > 0 and ram["processes"][0]["name"] == "Ratatosk"  # this test process stands in
    assert 0 <= data["machine"]["cpu"] <= 100 and data["machine"]["disks"][0]["free"] > 0  # the data folder's disk
    rig.engine.loaded = (Path("/m/a.gguf"), 16384)
    engine = (await (await rig.client.get("/api/status")).json())["engine"]
    assert engine["model"] == "a.gguf" and engine["ctx"] == 16384 and engine["capabilities"] == {}
    assert 0 <= engine["idle_unload_in"] <= rig.settings.idle_minutes * 60  # seconds until the idle timer unloads it


async def test_settings_put_persists_and_rejects_bad_input(rig):
    resp = await rig.client.put("/api/settings", json={"max_tokens_cap": 512})
    assert resp.status == 200
    assert rig.settings.max_tokens_cap == 512  # applied to the running service
    assert load_settings(rig.path).max_tokens_cap == 512  # and saved
    bad_kind = await rig.client.put("/api/settings", json={"routes": [{"port": 1234, "kind": "bogus", "profile": "plain"}]})
    assert bad_kind.status == 400 and "kind" in (await bad_kind.json())["error"]
    bad_type = await rig.client.put("/api/settings", json={"max_tokens_cap": "abc"})
    assert bad_type.status == 400
    assert rig.settings.max_tokens_cap == 512  # a rejected change leaves everything as it was


@pytest.mark.parametrize("change", [
    {"routes": [{"port": 11434, "kind": "llm"}, {"port": 11434, "kind": "image", "backend": "comfyui", "address": "http://x"}]},  # the same port twice
    {"routes": [{"port": 9000, "kind": "image", "backend": "sdwebui", "address": "http://127.0.0.1:9000"}]},  # a door that would proxy to itself
    {"routes": [{"port": 9000, "kind": "image", "backend": "bogus", "address": "http://x"}]},  # a program Ratatosk does not know
    {"routes": [{"port": 9000, "kind": "image", "backend": "comfyui", "address": "x"}]},  # no usable address
    {"routes": [{"port": 9000, "kind": "image", "backend": "custom", "address": "http://x", "job_paths": ["/make"]}]},  # nothing to free its memory with
    {"routes": [{"port": 9000, "kind": "image", "backend": "custom", "address": "http://x", "unload": "POST /u"}]},  # no picture calls named
    {"routes": [{"port": 5960, "kind": "llm"}]},  # a route on the UI's own port
    {"routes": [{"port": 8081, "kind": "llm"}]},  # a route on the engine's port
    {"routes": [{"port": 80, "kind": "llm"}]},  # a privileged port the service cannot bind
    {"routes": []},  # nothing left to serve
    {"ui_port": 11434},  # the UI moved onto a route's port
])
async def test_settings_put_rejects_port_clashes_that_would_crash_the_service(rig, change):
    before = rig.settings.ui_port, [r.port for r in rig.settings.routes]
    resp = await rig.client.put("/api/settings", json=change)
    assert resp.status == 400 and "error" in await resp.json()
    assert (rig.settings.ui_port, [r.port for r in rig.settings.routes]) == before  # nothing was applied


async def test_request_detail_endpoint(rig):
    rid = rig.db.log_request("11434", "plain", "m", 8192, 3, 4, 1.0, "ok", client="192.168.1.9", prompt_text="P", reply_text="R")
    recent = (await (await rig.client.get("/api/status")).json())["recent"]
    assert recent[0]["has_content"] == 1 and "prompt_text" not in recent[0]  # the list stays light
    detail = await (await rig.client.get(f"/api/requests/{rid}")).json()
    assert (detail["client"], detail["prompt_text"], detail["reply_text"]) == ("192.168.1.9", "P", "R")
    assert (await rig.client.get("/api/requests/9999")).status == 404
    assert (await rig.client.get("/api/requests/abc")).status == 404


async def test_index_has_both_tabs(rig):
    text = await (await rig.client.get("/")).text()
    assert "Home" in text and "Settings" in text


def test_parse_gpu():
    assert parse_gpu("7753, 8192, 87\n") == {"used_mb": 7753, "total_mb": 8192, "util": 87}
    assert parse_gpu("7753, 8192, [N/A]\n") == {"used_mb": 7753, "total_mb": 8192, "util": None}  # memory still counts
    assert parse_gpu("garbage") is None


def test_gpu_processes_are_named_and_sorted_by_memory():
    from ratatosk.web import parse_gpu_processes
    text = ("2698210, /home/master/Applications/Data/Packages/ComfyUI/venv/bin/python3, 158\n"
            "306211, /home/master/.lmstudio/extensions/backends/llama.cpp-x/llama-server, 7152\n"
            "55, /home/master/ratatosk/engine/backend/llama-server, 6060\n"
            "9692, /usr/bin/ptyxis, 84\n"
            "not a row\n")
    assert parse_gpu_processes(text) == [
        {"pid": 306211, "name": "LM Studio engine", "mb": 7152},
        {"pid": 55, "name": "Ratatosk engine", "mb": 6060},
        {"pid": 2698210, "name": "ComfyUI", "mb": 158},
        {"pid": 9692, "name": "ptyxis", "mb": 84},
    ]


@pytest.mark.parametrize("priority", [
    [{"door": 9999}],  # no such door
    [{"client": "not an address"}],
    [{"client": "192.168.1.5", "drop": "yes"}],
    [{"door": 11434, "client": "192.168.1.5"}],  # a line is one or the other
    [{}],
])
async def test_priority_validation_rejects_bad_lines(rig, priority):
    resp = await rig.client.put("/api/settings", json={"priority": priority})
    assert resp.status == 400


async def test_priority_and_door_settings_roundtrip(rig):
    lines = [{"client": "192.168.1.0/24", "agent": "node", "drop": True, "label": "ST"}, {"door": 11434}]
    routes = [{"port": 11434, "kind": "llm", "profile": "plain", "max_tokens": 777,
               "allow": {"vision": False, "reasoning": True, "tools": True}}]
    resp = await rig.client.put("/api/settings", json={"priority": lines, "routes": routes})
    assert resp.status == 200, await resp.text()
    assert rig.settings.rules() == lines and rig.settings.routes[0].max_tokens == 777
    assert load_settings(rig.path).routes[0].allow["vision"] is False
    bad = await rig.client.put("/api/settings", json={"routes": [{"port": 11434, "kind": "llm", "max_tokens": -1}]})
    assert bad.status == 400


async def test_clients_endpoint_lists_who_has_been_calling(rig):
    rig.db.log_request("11434", "plain", "m", 1, 1, 1, 1.0, "ok", client="192.168.1.12", user_agent="node-fetch")
    clients = await (await rig.client.get("/api/clients")).json()
    assert [(c["client"], c["agent"], c["count"]) for c in clients] == [("192.168.1.12", "node-fetch", 1)]
    status = await (await rig.client.get("/api/status")).json()
    assert status["doors"]["11434"]["today"] == 1 and status["doors"]["11435"]["today"] == 0


async def test_the_settings_script_is_served_and_stored_text_can_be_cleared(rig):
    resp = await rig.client.get("/static/settings.js")
    assert resp.status == 200 and "initSettings" in await resp.text()
    rig.db.log_request("11434", "plain", "m", 1, 1, 1, 1.0, "ok", prompt_text="P", reply_text="R")
    assert (await rig.client.post("/api/history/clear-text")).status == 200
    detail = await (await rig.client.get("/api/requests/1")).json()
    assert detail["prompt_text"] is None and detail["reply_text"] is None and detail["gen_tokens"] == 1  # the numbers stay


def test_build_id_is_a_short_commit_and_date_or_dev():
    from ratatosk.build import build_id
    import re
    assert re.fullmatch(r"[0-9a-f]{7,} \d{4}-\d\d-\d\d|dev", build_id())


async def test_update_settings_are_validated_and_the_check_endpoint_answers(rig):
    assert (await rig.client.put("/api/settings", json={"update_check": "yes"})).status == 400
    assert (await rig.client.put("/api/settings", json={"update_check": False})).status == 200
    assert await (await rig.client.get("/api/update")).json() == {"progress": None}


async def test_the_connection_test_says_what_is_wrong(rig, aiohttp_server):
    from aiohttp import web
    fake = web.Application()
    async def progress(request):
        return web.json_response({"state": {"job_count": 0}})

    fake.router.add_get("/sdapi/v1/progress", progress)
    server = await aiohttp_server(fake)
    address = str(server.make_url("")).rstrip("/")
    door = {"port": 9100, "kind": "image", "backend": "sdwebui", "address": address}

    async def test(**change):
        return await (await rig.client.post("/api/doors/test", json={**door, **change})).json()

    assert (await test())["ok"] is True
    no_api = await test(address=address, backend="comfyui")  # ComfyUI's /queue is missing on this fake
    assert no_api["ok"] is False and "404" in no_api["message"]
    sd_404 = await test(address=address + "/nothing")
    assert sd_404["ok"] is False and "--api" in sd_404["message"]
    assert "Nothing answered" in (await test(address="http://127.0.0.1:1"))["message"]
    assert (await test(backend="bogus"))["ok"] is False


def test_a_program_running_in_a_virtualenv_is_named_after_its_folder():
    from ratatosk.web import label_process
    assert label_process("/home/me/Apps/Stable Diffusion WebUI Forge - Neo/venv/bin/python3") == "Stable Diffusion WebUI Forge - Neo"
    assert label_process("/opt/koboldcpp/.venv/bin/python3.13") == "koboldcpp"
    assert label_process("/usr/bin/python3") == "python3"  # not in a virtualenv: nothing better to say
    assert label_process("/usr/bin/nautilus") == "nautilus"
    assert label_process("/home/me/Apps/ComfyUI/venv/bin/python3") == "ComfyUI"


async def test_now_says_what_the_running_job_is_doing(rig):
    assert (await (await rig.client.get("/api/status")).json())["now"] is None
    hold = asyncio.Event()
    task = asyncio.ensure_future(rig.queue.submit(Job("llm:alpha", 1, hold.wait, door=11434, who="me", tokens=20000)))
    await asyncio.sleep(0.05)
    rig.engine.starting = (Path("/m/alpha.gguf"), time.monotonic())
    now = (await (await rig.client.get("/api/status")).json())["now"]
    assert (now["phase"], now["file"], now["who"]) == ("loading", "alpha.gguf", "me")
    rig.engine.starting, rig.engine.live = None, {"prompt": 600, "read": 200, "cached": 0, "written": 0, "left": 100}
    now = (await (await rig.client.get("/api/status")).json())["now"]
    assert now["phase"] == "reading" and now["progress"]["prompt"] == 20000  # the engine only reports the chunk it reached
    rig.engine.live = {**rig.engine.live, "read": 600, "written": 7}
    now = (await (await rig.client.get("/api/status")).json())["now"]
    assert now["phase"] == "writing" and now["progress"]["written"] == 7
    hold.set()
    await task


async def test_history_can_be_cleared_by_filter(rig):
    for status in ("ok", "error", "unsupported", "dropped"):
        rig.db.log_request("11434", "plain", "m", 1, 1, 1, 1.0, status)
    assert (await rig.client.post("/api/history/clear", json={"which": "nope"})).status == 400
    assert (await (await rig.client.post("/api/history/clear", json={"which": "error"})).json()) == {"deleted": 2}
    assert [r["status"] for r in rig.db.recent(9)] == ["dropped", "ok"]
    assert (await (await rig.client.post("/api/history/clear", json={"which": "all"})).json()) == {"deleted": 2}


async def test_what_runs_a_program_cannot_be_changed_from_the_page(rig):
    resp = await rig.client.put("/api/settings", json={"engine_dir": "/tmp/evil"})
    assert resp.status == 400 and "engine_dir" in (await resp.json())["error"]
    assert rig.settings.engine_dir != "/tmp/evil"
    same = await rig.client.put("/api/settings", json={"engine_dir": rig.settings.engine_dir, "idle_minutes": 7})
    assert same.status == 200 and rig.settings.idle_minutes == 7  # the whole settings sent back unchanged still saves


async def test_background_problems_are_listed_and_cleared(rig):
    from ratatosk import problems
    problems.clear()
    problems.note("checking for a new engine", RuntimeError("GitHub did not answer"))
    assert (await (await rig.client.get("/api/status")).json())["problems"] == 1
    listed = await (await rig.client.get("/api/problems")).json()
    assert listed[0]["where"] == "checking for a new engine" and listed[0]["message"] == "GitHub did not answer"
    await rig.client.post("/api/problems/clear")
    assert await (await rig.client.get("/api/problems")).json() == []
