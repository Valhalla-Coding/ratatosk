import asyncio
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from ratatosk.comfy import Comfy
from ratatosk.db import Db
from ratatosk.gateway_image import make_image_app
from ratatosk.gateway_llm import AppContext
from ratatosk.gpuqueue import P_LLM, GpuQueue
from ratatosk.imagebackend import ImageBackend
from ratatosk.models import Model
from ratatosk.scheduler import Scheduler
from ratatosk.settings import Route, Settings
from tests.fakes.fake_comfy import ComfyState, make_app

MODEL = Model("m", Path("/m/a.gguf"), 1, Path("/m"))


class FakeEngine:
    url = "http://engine"

    def __init__(self):
        self.loaded, self.running = None, False

    @property
    def pid(self):
        return 1 if self.running else None

    async def ensure(self, model, ctx, mmproj=None):
        self.loaded, self.running = (model, ctx), True

    async def stop(self):
        self.loaded, self.running = None, False


@pytest.fixture
async def rig(aiohttp_server, aiohttp_client, tmp_path):
    state = ComfyState()
    fake = await aiohttp_server(make_app(state))
    address = str(fake.make_url("")).rstrip("/")
    route = Route(8188, "image", backend="comfyui", address=address)
    settings = Settings(routes=[route], image_wait_seconds=5)
    session = aiohttp.ClientSession()
    queue = GpuQueue()
    queue.start()
    engine = FakeEngine()
    backend = ImageBackend(lambda: route, session, settle_poll=0.05)
    scheduler = Scheduler(settings, queue, engine, backend, poll_seconds=0.05)

    class Rig:
        pass

    r = Rig()
    r.state, r.settings, r.scheduler, r.engine = state, settings, scheduler, engine
    r.db = Db(tmp_path / "t.db")
    ctx = AppContext(settings, scheduler, engine, db=r.db, models_provider=lambda: [], backends={8188: backend})
    r.client = await aiohttp_client(make_image_app(route, ctx))

    async def hold_gpu(gate):
        async def slow(url):
            await gate.wait()

        task = asyncio.create_task(scheduler.run_llm(P_LLM, MODEL, 5000, slow))
        for _ in range(200):  # the job first frees ComfyUI's memory, then starts the engine, then holds the GPU
            if engine.running:
                break
            await asyncio.sleep(0.02)
        return task

    r.hold_gpu = hold_gpu
    yield r
    await queue.stop()
    await session.close()


async def test_passthrough_system_stats(rig):
    resp = await rig.client.get("/system_stats")
    assert resp.status == 200 and (await resp.json())["system"] == {"fake": True}


async def test_prompt_waits_behind_llm_job(rig):
    gate = asyncio.Event()
    llm = await rig.hold_gpu(gate)
    post = asyncio.create_task(rig.client.post("/prompt", json={"prompt": {}}))
    await asyncio.sleep(0.2)
    assert rig.state.prompts == [] and rig.engine.running  # still waiting its turn
    gate.set()
    resp = await post
    await llm
    assert resp.status == 200 and (await resp.json())["prompt_id"] == "fake"
    assert len(rig.state.prompts) == 1 and not rig.engine.running  # the model was unloaded for the image


async def test_prompt_503_when_wait_exceeded(rig):
    rig.settings.image_wait_seconds = 0.1
    gate = asyncio.Event()
    llm = await rig.hold_gpu(gate)
    resp = await rig.client.post("/prompt", json={"prompt": {}})
    assert resp.status == 503 and "busy" in (await resp.json())["error"].lower()
    assert rig.state.prompts == []
    gate.set()
    await llm


async def test_second_prompt_waits_until_comfy_idle(rig):
    rig.state.job_seconds = 0.5
    a = asyncio.create_task(rig.client.post("/prompt", json={"prompt": {"n": 1}}))
    b = asyncio.create_task(rig.client.post("/prompt", json={"prompt": {"n": 2}}))
    await asyncio.gather(a, b)
    first, second = rig.state.prompt_times
    assert second - first >= 0.45


async def test_prompt_keeps_the_clients_host_so_comfyuis_origin_check_passes(rig):
    # A browser on the LAN sends Host and Origin for the address it used. ComfyUI refuses the request
    # when it sees a loopback Host with a different Origin, which is what a rewritten Host would look like.
    resp = await rig.client.post("/prompt", json={"prompt": {}},
                                 headers={"Host": "192.168.1.11:8188", "Origin": "http://192.168.1.11:8188"})
    assert resp.status == 200


async def test_large_upload_passes_through(rig):
    resp = await rig.client.post("/upload/image", data=b"x" * (3 * 2**20))
    assert resp.status == 200 and (await resp.json())["size"] == 3 * 2**20


async def test_ws_echo_both_directions(rig):
    async with rig.client.ws_connect("/ws") as ws:
        await ws.send_str("hi")
        assert (await ws.receive_str()) == "echo:hi"


async def test_drop_line_interrupts_comfy_clears_its_queue_and_runs_at_once(rig):
    from ratatosk.priority import Rank
    rig.state.job_seconds = 30  # an image that would hold the GPU for a long time
    rig.state.pending = 2
    resp = await rig.client.post("/prompt", json={"prompt": {}})
    assert resp.status == 200  # ComfyUI has the job; Ratatosk now holds the GPU until it finishes
    seen = []

    async def urgent(url):
        seen.append("ran")
        return "done"

    result = await asyncio.wait_for(rig.scheduler.run_llm(Rank(-1000, True, "boss"), MODEL, 5000, urgent), 5)
    assert result == "done" and seen == ["ran"]
    assert rig.state.interrupts == 1 and rig.state.cleared == 1


async def test_an_image_request_is_logged_as_done_with_its_wait(rig):
    await rig.client.post("/prompt", json={"prompt": {}}, headers={"User-Agent": "SillyTavern/1.0"})
    [row] = rig.db.recent()
    assert (row["route"], row["profile"], row["status"], row["user_agent"]) == ("8188", "image", "ok", "SillyTavern/1.0")
    assert row["queue_seconds"] is not None and row["seconds"] >= row["queue_seconds"]


async def test_an_image_request_that_never_got_the_gpu_is_logged_as_an_error(rig):
    rig.settings.image_wait_seconds = 0.1
    gate = asyncio.Event()
    llm = await rig.hold_gpu(gate)
    await rig.client.post("/prompt", json={"prompt": {}})
    [row] = rig.db.recent()
    assert row["status"] == "error" and "busy" in row["error"].lower()
    gate.set()
    await llm


# ---- other programs: a Stable Diffusion WebUI door and a custom one, each with an unload call

@pytest.fixture
async def other(aiohttp_server, aiohttp_client, tmp_path):
    calls, busy = [], {"jobs": 0}

    async def record(request):
        calls.append((request.method, request.path))
        return web.json_response({"images": ["x"]})

    async def progress(request):
        calls.append((request.method, request.path))
        return web.json_response({"state": {"job_count": busy["jobs"]}})

    fake = web.Application()
    fake.router.add_post("/sdapi/v1/txt2img", record)
    fake.router.add_post("/sdapi/v1/unload-checkpoint", record)
    fake.router.add_post("/sdapi/v1/interrupt", record)
    fake.router.add_get("/sdapi/v1/progress", progress)
    fake.router.add_post("/queue/join", record)
    fake.router.add_post("/make", record)
    fake.router.add_post("/unload", record)
    server = await aiohttp_server(fake)
    address = str(server.make_url("")).rstrip("/")
    session = aiohttp.ClientSession()
    queue = GpuQueue()
    queue.start()

    class Rig:
        pass

    r = Rig()
    r.calls, r.busy, r.queue, r.db, r.session, r.address, r.aiohttp_client = calls, busy, queue, Db(tmp_path / "o.db"), session, address, aiohttp_client

    async def door(route):
        settings = Settings(routes=[route], image_wait_seconds=5)
        backend = ImageBackend(lambda: route, session)
        scheduler = Scheduler(settings, queue, FakeEngine(), backend, poll_seconds=0.05)
        ctx = AppContext(settings, scheduler, scheduler.engine, db=r.db, models_provider=lambda: [], backends={route.port: backend})
        return await aiohttp_client(make_image_app(route, ctx)), backend

    r.door = door
    yield r
    await queue.stop()
    await session.close()


async def test_sd_webui_door_queues_its_pictures_and_frees_and_reports_through_its_own_calls(other):
    client, backend = await other.door(Route(7860, "image", backend="sdwebui", address=other.address))
    resp = await client.post("/sdapi/v1/txt2img", json={"prompt": "a cat"})
    assert resp.status == 200 and ("POST", "/sdapi/v1/txt2img") in other.calls
    await backend.free()
    assert ("POST", "/sdapi/v1/unload-checkpoint") in other.calls
    other.busy["jobs"] = 2
    assert await backend.pending() == 2
    other.busy["jobs"] = -1  # what Forge reports while a job has started but not yet counted its steps
    assert await backend.pending() == 1
    await backend.interrupt()
    assert ("POST", "/sdapi/v1/interrupt") in other.calls
    assert other.db.recent()[0]["route"] == "7860"


async def test_custom_door_uses_the_job_paths_and_unload_call_it_was_given(other):
    route = Route(9000, "image", backend="custom", address=other.address, job_paths=["/make"], unload="POST /unload")
    client, backend = await other.door(route)
    assert (await client.post("/make", json={})).status == 200
    await backend.free()
    assert other.calls == [("POST", "/make"), ("POST", "/unload")]
    assert await backend.pending() == 0


async def test_a_text_job_after_a_picture_frees_every_image_program(other):
    from ratatosk.imagebackend import ImageBackends
    route = Route(7860, "image", backend="sdwebui", address=other.address)
    dead = ImageBackend(lambda: Route(1, "image", backend="comfyui", address="http://127.0.0.1:1"), other.session)
    live = ImageBackend(lambda: route, other.session)
    await ImageBackends(lambda: [dead, live]).free()  # the unreachable one does not stop the other
    assert ("POST", "/sdapi/v1/unload-checkpoint") in other.calls


async def test_the_webui_pages_generate_button_is_queued_but_its_other_calls_are_not(other, monkeypatch):
    from ratatosk import gateway_image
    monkeypatch.setattr(gateway_image, "JOIN_GRACE", 0.05)
    client, _ = await other.door(Route(7860, "image", backend="sdwebui", address=other.address))
    generate = await client.post("/queue/join", json={"data": ["task(abc123)", "a cat"], "fn_index": 7})
    assert generate.status == 200 and ("POST", "/queue/join") in other.calls
    assert [r["path"] for r in other.db.recent()] == ["/queue/join"]  # logged as a picture: it went through the queue
    other.calls.clear()
    dropdown = await client.post("/queue/join", json={"data": ["sd/model.safetensors"], "fn_index": 3})
    assert dropdown.status == 200 and ("POST", "/queue/join") in other.calls
    junk = await client.post("/queue/join", data=b"not json")
    assert junk.status == 200
    assert len(other.db.recent()) == 1  # neither the dropdown nor the junk was treated as a picture


def test_which_addresses_count_as_the_local_network():
    from ratatosk.gateway_image import is_lan
    assert all(is_lan(a) for a in ("127.0.0.1", "192.168.1.20", "10.1.2.3", "172.16.0.9", "::1", "::ffff:192.168.1.5"))
    assert not any(is_lan(a) for a in ("8.8.8.8", "2001:4860:4860::8888", "::ffff:8.8.8.8", None, "garbage"))


async def test_lan_only_refuses_the_installer_from_outside_but_not_the_rest(other, monkeypatch):
    from ratatosk import gateway_image
    client, _ = await other.door(Route(8188, "image", backend="comfyui", address=other.address, lan_only=True))
    assert (await client.get("/v2/manager/version")).status != 403  # asked from 127.0.0.1
    monkeypatch.setattr(gateway_image, "is_lan", lambda address: False)
    for path in ("/v2/manager/queue/install", "/manager/reboot", "/api/customnode/getlist", "/api/Manager/x"):
        assert (await client.post(path)).status == 403
    assert (await client.get("/system_stats")).status != 403  # ordinary use stays open
    open_client, _ = await other.door(Route(8189, "image", backend="comfyui", address=other.address))
    assert (await open_client.post("/v2/manager/queue/install")).status != 403  # option off


async def test_a_picture_job_cancelled_while_it_waits_gets_a_dropped_answer_not_a_busy_one(rig):
    gate = asyncio.Event()
    llm = await rig.hold_gpu(gate)
    post = asyncio.create_task(rig.client.post("/prompt", json={"prompt": {}}))
    await asyncio.sleep(0.2)
    image = next(j for j in rig.scheduler.queue.snapshot()["jobs"] if j["name"] == "image")
    assert rig.scheduler.queue.cancel(image["id"])
    resp = await post
    assert resp.status == 503 and "dropped by the dashboard" in (await resp.json())["error"]
    assert rig.state.prompts == []  # it never reached ComfyUI
    gate.set()
    await llm
