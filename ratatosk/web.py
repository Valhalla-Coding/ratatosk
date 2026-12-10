import asyncio
import ipaddress
import re
import time
from urllib.parse import urlparse
from dataclasses import asdict, fields
from pathlib import Path
from typing import Awaitable, Callable

import aiohttp
from aiohttp import web

from ratatosk.build import build_id
from ratatosk.updates import UpdateError
from ratatosk.engine import NO_WINDOW
from ratatosk.imagebackend import ImageBackend, parse_call
from ratatosk import machine, modelstore, problems, skills, skillstore, tuner
from ratatosk.gateway_llm import AppContext
from ratatosk.settings import IMAGE_BACKENDS, Settings, save_settings, settings_from_dict

INT_FIELDS = ("ui_port", "engine_port", "max_tokens_cap", "idle_minutes", "reserve_gb", "image_wait_seconds", "skills_budget", "threads",
              "keep_content", "image_max_tokens", "reply_reserve", "thinking_reserve")
STR_FIELDS = ("github_api_url", "github_raw_url", "engine_dir", "default_model", "data_dir", "hf_base_url")
PORT_FIELDS = ("ui_port", "engine_port")
# the page has no password: what decides which program runs, or where files and downloads come from, is set in
# settings.json on the machine itself, never from the network
LOCKED_FIELDS = ("engine_dir", "data_dir", "hf_base_url", "github_api_url", "github_raw_url")
KINDS, PROFILES = ("llm", "image"), ("plain", "rp")
FEATURES = ("vision", "reasoning", "tools")


def _is_address(value) -> bool:
    try:
        ipaddress.ip_network(value, strict=False)
        return isinstance(value, str)
    except ValueError:
        return False


def _validate_priority(lines) -> None:
    if not isinstance(lines, list):
        raise ValueError("priority must be a list of lines")
    for line in lines:
        if not isinstance(line, dict) or ("door" in line) == ("client" in line):
            raise ValueError("each priority line names either a door or a client")
        if "door" in line and not _is_port(line["door"]):
            raise ValueError("a door line needs a port number")
        if "client" in line and not _is_address(line["client"]):
            raise ValueError("a client line needs an IP address or range")
        if "drop" in line and not isinstance(line["drop"], bool):
            raise ValueError("drop must be true or false")
        if not all(isinstance(line.get(k, ""), str) for k in ("agent", "label")):
            raise ValueError("agent and label must be text")


def parse_gpu(text: str) -> dict | None:
    """First line of `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits`.
    Some cards answer "[N/A]" for the use; memory is what matters, so only that must be there."""
    cells = [c.strip() for c in (text.strip().splitlines() or [""])[0].split(",")]
    if len(cells) < 2 or not (cells[0].isdigit() and cells[1].isdigit()):
        return None
    return {"used_mb": int(cells[0]), "total_mb": int(cells[1]), "util": int(cells[2]) if len(cells) > 2 and cells[2].isdigit() else None}


def label_process(name: str) -> str:
    low = name.lower()
    if "/ratatosk/engine" in low:
        return "Ratatosk engine"
    if ".lmstudio" in low or "lm-studio" in low:
        return "LM Studio engine"
    if "comfyui" in low:
        return "ComfyUI"
    parts = name.split("/")
    if re.fullmatch(r"python[\d.]*", parts[-1]) and len(parts) >= 4 and parts[-2] == "bin" and parts[-3] in ("venv", ".venv", "env"):
        return parts[-4]  # an interpreter in a virtualenv: name it after the project folder, not "python3"
    return parts[-1]


def parse_gpu_processes(text: str) -> list[dict]:
    """`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`, biggest first."""
    rows = []
    for line in text.strip().splitlines():
        try:
            pid, rest = line.split(",", 1)
            name, mb = rest.rsplit(",", 1)
            rows.append({"pid": int(pid), "name": label_process(name.strip()), "mb": int(mb)})
        except ValueError:
            continue
    return sorted(rows, key=lambda r: -r["mb"])


async def _nvidia_smi(*args: str) -> str | None:
    try:
        proc = await asyncio.create_subprocess_exec("nvidia-smi", *args, "--format=csv,noheader,nounits",
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                                                    creationflags=NO_WINDOW)
        out, _ = await asyncio.wait_for(proc.communicate(), 5)
    except (OSError, asyncio.TimeoutError):
        return None
    return out.decode(errors="replace")


async def read_gpu() -> dict | None:
    """Memory used and total, plus which programs hold it (so a full GPU is never unexplained)."""
    memory = await _nvidia_smi("--query-gpu=memory.used,memory.total,utilization.gpu")
    gpu = parse_gpu(memory) if memory else None
    if gpu:
        gpu["processes"] = parse_gpu_processes(await _nvidia_smi("--query-compute-apps=pid,process_name,used_memory") or "")
    return gpu


def _validate_image_route(route: dict) -> None:
    if not isinstance(route.get("name", ""), str):
        raise ValueError("a door's name must be text")
    if not (isinstance(route.get("skills", []), list) and all(isinstance(n, str) and skills.NAME.match(n) for n in route.get("skills", []))):
        raise ValueError("a door's skills must be a list of skill names")
    if not isinstance(route.get("lan_only", False), bool):
        raise ValueError("a door's lan_only must be true or false")
    if route["kind"] != "image":
        return
    if route.get("backend") not in IMAGE_BACKENDS:
        raise ValueError(f"an image door needs a program: one of {sorted(IMAGE_BACKENDS)}")
    address = route.get("address")
    if not (isinstance(address, str) and address.startswith(("http://", "https://"))):
        raise ValueError("an image door needs the address of its program, starting with http:// or https://")
    if route["backend"] == "custom":
        paths = route.get("job_paths")
        if not (isinstance(paths, list) and paths and all(isinstance(p, str) and p.startswith("/") for p in paths)):
            raise ValueError("a custom image program needs the paths that make a picture, each starting with /")
        parse_call(route.get("unload") or "")  # it must be able to free its memory, or it cannot share the GPU


def _is_port(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535


def validate_settings(data) -> None:
    if not isinstance(data, dict):
        raise ValueError("the body must be a JSON object")
    for key in INT_FIELDS:
        if key in data and (isinstance(data[key], bool) or not isinstance(data[key], int) or data[key] < 1):
            raise ValueError(f"{key} must be a positive whole number")
    if "max_tokens_cap_plain" in data and (isinstance(data["max_tokens_cap_plain"], bool) or not isinstance(data["max_tokens_cap_plain"], int) or data["max_tokens_cap_plain"] < 0):
        raise ValueError("max_tokens_cap_plain must be a whole number, 0 for no limit")
    for key in PORT_FIELDS:
        if key in data and not _is_port(data[key]):
            raise ValueError(f"{key} must be a port number from 1 to 65535")
    for key in ("mmproj_on_gpu", "update_check", "engine_auto_update"):
        if key in data and not isinstance(data[key], bool):
            raise ValueError(f"{key} must be true or false")
    if "tuned_off" in data and not (isinstance(data["tuned_off"], list) and all(isinstance(x, str) for x in data["tuned_off"])):
        raise ValueError("tuned_off must be a list of model ids")
    if "request_defaults" in data and not (isinstance(data["request_defaults"], dict) and all(
            isinstance(k, str) and isinstance(v, dict) for k, v in data["request_defaults"].items())):
        raise ValueError("request_defaults must map a model name to an object of request fields")
    for key in STR_FIELDS:
        if key in data and not isinstance(data[key], str):
            raise ValueError(f"{key} must be text")
    for key, meaning in (("aliases", "names to model ids or paths"), ("mmproj_files", "model ids to vision file paths")):
        if key in data and not (isinstance(data[key], dict)
                                and all(isinstance(k, str) and isinstance(v, str) for k, v in data[key].items())):
            raise ValueError(f"{key} must map {meaning}")
    if "model_folders" in data and not (isinstance(data["model_folders"], list) and all(
            isinstance(f, dict) and isinstance(f.get("path"), str) for f in data["model_folders"])):
        raise ValueError("model_folders must be a list of objects with a path")
    for route in data.get("routes", []) if isinstance(data.get("routes", []), list) else [None]:
        if not isinstance(route, dict) or not _is_port(route.get("port")):
            raise ValueError("each route needs a port from 1 to 65535")
        if route.get("kind") not in KINDS:
            raise ValueError(f"route kind must be one of {KINDS}")
        if route.get("profile", "plain") not in PROFILES:
            raise ValueError(f"route profile must be one of {PROFILES}")
        limit = route.get("max_tokens")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("a door's longest reply must be a whole number, 0 for no limit")
        _validate_image_route(route)
        allow = route.get("allow", {})
        if not (isinstance(allow, dict) and set(allow) <= set(FEATURES) and all(isinstance(v, bool) for v in allow.values())):
            raise ValueError(f"allow must map {FEATURES} to true or false")
    if "priority" in data and data["priority"] is not None:
        _validate_priority(data["priority"])


def validate_ports(effective: dict) -> None:
    """The settings as they would be after the change: a service that cannot bind would crash-loop with no UI left."""
    routes = effective.get("routes") or []
    if not routes:
        raise ValueError("at least one route is needed")
    ports = [r["port"] for r in routes] + [effective["ui_port"], effective["engine_port"]]
    duplicates = sorted({p for p in ports if ports.count(p) > 1})
    if duplicates:
        raise ValueError(f"each port can be used once (routes, the UI and the engine); repeated: {duplicates}")
    for r in routes:  # a door pointing at its own port (or the UI's) would proxy to itself
        if r.get("kind") == "image":
            where = urlparse(r.get("address") or "")
            if where.hostname in ("127.0.0.1", "localhost", "::1", "0.0.0.0") and where.port in ports:
                raise ValueError(f"the image program at {r['address']} would be one of Ratatosk's own ports; run it on another port")
    door_ports = {r["port"] for r in routes}
    for line in effective.get("priority") or []:
        if "door" in line and line["door"] not in door_ports:
            raise ValueError(f"the priority list names door {line['door']}, which does not exist")
    low = sorted(p for p in ports if p < 1024)
    if low:
        raise ValueError(f"ports below 1024 need root and cannot be used: {low}")


HISTORY_FILTERS = {"all": None, "error": ("error", "unsupported", "limit"), "dropped": ("dropped",)}  # as the Home tab's filter buttons


def make_ui_app(ctx: AppContext, settings_path: Path,
                gpu_reader: Callable[[], Awaitable[dict | None]] = read_gpu) -> web.Application:
    async def status(_):
        loaded = ctx.engine.loaded
        images = {}
        for port, backend in ctx.backends.items():
            try:
                pending = await backend.pending()
            except Exception:  # the program is down or restarting
                pending = None
            images[str(port)] = {"name": backend.route.title(), "pending": pending}
        gpu = await gpu_reader()
        folders = [f["path"] for f in ctx.settings.model_folders] + [ctx.settings.data_dir]
        return web.json_response({
            "build": build_id(),
            "queue": ctx.scheduler.queue.snapshot(),
            "engine": engine_info(loaded) if loaded else None,
            "images": images,
            "gpu": gpu,
            "machine": machine.read(getattr(ctx.engine, "pid", None), (gpu or {}).get("processes", []), folders),
            "now": await now(),
            "problems": len(problems.recent()),
            "recent": ctx.db.recent(20),
            "doors": self_doors(),
            "update": ctx.updates.result if ctx.updates else None,
            "engine_update": ctx.engine_updates.result if ctx.engine_updates else None,
        })

    async def now():
        """The running job and what it is doing this moment, for the Home tab's Now card."""
        run = next((j for j in ctx.scheduler.queue.snapshot()["jobs"] if j["state"] == "running"), None)
        if run is None:
            return None
        name = run["name"]
        if not name.startswith("llm:"):
            phase = ("picture" if name == "image" else "unloading" if name == "idle-stop" else "benchmark" if name.startswith("tune:")
                     else "engine" if name == "engine-update" else "other")
            return {**run, "phase": phase}
        if ctx.engine.starting:
            model, since = ctx.engine.starting
            return {**run, "phase": "loading", "file": Path(model).name, "loading_seconds": round(time.monotonic() - since, 1)}
        progress = await ctx.engine.progress()
        if progress:
            progress["prompt"] = max(progress["prompt"] or 0, run["tokens"])
        phase = "starting" if progress is None else "writing" if progress["written"] else "reading"
        return {**run, "phase": phase, "progress": progress}

    def engine_info(loaded):
        name = Path(loaded[0]).name
        caps = next((m.capabilities for m in ctx.models_provider() if m.path.name == name), {})
        sched = ctx.scheduler
        idle_in = max(0, round(ctx.settings.idle_minutes * 60 - (sched.clock() - sched._last_activity)))
        return {"model": name, "ctx": loaded[1], "capabilities": caps, "idle_unload_in": idle_in}

    def self_doors():
        activity, busy = ctx.db.door_activity(), ctx.scheduler.queue.running_door()
        return {str(r.port): {"name": r.title(),
                              "today": activity.get(str(r.port), {}).get("today", 0),
                              "last_seen": activity.get(str(r.port), {}).get("last_seen"), "busy": busy == r.port}
                for r in ctx.settings.routes}

    async def queue_cancel(request: web.Request):
        try:
            job_id = (await request.json()).get("id")
        except (ValueError, AttributeError):
            job_id = None
        job = next((j for j in ctx.scheduler.queue.snapshot()["jobs"] if j["id"] == job_id), None)
        if job is None:
            return web.json_response({"error": "that job is already gone"}, status=404)
        if job["name"].startswith("tune:") and ctx.tuner:
            await ctx.tuner.stop()  # a benchmark is stopped as a whole, like its own Stop button
        else:
            ctx.scheduler.queue.cancel(job_id)
        return web.json_response({"cancelled": True})

    async def engine_unload(_):
        return web.json_response({"unloaded": await ctx.scheduler.unload()})

    async def update_state(_):
        return web.json_response({**(ctx.updates.result or {}), "progress": ctx.updates.progress})

    async def update_check(_):
        return web.json_response(await ctx.updates.check())

    async def update_apply(_):
        """Pull the newest code, reinstall, and restart. Refused while a request or benchmark is running."""
        snap = ctx.scheduler.queue.snapshot()
        if snap["running"] is not None or snap["pending"] or (ctx.tuner and ctx.tuner.running()):
            return web.json_response({"error": "Ratatosk is busy with a request or a benchmark. Try again when it is quiet."}, status=409)
        if ctx.updates.applying():
            return web.json_response({"error": "an update is already running"}, status=409)

        async def go():
            try:
                await ctx.updates.apply()
            except UpdateError:
                return  # the page reads the error from the progress
            asyncio.get_running_loop().call_later(2, ctx.restart)  # long enough for the page to see "Restarting"

        ctx.updates.task = asyncio.ensure_future(go())
        return web.json_response({"started": True}, status=202)

    async def engine_update_state(_):
        eu = ctx.engine_updates
        return web.json_response({**(eu.result or {}), "progress": eu.progress} if eu else {})

    async def engine_update_check(_):
        return web.json_response(await ctx.engine_updates.check())

    async def engine_update_apply(_):
        """Download the newest llama.cpp now; it is swapped in when no request needs the GPU."""
        eu = ctx.engine_updates
        if eu.applying():
            return web.json_response({"error": "an engine update is already running"}, status=409)
        eu.task = asyncio.ensure_future(eu.apply())
        eu.task.add_done_callback(lambda t: t.cancelled() or t.exception())  # the card shows the error; no "never retrieved" noise
        return web.json_response({"started": True}, status=202)

    async def test_image_door(request: web.Request):
        """Is the program there, and does it answer the way its kind needs? Nothing is unloaded or started."""
        try:
            route = await request.json()
            if not (isinstance(route, dict) and route.get("kind") == "image"):
                raise ValueError("the body must be an image door")
            _validate_image_route(route)
        except ValueError as exc:
            return web.json_response({"ok": False, "message": str(exc)})
        door = settings_from_dict({"routes": [route]}).routes[0]
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as session:
            backend = ImageBackend(lambda: door, session)
            try:
                if door.backend == "custom":
                    async with session.get(door.address) as resp:
                        resp.raise_for_status()
                else:
                    await backend.pending()
            except aiohttp.ClientResponseError as exc:
                hint = " Start it with --api." if door.backend == "sdwebui" and exc.status == 404 else ""
                return web.json_response({"ok": False, "message": f"It answers, but {exc.request_info.url.path} gave {exc.status}.{hint}"})
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return web.json_response({"ok": False, "message": f"Nothing answered at {door.address}."})
        return web.json_response({"ok": True, "message": "Reachable. Unloading is not tried here, so nothing is disturbed."})

    async def clients(_):
        return web.json_response(ctx.db.recent_clients())

    async def request_detail(request: web.Request):
        row = ctx.db.get(int(request.match_info["id"]))
        return web.json_response(row) if row else web.json_response({"error": "no such request"}, status=404)

    async def get_settings(_):
        return web.json_response(asdict(ctx.settings))

    async def put_settings(request: web.Request):
        try:
            data = await request.json()
            validate_settings(data)
            changed = [k for k in LOCKED_FIELDS if k in data and data[k] != getattr(ctx.settings, k)]
            if changed:
                raise ValueError(f"{', '.join(changed)} can only be changed in {settings_path.name} on this machine")
            validate_ports({**asdict(ctx.settings), **data})
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        before = asdict(ctx.settings)

        def apply(values: dict) -> None:
            candidate = settings_from_dict(values)
            for f in fields(Settings):
                setattr(ctx.settings, f.name, getattr(candidate, f.name))

        apply({**before, **data})
        if ctx.open_doors:
            try:
                await ctx.open_doors()
            except OSError as exc:  # a port another program holds: put everything back as it was
                apply(before)
                await ctx.open_doors()
                return web.json_response({"error": f"a door could not be opened: {exc.strerror or exc}"}, status=400)
        save_settings(ctx.settings, settings_path)
        return web.json_response(asdict(ctx.settings))

    async def problem_list(_):
        return web.json_response(problems.recent())

    async def problem_clear(_):
        problems.clear()
        return web.json_response({})

    async def clear_text(_):
        ctx.db.clear_text()
        return web.json_response({})

    async def clear_history(request: web.Request):
        """Delete the requests the Home tab's filter shows: all, errors or dropped."""
        try:
            which = (await request.json()).get("which")
        except (ValueError, AttributeError):
            which = None
        if which not in HISTORY_FILTERS:
            return web.json_response({"error": "which must be one of " + ", ".join(HISTORY_FILTERS)}, status=400)
        return web.json_response({"deleted": ctx.db.delete_requests(HISTORY_FILTERS[which])})

    async def index(_):
        return web.FileResponse(Path(__file__).parent / "static" / "index.html")

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/api/status", status)
    app.router.add_get(r"/api/requests/{id:\d+}", request_detail)
    app.router.add_get("/api/clients", clients)
    app.router.add_post("/api/doors/test", test_image_door)
    app.router.add_get("/api/update", update_state)
    app.router.add_post("/api/update/check", update_check)
    app.router.add_post("/api/engine/unload", engine_unload)
    app.router.add_post("/api/queue/cancel", queue_cancel)
    app.router.add_post("/api/update/apply", update_apply)
    if ctx.engine_updates:
        app.router.add_get("/api/engine-update", engine_update_state)
        app.router.add_post("/api/engine-update/check", engine_update_check)
        app.router.add_post("/api/engine-update/apply", engine_update_apply)
    app.router.add_post("/api/history/clear-text", clear_text)
    app.router.add_post("/api/history/clear", clear_history)
    app.router.add_get("/api/problems", problem_list)
    app.router.add_post("/api/problems/clear", problem_clear)
    app.router.add_static("/static/", Path(__file__).parent / "static")
    app.router.add_get("/api/settings", get_settings)
    app.router.add_put("/api/settings", put_settings)
    modelstore.add_routes(app, ctx, settings_path, gpu_reader)
    skillstore.add_routes(app, ctx, settings_path)
    if ctx.tuner:
        tuner.add_routes(app, ctx, settings_path)
    return app
