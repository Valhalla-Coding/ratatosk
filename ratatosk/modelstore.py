"""Model management for the Settings page: list, delete, and add by Hugging Face link."""
import asyncio
import os
import itertools
import re
import shutil
from pathlib import Path

import aiohttp
from aiohttp import web

from ratatosk.gateway_llm import AppContext
from ratatosk.models import SHARD, Model
from ratatosk.settings import Settings, save_settings

MARGIN = 2**30  # a download must leave this much of the disk free
CHUNK = 1 << 20
LINK = re.compile(r"^(?:https?://)?(?:www\.)?huggingface\.co/([\w.-]+/[\w.-]+)|^([\w.-]+/[\w.-]+)$")
REPO = re.compile(r"^[\w.-]+/[\w.-]+$")
PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")  # one piece of a path: no "..", no slashes
QUANT = re.compile(r"(?<![A-Za-z0-9])((?:IQ|Q)\d(?:_[A-Za-z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])", re.IGNORECASE)
GIB = 2**30


def safe_path(path) -> bool:
    """A .gguf path inside a repository, folders allowed: nothing that could leave the model folder."""
    parts = path.split("/") if isinstance(path, str) else []
    return bool(parts) and all(PART.match(x) for x in parts) and parts[-1].lower().endswith(".gguf")


def group_files(files: list[dict]) -> list[dict]:
    """Files of a repository as models: the parts of a split model (name-00001-of-00004.gguf) become one entry."""
    groups: dict = {}
    for f in files:
        folder, _, base = f["file"].rpartition("/")
        part = SHARD.match(base)
        groups.setdefault((folder, part[1] if part else base[:-5]), []).append(f)
    out = []
    for (folder, stem), items in groups.items():
        items.sort(key=lambda f: f["file"])
        quant = QUANT.search(stem)
        out.append({"file": items[0]["file"], "files": [i["file"] for i in items], "name": f"{folder}/{stem}" if folder else stem,
                    "size": sum(i["size"] for i in items), "parts": len(items), "quant": quant[1].upper() if quant else ""})
    return sorted(out, key=lambda e: e["name"])


def fit_for(size: int, vram: int | None, ram: int | None) -> dict:
    """Will a model of this size sit on the GPU, spill into RAM, or not fit? A rough estimate: the file plus room for the
    context and work buffers. The engine's own --fit makes the real split."""
    need = size + GIB + size // 10
    if vram is not None and need <= vram:
        return {"state": "gpu"}
    if ram is not None and need <= (vram or 0) + ram:
        return {"state": "ram", "ram_bytes": need - (vram or 0)}
    return {"state": "no"}


def recommend(entries: list[dict]) -> dict | None:
    """The best quality that sits fully on the GPU; failing that, the smallest that fits at all (the least spilling into RAM)."""
    on_gpu = [e for e in entries if e["fit"]["state"] == "gpu"]
    if on_gpu:
        return max(on_gpu, key=lambda e: e["size"])
    spills = [e for e in entries if e["fit"]["state"] == "ram"]
    return min(spills, key=lambda e: e["size"]) if spills else None


def free_ram() -> int | None:
    """Memory available to programs: /proc/meminfo on Linux, GlobalMemoryStatusEx on Windows; None if neither works."""
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong), ("page_avail", ctypes.c_ulonglong),
                        ("virt_total", ctypes.c_ulonglong), ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
        status = Status(length=ctypes.sizeof(Status))
        return status.avail if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _points_at(value: str, model: Model) -> bool:
    return value.lower() in (model.id, str(model.path).lower())


def describe(settings: Settings, model: Model) -> dict:
    caps = {"vision": False, "tools": False, "reasoning": False, **model.capabilities}
    return {"id": model.id, "file": model.path.name, "path": str(model.path), "size": model.size, "capabilities": caps,
            "names": [n for n, v in settings.aliases.items() if _points_at(v, model)],
            "default": bool(settings.default_model) and _points_at(settings.default_model, model)}


def add_routes(app: web.Application, ctx: AppContext, settings_path: Path, gpu_reader=None) -> None:
    settings = ctx.settings
    downloads: dict[int, dict] = {}
    tasks: set[asyncio.Task] = set()
    counter = itertools.count(1)
    turn = asyncio.Lock()  # downloads go one at a time: they share one disk and one connection

    def base() -> str:
        return settings.hf_base_url.rstrip("/")

    async def list_models(_):
        gpu = await gpu_reader() if gpu_reader else None
        vram, ram = (gpu["total_mb"] * 2**20 if gpu else None), free_ram()
        loaded = ctx.engine.loaded
        out = []
        for m in ctx.models_provider():
            # a loaded model's own memory is not free, so count it back in for that one
            own = m.size if loaded and Path(loaded[0]) == m.path and ram is not None and not vram else 0
            out.append({**describe(settings, m), "fit": fit_for(m.size, vram, None if ram is None else ram + own)})
        return web.json_response(out)

    async def delete_model(request: web.Request):
        models = ctx.models_provider()
        model = next((m for m in models if m.id == request.match_info["id"]), None)
        if model is None:
            return _error(404, "no such model")
        loaded = ctx.engine.loaded
        if loaded and Path(loaded[0]) == model.path:
            return _error(409, "this model is in use right now; wait until the engine has unloaded it")
        for part in model.shards or (model.path,):
            part.unlink(missing_ok=True)
        vision = model.mmproj
        shared = any(m.mmproj == vision for m in models if m is not model)
        if vision and not shared and vision.is_relative_to(model.folder):
            vision.unlink(missing_ok=True)  # a vision file the user pointed at elsewhere is theirs; leave it
        settings.aliases = {n: v for n, v in settings.aliases.items() if not _points_at(v, model)}
        settings.mmproj_files = {k: v for k, v in settings.mmproj_files.items() if k != model.id}
        if settings.default_model and _points_at(settings.default_model, model):
            settings.default_model = ""
        save_settings(settings, settings_path)
        return web.json_response({"deleted": model.id})

    async def find(request: web.Request):
        try:
            url = (await request.json()).get("url", "")
        except (ValueError, AttributeError):
            url = ""
        match = LINK.match(url.strip()) if isinstance(url, str) else None
        if not match:
            return _error(400, "that does not look like a Hugging Face link (owner/model or a huggingface.co address)")
        repo = match.group(1) or match.group(2)
        tree, page = [], f"{base()}/api/models/{repo}/tree/main?recursive=true"
        try:
            async with aiohttp.ClientSession() as session:
                for _ in range(20):  # the listing comes in pages of up to a thousand entries
                    async with session.get(page) as resp:
                        if resp.status == 404:
                            return _error(404, f"Hugging Face has no repository {repo}")
                        if resp.status >= 400:
                            return _error(502, f"Hugging Face answered {resp.status}")
                        tree += await resp.json()
                        following = resp.links.get("next")
                    if not following:
                        break
                    page = str(following["url"])
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            return _error(502, f"could not reach Hugging Face: {exc}")
        found = [{"file": f["path"], "size": (f.get("lfs") or {}).get("size") or f.get("size", 0)}
                 for f in tree if f.get("type") == "file" and f["path"].lower().endswith(".gguf")]
        gpu = await gpu_reader() if gpu_reader else None
        vram, ram = (gpu["total_mb"] * 2**20 if gpu else None), free_ram()
        entries = group_files([f for f in found if "mmproj" not in f["file"].lower()])
        for e in entries:
            e["fit"] = fit_for(e["size"], vram, ram)
        best = recommend(entries)
        for e in entries:
            e["recommended"] = e is best
        return web.json_response({"repo": repo, "files": entries, "vision": [f for f in found if "mmproj" in f["file"].lower()],
                                  "hardware": {"vram": vram, "ram": ram}})

    async def size_of(session: aiohttp.ClientSession, repo: str, name: str) -> int:
        async with session.head(f"{base()}/{repo}/resolve/main/{name}", allow_redirects=True) as resp:
            if resp.status == 404:
                raise FileNotFoundError(name)
            resp.raise_for_status()
            return int(resp.headers["Content-Length"])

    async def fetch(session: aiohttp.ClientSession, entry: dict, repo: str, name: str, size: int, dest: Path) -> None:
        if dest.exists() and dest.stat().st_size == size:
            entry["done"] += size
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        async with session.get(f"{base()}/{repo}/resolve/main/{name}", headers=headers) as resp:
            resp.raise_for_status()
            if have and resp.status != 206:  # the server ignored the range: start over
                have = 0
            entry["done"] += have
            with open(part, "ab" if have else "wb") as out:
                async for chunk in resp.content.iter_chunked(CHUNK):
                    out.write(chunk)
                    entry["done"] += len(chunk)
        if part.stat().st_size != size:
            raise OSError(f"{dest.name}: got {part.stat().st_size} of {size} bytes")
        part.replace(dest)

    async def run(entry: dict, repo: str, items: list[tuple[str, int, Path]]) -> None:
        try:
            async with turn:
                entry["status"] = "running"
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=15)) as session:
                    for name, size, dest in items:
                        await fetch(session, entry, repo, name, size, dest)
            entry["status"] = "done"
        except asyncio.CancelledError:
            entry["status"], entry["error"] = "error", "stopped"
            raise
        except Exception as exc:
            entry["status"], entry["error"] = "error", f"{type(exc).__name__}: {exc}"

    async def download(request: web.Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        repo, vision = body.get("repo", ""), body.get("vision") or None
        picks = body.get("picks") if "picks" in body else [[body.get("file")]]  # each pick is one model: the paths of its parts
        if not (isinstance(repo, str) and REPO.match(repo) and not {".", ".."} & set(repo.split("/"))
                and isinstance(picks, list) and picks and all(isinstance(p, list) and p and all(safe_path(x) for x in p) for p in picks)
                and (vision is None or safe_path(vision))):
            return _error(400, "send a repository (owner/model) and the .gguf files to fetch")
        if not settings.model_folders:
            return _error(400, "there is no model folder to save into")
        active = lambda: [d for d in downloads.values() if d["status"] in ("running", "queued")]
        if any((repo, p[0]) in {(d["repo"], d["file"]) for d in active()} for p in picks):
            return _error(409, "that file is already downloading")
        root = Path(settings.model_folders[0]["path"])
        folder = root / repo
        plans = []  # per model: (its first file, [(remote path, size, where it is saved)])
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                for pick in picks:
                    items = [(n, await size_of(session, repo, n), folder / n) for n in pick]
                    if vision:  # the vision file goes beside the model, where the model scan looks for it
                        items.append((vision, await size_of(session, repo, vision), (folder / pick[0]).parent / vision.rsplit("/", 1)[-1]))
                    plans.append((pick[0], items))
        except FileNotFoundError as exc:
            return _error(404, f"{exc} is not in {repo}")
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError) as exc:
            return _error(502, f"could not reach Hugging Face: {exc}")
        wanted = {dest: size for _, items in plans for _, size, dest in items}
        have = sum(p.stat().st_size for dest in wanted if (p := dest.with_name(dest.name + ".part")).exists())
        need = sum(wanted.values()) - have + MARGIN
        probe = root if root.exists() else root.parent
        if shutil.disk_usage(probe)[2] < need:
            return _error(507, f"not enough room: about {need // 2**20} MB are needed (including 1 GB left free)")
        entries = []
        for first, items in plans:
            entry = {"id": next(counter), "repo": repo, "file": first, "done": 0, "total": sum(sz for _, sz, _ in items),
                     "status": "queued" if active() else "running", "error": None}
            downloads[entry["id"]] = entry
            task = asyncio.ensure_future(run(entry, repo, items))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            entries.append(entry)
        return web.json_response(entries if "picks" in body else entries[0], status=202)

    async def list_downloads(_):
        return web.json_response(sorted(downloads.values(), key=lambda d: d["id"]))

    async def stop_downloads(_):
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    app.on_cleanup.append(stop_downloads)
    app.router.add_get("/api/models", list_models)
    app.router.add_get("/api/models/downloads", list_downloads)
    app.router.add_post("/api/models/find", find)
    app.router.add_post("/api/models/download", download)
    app.router.add_delete(r"/api/models/{id}", delete_model)
