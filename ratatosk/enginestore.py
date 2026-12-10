"""The llama.cpp engine: which build fits this machine, which version is installed, and swapping in the newest.

The installers use it through scripts/get_engine.py; the Updates card uses EngineUpdates. Nothing here is set per
machine: the build follows the card (compute capability) and the driver (the newest CUDA it supports)."""
import asyncio
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from ratatosk import problems
from ratatosk.engine import NO_WINDOW
from ratatosk.gpuqueue import P_TUNE, Job

# fixed on purpose: what runs on the GPU must not come from a setting anyone on the network can edit
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
DOWNLOADS = "https://github.com/ggml-org/llama.cpp/releases/download/"
HEADERS = {"User-Agent": "ratatosk-engine-update", "Accept": "application/vnd.github+json"}
WINDOWS = os.name == "nt"
OS, EXT = ("win", "zip") if WINDOWS else ("ubuntu", "tar.gz")
SERVER = "llama-server.exe" if WINDOWS else "llama-server"
MARKER = "ratatosk-engine.json"  # written beside llama-server: which release this is
NEED_FREE = 3 * 2**30  # the CUDA runtime is big, and old, current and new copies exist for a moment
DAY_SECONDS = 24 * 3600


class EngineUpdateError(Exception):
    pass


class DriverBroken(EngineUpdateError):
    pass


def pick(names: list[str], cuda_major: int | None) -> list[str]:
    """The archives to download from one release: the program, plus the CUDA runtime for a CUDA build.
    cuda_major None means the CPU build; otherwise the newest CUDA build whose major version is at most this."""
    if cuda_major is None:
        cpu = "cpu-" if WINDOWS else ""
        return [n for n in names if re.fullmatch(rf"llama-b\d+-bin-{OS}-{cpu}x64\.{re.escape(EXT)}", n)][:1]
    found = {}
    for n in names:
        m = re.fullmatch(rf"llama-b\d+-bin-{OS}-cuda-(\d+)\.(\d+)-x64\.{re.escape(EXT)}", n)
        if m and int(m[1]) <= cuda_major:
            found[(int(m[1]), int(m[2]))] = n
    if not found:
        return []
    major, minor = max(found)
    runtime = [n for n in names if re.fullmatch(rf"cudart-llama-(b\d+-)?bin-{OS}-cuda-{major}\.{minor}-x64\.{re.escape(EXT)}", n)]
    return [found[(major, minor)]] + runtime[:1] if runtime else []


def _smi(*args: str) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=15, check=True,
                          creationflags=NO_WINDOW).stdout


def gpu() -> dict | None:
    """The NVIDIA card as the driver reports it, or None when this machine has none.
    Raises DriverBroken when the driver is installed but does not answer: then a CPU build would be the wrong choice."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        rows = [r.split(", ") for r in _smi("--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader").strip().splitlines()]
        cuda = cuda_from_header(_smi())
        oldest = min(rows, key=lambda r: float(r[1]))
        return {"name": oldest[0], "cap": float(oldest[1]), "driver": oldest[2], "cuda": cuda or 12}  # unreadable: 12, which any current driver runs
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        raise DriverBroken("the NVIDIA driver does not answer (nvidia-smi fails), usually after a driver update "
                           "until the machine is restarted. Restart it, then update the engine.") from exc


def cuda_from_header(text: str) -> int | None:
    """The newest CUDA major the driver runs, from nvidia-smi's header: "CUDA Version: 13.0", or on newer drivers
    "CUDA UMD Version: 13.5"."""
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)", text)
    return int(m[1]) if m else None


def cuda_major(card: dict | None) -> int | None:
    """None: the CPU build. Otherwise the highest CUDA major version to use: what the driver supports, and 12 for
    cards older than Turing, which CUDA 13 dropped. RATATOSK_CUDA overrides it."""
    if card is None:
        return None
    if os.environ.get("RATATOSK_CUDA"):
        return int(os.environ["RATATOSK_CUDA"])
    return min(card["cuda"], 12 if card["cap"] < 7.5 else 99)


def newest(releases: list[dict], major: int | None) -> tuple[str, dict, list[str]] | None:
    """(tag, name -> url, names to download) of the newest release with a build for this machine."""
    for release in releases:
        assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}
        wanted = pick(list(assets), major)
        if wanted:
            return release["tag_name"], assets, wanted
    return None


def number(tag: str | None) -> int | None:
    m = re.fullmatch(r"b(\d+)", tag or "")
    return int(m[1]) if m else None


def _server_env(folder: Path) -> dict:
    libs = str(folder) if (folder / MARKER).exists() else f"{folder}:{folder.parent / 'vendor'}"  # see Engine._env
    return {**os.environ, "LD_LIBRARY_PATH": libs + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")}


def _run_server(folder: Path, *args: str) -> str:
    proc = subprocess.run([str(folder / SERVER), *args], capture_output=True, text=True, timeout=60,
                          env=_server_env(folder), creationflags=NO_WINDOW)
    return proc.stdout + proc.stderr


def installed(engine_dir: Path) -> dict | None:
    """{"tag": "b13132" or None when unknown, "build": "CUDA 12.8" or ""}; None when there is no engine at all."""
    backend = Path(engine_dir) / "backend"
    if not (backend / SERVER).exists():
        return None
    try:
        return json.loads((backend / MARKER).read_text())
    except (OSError, ValueError):
        pass
    try:  # installed some other way: llama.cpp prints "version: 0.9.0-dev (build 12189, commit ...)"
        m = re.search(r"build (\d+)", _run_server(backend, "--version"))
    except (OSError, subprocess.SubprocessError):
        m = None
    return {"tag": f"b{m[1]}" if m else None, "build": ""}  # e.g. LM Studio's copy says "b1-620d222": not comparable


def _build_name(names: list[str]) -> str:
    m = re.search(r"cuda-(\d+\.\d+)", names[0])
    return f"CUDA {m[1]}" if m else "CPU"


def fetch(engine_dir: Path, tag: str, assets: dict, names: list[str], expect_gpu: bool) -> Path:
    """Download and unpack the build into engine_dir/backend.new and check that it runs (and sees the GPU, if
    there is one). The engine in use is not touched. Returns the new folder."""
    engine_dir = Path(engine_dir)
    engine_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(engine_dir).free < NEED_FREE:
        raise EngineUpdateError(f"less than {NEED_FREE // 2**30} GB free on the engine's drive")
    new = engine_dir / "backend.new"
    shutil.rmtree(new, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=engine_dir) as tmp:
        tmp = Path(tmp)
        for name in names:
            url = assets[name]
            if not url.startswith(DOWNLOADS):
                raise EngineUpdateError(f"refusing to download from {url}")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp / name, "wb") as out:
                    shutil.copyfileobj(resp, out)
            except OSError as exc:
                raise EngineUpdateError(f"could not download {name}: {exc}") from exc
            if name.endswith(".zip"):
                zipfile.ZipFile(tmp / name).extractall(tmp / "x")
            else:
                with tarfile.open(tmp / name) as t:
                    t.extractall(tmp / "x", **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        server = next((tmp / "x").rglob(SERVER), None)
        if server is None:
            raise EngineUpdateError("the download has no llama-server in it")
        for lib in (tmp / "x").rglob("*.dll" if WINDOWS else "*.so*"):  # the CUDA runtime may unpack beside, not inside
            if not (server.parent / lib.name).exists():
                shutil.move(lib, server.parent / lib.name)
        shutil.move(server.parent, new)
    (new / MARKER).write_text(json.dumps({"tag": tag, "build": _build_name(names)}))
    try:
        version, devices = _run_server(new, "--version"), _run_server(new, "--list-devices")
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(new, ignore_errors=True)
        raise EngineUpdateError(f"the new engine does not run: {exc}") from exc
    if "version" not in version or (expect_gpu and "CUDA" not in devices):
        shutil.rmtree(new, ignore_errors=True)
        raise EngineUpdateError("the new engine does not see the GPU: " + (devices.strip().splitlines() or ["no output"])[-1][:200])
    return new


def swap(engine_dir: Path) -> None:
    """backend.new becomes backend; the one in use is kept as backend.old until the new one has proved itself."""
    engine_dir = Path(engine_dir)
    shutil.rmtree(engine_dir / "backend.old", ignore_errors=True)
    if (engine_dir / "backend").exists():
        (engine_dir / "backend").rename(engine_dir / "backend.old")
    (engine_dir / "backend.new").rename(engine_dir / "backend")


def restore(engine_dir: Path) -> None:
    engine_dir = Path(engine_dir)
    if (engine_dir / "backend.old").exists():
        shutil.rmtree(engine_dir / "backend", ignore_errors=True)
        (engine_dir / "backend.old").rename(engine_dir / "backend")


def releases() -> list[dict]:
    req = urllib.request.Request(API, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)
    except (OSError, ValueError) as exc:
        raise EngineUpdateError(f"could not ask GitHub for llama.cpp releases: {exc}") from exc


def install_cli(engine_dir: Path) -> None:
    """What the installers run: put the newest fitting build in engine_dir/backend."""
    try:
        card = gpu()
        found = newest(releases(), cuda_major(card))
        if found is None:
            raise EngineUpdateError("no llama.cpp release has a build for this machine; install llama-server yourself and set engine_dir")
        tag, assets, names = found
        print(f"llama.cpp {tag}: {_build_name(names)} build" + ("" if card else " (no NVIDIA GPU found)"))
        fetch(engine_dir, tag, assets, names, card is not None)
        swap(engine_dir)
        shutil.rmtree(Path(engine_dir) / "backend.old", ignore_errors=True)
    except EngineUpdateError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"engine installed in {Path(engine_dir) / 'backend'}")


class EngineUpdates:
    """The Updates card's engine part: is a newer llama.cpp out, and install it when no request needs the GPU."""

    def __init__(self, settings, engine, scheduler, models_provider, list_releases=None, find_gpu=None, fetcher=None):
        self.settings, self.engine, self.scheduler, self.models = settings, engine, scheduler, models_provider
        self._releases, self._gpu, self._fetch = list_releases or releases, find_gpu or gpu, fetcher or fetch
        self.result: dict | None = None
        self.progress: dict | None = None  # while an update runs: {"step", "error"}
        self.task: asyncio.Task | None = None
        self._found = None

    @property
    def dir(self) -> Path:
        return Path(self.settings.engine_dir)

    def _done(self, state: str, message: str, **extra) -> dict:
        self.result = {"state": state, "message": message, "installed": installed(self.dir),
                       "checked": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), **extra}
        return self.result

    def _check(self) -> dict:
        try:
            card = self._gpu()
        except DriverBroken as exc:
            return self._done("broken", "Cannot choose a build: " + str(exc))
        try:
            found = newest(self._releases(), cuda_major(card))
        except EngineUpdateError as exc:
            return self._done("error", str(exc), gpu=card)
        if found is None:
            return self._done("error", "No llama.cpp release has a build for this machine.", gpu=card)
        self._found = (*found, card)
        tag, _, names, _ = self._found
        have = installed(self.dir)
        latest = {"tag": tag, "build": _build_name(names), "url": f"https://github.com/ggml-org/llama.cpp/releases/tag/{tag}"}
        if have is None:
            return self._done("available", "No engine is installed.", latest=latest, gpu=card)
        if number(have["tag"]) is None:
            return self._done("available", "The installed engine's version is unknown (it was not installed by Ratatosk).", latest=latest, gpu=card)
        if number(tag) > number(have["tag"]):
            return self._done("available", f"llama.cpp {tag} is out.", latest=latest, gpu=card)
        return self._done("current", "The engine is up to date.", latest=latest, gpu=card)

    async def check(self) -> dict:
        return await asyncio.to_thread(self._check)

    def applying(self) -> bool:
        return self.task is not None and not self.task.done()

    async def apply(self) -> None:
        """Download and check the newest build, then swap it in as a queue job, so every request goes first.
        The new engine must load a model before the old one is deleted; if it cannot, the old one comes back."""
        self.progress = {"step": "Checking", "error": None}
        try:
            if (await self.check())["state"] != "available":
                raise EngineUpdateError(self.result["message"])
            tag, assets, names, card = self._found
            self.progress["step"] = "Downloading"
            await asyncio.to_thread(self._fetch, self.dir, tag, assets, names, card is not None)
            self.progress["step"] = "Waiting for the GPU"
            await self.scheduler.queue.submit(Job("engine-update", P_TUNE - 1, self._swap_and_test))
            self.progress = None
            await self.check()
        except EngineUpdateError as exc:
            self.progress = {**(self.progress or {"step": "Checking"}), "error": str(exc)}
            raise
        except BaseException:
            await asyncio.to_thread(shutil.rmtree, self.dir / "backend.new", True)
            self.progress = None
            raise

    async def _swap_and_test(self) -> None:
        self.progress["step"] = "Installing"
        model = next((m for m in self.models() if m.id == self.settings.default_model), None)
        await self.engine.stop()
        await asyncio.to_thread(swap, self.dir)
        try:
            if model is not None:  # a real start is the only proof that this build works with this card and driver
                await self.scheduler.make_room()
                await self.engine.ensure(Path(model.path), 8192, model.mmproj)
                await self.engine.stop()
        except BaseException as exc:
            await self.engine.stop()
            await asyncio.to_thread(restore, self.dir)
            if isinstance(exc, Exception):
                raise EngineUpdateError(f"the new engine could not start {model.id}, so the old one is back: {exc}") from exc
            raise
        await asyncio.to_thread(shutil.rmtree, self.dir / "backend.old", True)
        await asyncio.to_thread(shutil.rmtree, self.dir / "vendor", True)  # LM Studio's libraries, unused from now on

    async def loop(self, first_delay: float = 120) -> None:
        await asyncio.sleep(first_delay)
        while True:
            if self.settings.update_check and not self.applying():
                try:
                    await self.check()
                    if self.result["state"] in ("error", "broken"):
                        problems.note("checking for a new engine", self.result["message"])
                    elif self.result["state"] == "available" and self.settings.engine_auto_update:
                        self.task = asyncio.ensure_future(self.apply())
                        failed, = await asyncio.gather(self.task, return_exceptions=True)
                        if isinstance(failed, Exception):
                            problems.note("updating the engine by itself", failed)
                except Exception as exc:  # retried tomorrow
                    problems.note("checking for a new engine", exc)
            await asyncio.sleep(DAY_SECONDS)
