import asyncio
import os
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import web

from ratatosk import tray
from ratatosk.build import build_id
from ratatosk.db import Db
from ratatosk.engine import Engine
from ratatosk.enginestore import EngineUpdates
from ratatosk.gateway_image import make_image_app
from ratatosk.gateway_llm import AppContext, make_llm_app
from ratatosk.gpuqueue import GpuQueue
from ratatosk.imagebackend import ImageBackend, ImageBackends
from ratatosk.models import scan
from ratatosk.scheduler import Scheduler
from ratatosk.tuner import Tuner
from ratatosk.updates import Updates
from ratatosk.settings import load_settings
from ratatosk.web import make_ui_app


@dataclass
class Service:
    engine: Engine
    queue: GpuQueue
    session: aiohttp.ClientSession
    idle_task: asyncio.Task
    update_task: asyncio.Task
    engine_task: asyncio.Task
    doors: dict = field(default_factory=dict)  # port -> (what it was built from, its runner)
    ui_runner: object = None
    restart: asyncio.Event = field(default_factory=asyncio.Event)  # set after an update
    open_doors: object = None  # async callable: make the listening doors match the settings

    async def stop(self) -> None:
        for task in (self.idle_task, self.update_task, self.engine_task):
            task.cancel()
        await asyncio.gather(self.idle_task, self.update_task, self.engine_task, return_exceptions=True)
        for _, runner in [*self.doors.values(), (None, self.ui_runner)]:
            if runner:
                await runner.cleanup()
        await self.engine.stop()
        await self.queue.stop()
        await self.session.close()


async def start(settings_path: Path) -> Service:
    """Build everything and start listening on every route and the UI port."""
    settings_path = Path(settings_path)
    settings = load_settings(settings_path)
    session = aiohttp.ClientSession()
    queue, engine = GpuQueue(), Engine(settings)
    backends: dict = {}  # image door port -> ImageBackend, kept in step with the doors by open_doors
    scheduler = Scheduler(settings, queue, engine, ImageBackends(lambda: list(backends.values())))
    ctx = AppContext(settings, scheduler, engine, Db(Path(settings.data_dir) / "ratatosk.db", settings.keep_content),
                     lambda: scan([Path(f["path"]) for f in settings.model_folders], settings.mmproj_files), backends,
                     Updates(settings, session, build_id()))
    ctx.tuner = Tuner(settings, scheduler, engine, ctx.db, ctx.models_provider)
    scheduler.tuned = ctx.tuner.applied
    ctx.engine_updates = EngineUpdates(settings, engine, scheduler, ctx.models_provider)
    queue.start()
    loop = asyncio.get_running_loop()
    service = Service(engine, queue, session, loop.create_task(scheduler.idle_loop()), loop.create_task(ctx.updates.loop()),
                      loop.create_task(ctx.engine_updates.loop()))
    built_from = lambda r: (r.kind, r.profile, r.backend, tuple(r.job_paths), r.lan_only)  # a change in any of these needs a new listener

    async def open_doors() -> None:
        """Close doors that are gone or changed and open new ones, so a saved door works at once."""
        wanted = {r.port: r for r in settings.routes}
        for port, (made, runner) in list(service.doors.items()):
            if port not in wanted or made != built_from(wanted[port]):
                del service.doors[port]
                backends.pop(port, None)
                await runner.cleanup()
        for port, r in wanted.items():
            if port in service.doors:
                continue
            if r.kind == "image":  # a saved change replaces the Route objects, so the backend looks its door up by port each time
                backends[port] = ImageBackend(lambda port=port, first=r: next((x for x in settings.routes if x.port == port), first), session)
            runner = web.AppRunner(make_llm_app(r, ctx) if r.kind == "llm" else make_image_app(r, ctx), handler_cancellation=True)  # a client that disconnects cancels its job
            await runner.setup()
            try:
                await web.TCPSite(runner, "0.0.0.0", port).start()
            except BaseException:
                backends.pop(port, None)
                await runner.cleanup()
                raise
            service.doors[port] = (built_from(r), runner)

    service.open_doors = ctx.open_doors = open_doors
    ctx.restart = service.restart.set
    try:
        await open_doors()
        service.ui_runner = web.AppRunner(make_ui_app(ctx, settings_path), handler_cancellation=True)
        await service.ui_runner.setup()
        await web.TCPSite(service.ui_runner, "0.0.0.0", settings.ui_port).start()
    except BaseException:
        await service.stop()
        raise
    return service


async def run(settings_path: Path) -> None:
    service = await start(settings_path)
    stop = asyncio.Event()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    except NotImplementedError:  # Windows: Ctrl+C raises KeyboardInterrupt instead
        pass
    port = load_settings(settings_path).ui_port
    async def tray_status() -> str:
        snap = service.queue.snapshot()
        busy = any(j["state"] == "running" and j["name"].startswith("llm:") for j in snap["jobs"])
        return tray.status_text(snap, service.engine.loaded, await service.engine.progress() if busy else None)

    icon = tray.start(asyncio.get_running_loop(), stop.set, f"http://localhost:{port}", tray_status)
    try:
        await asyncio.wait([asyncio.ensure_future(stop.wait()), asyncio.ensure_future(service.restart.wait())], return_when=asyncio.FIRST_COMPLETED)
    finally:
        tray.stop(icon)
        await service.stop()
    if service.restart.is_set():  # the new code is installed: start it in place of this process
        os.execv(sys.executable, [sys.executable, "-m", "ratatosk", "--config", str(settings_path)])
