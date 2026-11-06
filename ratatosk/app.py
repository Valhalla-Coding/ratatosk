import asyncio
import signal
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import web

from ratatosk.build import build_id
from ratatosk.db import Db
from ratatosk.engine import Engine
from ratatosk.gateway_image import make_image_app
from ratatosk.gateway_llm import AppContext, make_llm_app
from ratatosk.gpuqueue import GpuQueue
from ratatosk.imagebackend import ImageBackend, ImageBackends
from ratatosk.models import scan
from ratatosk.scheduler import Scheduler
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
    runners: list = field(default_factory=list)

    async def stop(self) -> None:
        for task in (self.idle_task, self.update_task):
            task.cancel()
        await asyncio.gather(self.idle_task, self.update_task, return_exceptions=True)
        for runner in self.runners:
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
    # a saved change replaces the Route objects, so each backend looks its door up by port every time
    backends = {r.port: ImageBackend(lambda port=r.port, first=r: next((x for x in settings.routes if x.port == port), first), session)
                for r in settings.routes if r.kind == "image"}
    scheduler = Scheduler(settings, queue, engine, ImageBackends(list(backends.values())))
    ctx = AppContext(settings, scheduler, engine, Db(Path(settings.data_dir) / "ratatosk.db", settings.keep_content),
                     lambda: scan([Path(f["path"]) for f in settings.model_folders], settings.mmproj_files), backends,
                     Updates(settings, session, build_id()))
    queue.start()
    loop = asyncio.get_running_loop()
    service = Service(engine, queue, session, loop.create_task(scheduler.idle_loop()), loop.create_task(ctx.updates.loop()))
    apps = [(r.port, make_llm_app(r, ctx) if r.kind == "llm" else make_image_app(r, ctx)) for r in settings.routes]
    apps.append((settings.ui_port, make_ui_app(ctx, settings_path)))
    try:
        for port, app in apps:
            runner = web.AppRunner(app, handler_cancellation=True)  # a client that disconnects cancels its job
            await runner.setup()
            service.runners.append(runner)
            await web.TCPSite(runner, "0.0.0.0", port).start()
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
    try:
        await stop.wait()
    finally:
        await service.stop()
