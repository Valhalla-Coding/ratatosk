import asyncio
import time

import aiohttp
from aiohttp import WSMsgType, web

from ratatosk.gateway_llm import AppContext
from ratatosk.gpuqueue import Preempted
from ratatosk.priority import rank_request
from ratatosk.scheduler import GpuBusy
from ratatosk.settings import Route

SESSION = web.AppKey("session", aiohttp.ClientSession)
# Host is deliberately forwarded: ComfyUI refuses a request whose Host is loopback but whose Origin is a LAN address.
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "content-length"}
MAX_BODY = 256 * 2**20  # image uploads and large workflows go through this app


def _clean(headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def make_image_app(route: Route, ctx: AppContext) -> web.Application:
    backend = ctx.backends[route.port]
    base = backend.base

    async def start_session(app):
        app[SESSION] = aiohttp.ClientSession(auto_decompress=False, timeout=aiohttp.ClientTimeout(total=None))  # compressed bodies pass untouched; a picture may take minutes

    async def close_session(app):
        await app[SESSION].close()

    async def prompt(request: web.Request):
        """Queued image jobs: wait for the GPU, free the model, then hand the job to ComfyUI."""
        body = await request.read()
        headers = _clean(request.headers)
        started, waited, status, error = time.monotonic(), None, "ok", None

        async def forward():
            nonlocal waited, status, error
            waited = time.monotonic() - started  # the wait for the GPU, including stopping the text engine
            try:
                async with request.app[SESSION].post(base() + request.path_qs, data=body, headers=headers) as up:
                    if up.status >= 400:
                        status, error = "error", f"{route.title()} answered {up.status}"
                    return web.Response(body=await up.read(), status=up.status, headers=_clean(up.headers))
            except asyncio.CancelledError:
                if backend.blocking:  # the program is still drawing for a caller that is gone, or was pushed aside
                    await asyncio.shield(backend.interrupt())
                raise

        try:
            rank = rank_request(ctx.settings, route, request.remote, request.headers.get("User-Agent", ""))
            return await ctx.scheduler.run_image(forward, rank, backend)
        except GpuBusy as exc:
            status, error = "error", f"GPU busy: {exc}"
            return web.json_response({"error": error}, status=503)
        except Preempted as exc:
            status, error = "dropped", str(exc)
            return web.json_response({"error": error}, status=503)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            status, error = "error", f"{route.title()} did not answer: {exc}"
            return web.json_response({"error": error}, status=502)
        except asyncio.CancelledError:
            status, error = "cancelled", "the client disconnected"
            raise
        finally:  # an image job has no tokens; "seconds" is the time until ComfyUI took the job, not the drawing time
            ctx.db.log_request(str(route.port), "image", "-", 0, 0, 0, time.monotonic() - started, status,
                               client=request.remote, user_agent=request.headers.get("User-Agent", "")[:200],
                               path=request.path, stream=0, queue_seconds=waited, error=error)

    async def proxy_ws(request: web.Request):
        server = web.WebSocketResponse(max_msg_size=0)  # ComfyUI sends large preview frames
        await server.prepare(request)
        url = base().replace("http", "ws", 1) + request.path_qs
        async with request.app[SESSION].ws_connect(url, max_msg_size=0) as client:
            async def pump(src, dst):
                async for msg in src:
                    if msg.type == WSMsgType.TEXT:
                        await dst.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await dst.send_bytes(msg.data)
                    else:
                        break

            tasks = [asyncio.ensure_future(pump(server, client)), asyncio.ensure_future(pump(client, server))]
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
        await server.close()
        return server

    async def passthrough(request: web.Request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await proxy_ws(request)
        body = await request.read()
        async with request.app[SESSION].request(request.method, base() + request.path_qs, data=body or None,
                                                headers=_clean(request.headers), allow_redirects=False) as up:
            resp = web.StreamResponse(status=up.status, headers=_clean(up.headers))
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp

    app = web.Application(client_max_size=MAX_BODY)
    app.on_startup.append(start_session)
    app.on_cleanup.append(close_session)
    for path in backend.job_paths():  # a path that is not listed here just passes through
        app.router.add_post(path, prompt)
    app.router.add_route("*", "/{tail:.*}", passthrough)
    return app
