import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import aiohttp
from aiohttp import web

from ratatosk import skills
from ratatosk.buckets import BUCKETS, needed_ctx
from ratatosk.db import Db
from ratatosk.engine import Engine, EngineError
from ratatosk.gpuqueue import Preempted
from ratatosk.priority import rank_request
from ratatosk.models import Model, resolve
from ratatosk.scheduler import Scheduler
from ratatosk.settings import Route, Settings


SESSION = web.AppKey("session", aiohttp.ClientSession)


@dataclass
class AppContext:
    settings: Settings
    scheduler: Scheduler
    engine: Engine
    db: Db
    models_provider: Callable[[], list[Model]]
    backends: dict = field(default_factory=dict)  # image door port -> ImageBackend
    updates: object = None  # an updates.Updates, when the service runs
    open_doors: object = None  # async callable that opens or closes listeners to match the settings
    tuner: object = None  # a tuner.Tuner, when the service runs
    engine_updates: object = None  # an enginestore.EngineUpdates, when the service runs
    restart: object = None  # called to restart the service after an update


PICTURE_TYPES = ("image_url", "input_image", "image")  # OpenAI chat, OpenAI Responses, Anthropic
CAP_FIELD = {  # every generation path Ratatosk queues, and how that API spells its reply length
    "/v1/chat/completions": "max_tokens", "/v1/completions": "max_tokens", "/v1/messages": "max_tokens",
    "/v1/responses": "max_output_tokens", "/completion": "n_predict", "/infill": "n_predict",
}
LENGTH_FIELDS = ("max_tokens", "n_predict", "max_completion_tokens", "max_output_tokens")


def _blocks_text(content) -> str:
    """Text of one message: a string, or a list of typed blocks (the three chat APIs spell them alike)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return " ".join(_block_text(p) for p in content)


def _block_text(p) -> str:
    """Everything in a block or message that the model reads: text, earlier thinking, tool calls and their results.
    Agents carry most of their prompt in these, so leaving them out undercounts badly."""
    if not isinstance(p, dict):
        return ""
    if p.get("type") in PICTURE_TYPES:
        return "[image]"
    parts = [p[k] for k in ("text", "thinking", "reasoning_content", "reasoning", "arguments", "output") if isinstance(p.get(k), str)]
    parts += [json.dumps(p[k]) for k in ("input", "tool_calls", "function") if isinstance(p.get(k), (dict, list))]  # tool use
    parts += [_blocks_text(p[k]) for k in ("content", "summary") if isinstance(p.get(k), (str, list))]  # tool results, nested
    return " ".join(x for x in parts if x)


def _prompt_text(body: dict) -> str:
    """All the text a request carries, in any of the supported APIs; pictures appear as [image]."""
    parts = [_blocks_text(body.get("instructions")), _blocks_text(body.get("system"))]  # Responses, Anthropic
    for key in ("messages", "input"):
        value = body.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(_block_text(m) for m in value)
    for key in ("prompt", "input_prefix", "input_suffix"):  # completions, llama.cpp native, infill
        value = body.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(map(str, value))
        elif isinstance(value, dict):  # native /completion with pictures: {"prompt_string": ..., "multimodal_data": [...]}
            parts.append(str(value.get("prompt_string", "")))
    return "\n".join(p for p in parts if p)


def _count_pictures(body: dict) -> int:
    count = 0
    for key in ("messages", "input"):
        for m in body.get(key) if isinstance(body.get(key), list) else []:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                count += sum(1 for p in content if isinstance(p, dict) and p.get("type") in PICTURE_TYPES)
    return count


def _asked_tokens(body: dict) -> int | None:
    """The reply length the client asked for, if it is a sensible number."""
    def positive(value):
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    return next((v for v in map(positive, (body.get(k) for k in LENGTH_FIELDS)) if v), None)


def _thinks(body: dict, can_reason: bool) -> bool:
    """Will the model think before it answers? Unless the request (or the door) turned thinking off, a model that can, does."""
    if not can_reason:
        return False
    kwargs, think = body.get("chat_template_kwargs") or {}, body.get("thinking")
    reasoning = body.get("reasoning")
    effort = body.get("reasoning_effort") or (reasoning.get("effort") if isinstance(reasoning, dict) else None)
    return not (kwargs.get("enable_thinking") is False or body.get("think") is False or effort in ("none", "minimal")
                or (isinstance(think, dict) and think.get("type") == "disabled"))


def _capped_tokens(body: dict, cap: int) -> int:
    """The reply length to allow: what the client asked for, never more than the cap."""
    return min(_asked_tokens(body) or cap, cap)  # -1 would mean "until the context is full" to llama-server


def _clip(text: str, keep: int = 120_000) -> str:
    """A very long prompt is stored as its beginning and its end, which is where the instructions usually are."""
    return text if len(text) <= keep else text[:20_000] + f"\n[... {len(text) - keep} characters left out ...]\n" + text[-100_000:]


def _docs(raw: bytes, content_type: str) -> list:
    """The JSON documents of a streamed or a plain reply; lines that do not parse are left out."""
    if "event-stream" not in content_type:
        try:
            return [json.loads(raw)]
        except ValueError:
            return []
    docs = []
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("data:") and "[DONE]" not in line:
            try:
                docs.append(json.loads(line[5:]))
            except ValueError:
                pass
    return docs


def hit_limit(raw: bytes, content_type: str) -> bool:
    """Did the reply stop because it ran out of room (its length limit or the context), not because it was done?"""
    for doc in _docs(raw, content_type):
        if not isinstance(doc, dict):
            continue
        if any(isinstance(c, dict) and c.get("finish_reason") == "length" for c in doc.get("choices") or []):  # OpenAI
            return True
        delta = doc.get("delta") if isinstance(doc.get("delta"), dict) else {}
        if "max_tokens" in (doc.get("stop_reason"), delta.get("stop_reason")):  # Anthropic
            return True
        response = doc.get("response") if isinstance(doc.get("response"), dict) else doc
        if response.get("status") == "incomplete":  # Responses
            return True
        if doc.get("truncated") is True or doc.get("stop_type") == "limit":  # llama.cpp native
            return True
    return False


def parse_reply(raw: bytes, content_type: str) -> tuple[str, int | None, float | None]:
    """The reply text, its length in tokens and its speed, from a streamed or a plain completion response."""
    docs = _docs(raw, content_type)
    pieces, usage, timings = [], None, None
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        for choice in doc.get("choices") or []:  # OpenAI chat and completions
            piece = choice.get("text") or (choice.get("delta") or {}).get("content") or (choice.get("message") or {}).get("content")
            if isinstance(piece, str):
                pieces.append(piece)
        content = doc.get("content")  # llama.cpp native (a string) and Anthropic (a list of blocks)
        if isinstance(content, str):
            pieces.append(content)
        elif isinstance(content, list):
            pieces.extend(b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str))
        delta = doc.get("delta")  # Anthropic and Responses stream events
        if isinstance(delta, dict) and isinstance(delta.get("text"), str):
            pieces.append(delta["text"])
        elif isinstance(delta, str):
            pieces.append(delta)
        for item in doc.get("output") or []:  # a plain Responses reply
            for block in (item.get("content") or []) if isinstance(item, dict) else []:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    pieces.append(block["text"])
        usage, timings = doc.get("usage") or usage, doc.get("timings") or timings
    used, timed = usage or {}, timings or {}
    native = next((d["tokens_predicted"] for d in reversed(docs) if isinstance(d, dict) and d.get("tokens_predicted")), None)
    tokens = used.get("completion_tokens") or used.get("output_tokens") or timed.get("predicted_n") or native
    return "".join(pieces), tokens, timed.get("predicted_per_second")


TOOL_FIELDS = ("tools", "tool_choice", "functions", "function_call")


def apply_allow(body: dict, allow: dict, can_reason: bool) -> str | None:
    """Take out what a door does not allow. Returns an error message when the request cannot be served at all."""
    if not allow.get("vision", True) and _count_pictures(body):
        return "pictures are turned off on this door"
    if not allow.get("tools", True):
        for field in TOOL_FIELDS:
            body.pop(field, None)
    if not allow.get("reasoning", True) and can_reason:  # forced: the client's own setting does not win here
        body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "enable_thinking": False}
    return None


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def make_llm_app(route: Route, ctx: AppContext) -> web.Application:
    def live() -> Route:
        """The door as the settings now describe it: a save replaces the Route objects, and this app keeps the old one.
        A changed purpose needs a restart (this app was built for the old one), so only the same kind of door is taken over."""
        return next((r for r in ctx.settings.routes if (r.port, r.kind, r.profile) == (route.port, route.kind, route.profile)), route)

    def rank_of(request: web.Request):
        return rank_request(ctx.settings, live(), request.remote, request.headers.get("User-Agent", ""))

    # A reply that ran out of room raises the roof for that client and model, so sending it again works:
    # roofs holds a longer reply limit, floors a bigger context. Kept until Ratatosk restarts.
    roofs: dict[tuple[str, str], int] = {}
    floors: dict[tuple[str, str], int] = {}

    async def start_session(app):
        # No total timeout: a slow model needs minutes for one reply, and the default of 300 s would cut it off.
        app[SESSION] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))

    async def close_session(app):
        await app[SESSION].close()

    async def list_models(_):
        ids = list(ctx.settings.aliases) + [m.id for m in ctx.models_provider()]
        return web.json_response({"object": "list", "data": [{"id": i, "object": "model"} for i in dict.fromkeys(ids)]})

    def ollama_entry(m):
        stamp = datetime.fromtimestamp(m.path.stat().st_mtime, timezone.utc).isoformat() if m.path.exists() else ""
        return {"name": m.id, "model": m.id, "modified_at": stamp, "size": m.size, "digest": "",
                "details": {"format": "gguf", "family": "", "parameter_size": "", "quantization_level": ""}}

    async def ollama_tags(_):
        """Port 11434 is Ollama's, so clients look for Ollama here; tell them which models there are.
        Chats still go through /v1, which is what these clients use for an OpenAI-compatible server."""
        return web.json_response({"models": [ollama_entry(m) for m in ctx.models_provider()]})

    async def ollama_ps(_):
        loaded = ctx.engine.loaded
        name = Path(loaded[0]).name if loaded and ctx.engine.pid is not None else None
        return web.json_response({"models": [{**ollama_entry(m), "size_vram": m.size} for m in ctx.models_provider() if m.path.name == name]})

    async def complete(request: web.Request):
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "the request body is not valid JSON")
        if not isinstance(body, dict):
            return _error(400, "the request body must be a JSON object")
        name = body.get("model", "")
        model = resolve(name, ctx.models_provider(), ctx.settings.aliases, ctx.settings.default_model)
        if model is None:
            return _error(404, f"unknown model {name!r}, and no default model is set")
        if not model.path.exists():
            return _error(503, f"the file for model {model.id!r} is missing; its drive is probably not mounted")

        defaults = {**ctx.settings.request_defaults.get(model.id, {}), **ctx.settings.request_defaults.get(name, {})}
        for key, value in defaults.items():  # what the client set wins; settings inside a dict (chat_template_kwargs) are merged
            if isinstance(value, dict) and isinstance(body.get(key), dict):
                body[key] = {**value, **body[key]}
            elif key not in body:
                body[key] = value
        refused = apply_allow(body, live().allow, getattr(model, "capabilities", {}).get("reasoning", True))
        if refused:
            return _error(400, refused)
        injected = None
        if live().skills:  # skills go in before the prompt is measured, so they count towards the context it needs
            injected = skills.inject(body, skills.load_selected(skills.skills_dir(ctx.settings.data_dir), live().skills),
                                     request.path, _prompt_text(body))
        pictures = _count_pictures(body)
        if pictures and model.mmproj is None:
            return _error(400, f"model {model.id!r} cannot read pictures: it has no vision file "
                               "(put one beside it, or set it under mmproj_files in Settings)")
        asked = _asked_tokens(body)
        who = rank_of(request).who or request.remote or "?"
        key = (who, model.id)
        limit = ctx.settings.max_tokens_for(live())
        if limit and key in roofs:
            limit = max(limit, roofs[key])
        capped = _capped_tokens(body, limit) if limit else asked  # None: no limit, the reply runs until the context is full
        if capped is not None:
            for field in LENGTH_FIELDS:  # the cap goes into whatever this API calls the reply length, and into any other the client set
                if field in body or field == CAP_FIELD.get(request.path):
                    body[field] = capped
        text = _prompt_text(body)
        if body.get("tools"):  # coding agents send thousands of tokens of tool definitions; they fill the context too
            text += "\n" + json.dumps(body["tools"])
        prompt_tokens = await ctx.engine.count_chat(body) if request.path == "/v1/chat/completions" else None
        if prompt_tokens is None:
            prompt_tokens = await ctx.engine.count_tokens(text)
        if prompt_tokens is None:
            prompt_tokens = len(text) // 3
        prompt_tokens += pictures * ctx.settings.image_max_tokens  # the engine cannot count these ahead; assume the most
        room = ctx.settings.thinking_reserve if _thinks(body, getattr(model, "capabilities", {}).get("reasoning", False)) else ctx.settings.reply_reserve
        reserve = room if capped is None else capped if key in roofs else min(capped, room)  # a raised roof needs the room too
        needed = max(needed_ctx(prompt_tokens, reserve), floors.get(key, 0))  # otherwise a longer reply simply ends at the context limit
        if needed > ctx.scheduler.limit_bucket():
            return _error(413, f"the request needs about {needed} tokens of context; the limit is {ctx.scheduler.limit_bucket()}")

        started, status, reply_started = time.monotonic(), "ok", False
        waited, error, content_type, raw, tail = None, None, "", bytearray(), bytearray()  # kept for the request log
        added = None
        if injected and injected["names"]:  # what the skills cost this request, for the log
            added = await ctx.engine.count_tokens(injected["text"])
            added = skills.estimate_tokens(injected["text"]) if added is None else added
        if injected and injected["notes"]:
            error = "skills: " + injected["notes"][0]

        async def forward(engine_url: str):
            nonlocal reply_started, waited, content_type
            waited = time.monotonic() - started  # includes freeing ComfyUI and starting the engine, if that was needed
            async with request.app[SESSION].post(engine_url + request.path, json=body) as upstream:
                content_type = upstream.headers.get("Content-Type", "application/json")
                resp = web.StreamResponse(status=upstream.status, headers={"Content-Type": content_type})
                await resp.prepare(request)
                reply_started = True
                async for chunk in upstream.content.iter_any():
                    if len(raw) < 400_000:
                        raw.extend(chunk)
                    else:  # the end says why the reply stopped and how long it was: always keep it
                        tail.extend(chunk)
                        del tail[:-65_536]
                    await resp.write(chunk)
                await resp.write_eof()
                return resp

        try:
            return await ctx.scheduler.run_llm(rank_of(request), model, needed, forward, prompt_tokens)
        except Preempted as exc:
            status, error = "dropped", str(exc)
            if not reply_started:
                return _error(503, str(exc))
            raise  # part of the reply is out already; the connection is cut
        except EngineError as exc:
            status, error = "error", str(exc)
            return _error(502, str(exc))
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            if not reply_started:
                return _error(502, f"the engine did not answer: {exc}")
            raise  # the reply was already under way; dropping the connection is all that is left
        except asyncio.CancelledError:
            status, error = "cancelled", "the client disconnected"
            raise
        finally:
            whole = bytes(raw) + (b"\n" + bytes(tail) if tail else b"")  # a line cut at the seam is skipped
            reply, out_tokens, speed = parse_reply(whole, content_type)
            ran_out = out_tokens is not None and (capped is None or out_tokens < capped)  # the context ended first
            if status == "ok" and (ran_out or asked is None or asked > capped) and hit_limit(whole, content_type):  # not a limit the client chose
                status, error = "limit", raise_roof(key, capped, out_tokens, prompt_tokens)
            ctx.db.log_request(str(route.port), route.profile, model.id,
                               ctx.engine.loaded[1] if ctx.engine.loaded else 0,
                               prompt_tokens, out_tokens or 0, time.monotonic() - started, status,
                               client=request.remote, user_agent=request.headers.get("User-Agent", "")[:200],
                               path=request.path, stream=int(bool(body.get("stream"))), max_tokens_asked=asked,
                               max_tokens=capped, queue_seconds=waited, tokens_per_second=speed, error=error,
                               prompt_text=_clip(text), reply_text=reply or None,
                               skills=", ".join(injected["names"]) if injected and injected["names"] else None, skills_tokens=added)

    def raise_roof(key: tuple[str, str], capped: int | None, written: int | None, prompt_tokens: int) -> str:
        """After a reply ran out of room: make the next one from the same client and model fit, and say what was done."""
        largest = ctx.scheduler.limit_bucket()
        loaded = ctx.engine.loaded[1] if ctx.engine.loaded else 0
        if capped is not None and (written is None or written >= capped):  # Ratatosk's own reply limit ran out, often on a long think
            room = int(largest / 1.25) - prompt_tokens  # what still fits beside the prompt in the largest context
            more = min(capped * 2, room)
            if more <= capped:
                return f"reached the reply limit of {capped:,} tokens, and the largest context has no room for a longer reply"
            roofs[key] = more
            return f"reached the reply limit of {capped:,} tokens; the next request gets {more:,}"
        bigger = next((b for b in BUCKETS if loaded < b <= largest), None)
        if bigger is None:
            return f"ran out of context at {loaded:,} tokens, the largest allowed"
        floors[key] = bigger
        return f"ran out of context at {loaded:,} tokens; the next request gets {bigger:,}"

    def default_model():
        return resolve("", ctx.models_provider(), ctx.settings.aliases, ctx.settings.default_model)

    async def relay(request: web.Request, engine_url: str) -> web.Response:
        """Hand a small request to the engine as it is, and return its answer as it is."""
        body = await request.read() if request.can_read_body else None
        headers = {"Content-Type": request.headers.get("Content-Type", "application/json")} if body else {}
        async with request.app[SESSION].request(request.method, engine_url + request.path, data=body, headers=headers) as up:
            return web.Response(body=await up.read(), status=up.status,
                                headers={"Content-Type": up.headers.get("Content-Type", "application/json")})

    async def with_engine(request: web.Request):
        """Quick endpoints that need a loaded model (tokenize and so on): the default model is started if none is running."""
        if ctx.engine.pid is not None:
            return await relay(request, ctx.engine.url)
        model = default_model()
        if model is None:
            return _error(503, "no model is loaded and no default model is set")
        try:
            return await ctx.scheduler.run_llm(rank_of(request), model, 1, lambda url: relay(request, url))
        except EngineError as exc:
            return _error(502, str(exc))

    async def props(request: web.Request):
        if ctx.engine.pid is not None:
            return await relay(request, ctx.engine.url)
        model = default_model()
        if model is None:
            return _error(503, "no default model is set")
        return web.json_response({"default_generation_settings": {"n_ctx": BUCKETS[0], "params": {}}, "total_slots": 1,
                                  "model_path": str(model.path), "modalities": {"vision": model.mmproj is not None},
                                  "chat_template": "", "build_info": "ratatosk"})

    async def health(_):
        return web.json_response({"status": "ok"})  # Ratatosk is up; the model is loaded when a request needs it

    async def engine_list(request: web.Request):
        if ctx.engine.pid is not None:
            return await relay(request, ctx.engine.url)
        return web.json_response([])

    async def unsupported(request: web.Request):
        kind = "reranking" if "rerank" in request.path else "embedding" if "embed" in request.path else None
        status, message = (501, f"no {kind} model is configured yet") if kind else (404, f"{request.path} is not supported by Ratatosk")
        ctx.db.log_request(str(route.port), route.profile, "-", 0, 0, 0, 0.0, "unsupported", client=request.remote,
                           user_agent=request.headers.get("User-Agent", "")[:200], path=request.path, stream=0, error=message)
        return _error(status, message)

    app = web.Application(client_max_size=16 * 2**20)  # a long chat history is far bigger than aiohttp's 1 MiB default
    app.on_startup.append(start_session)
    app.on_cleanup.append(close_session)
    app.router.add_get("/v1/models", list_models)
    app.router.add_get("/models", list_models)  # for clients given the address without /v1
    app.router.add_get("/api/tags", ollama_tags)
    app.router.add_get("/api/ps", ollama_ps)
    for path in CAP_FIELD:
        app.router.add_post(path, complete)
    for path in ("/tokenize", "/detokenize", "/apply-template"):
        app.router.add_post(path, with_engine)
    app.router.add_get("/props", props)
    app.router.add_get("/health", health)
    app.router.add_get("/slots", engine_list)
    app.router.add_get("/lora-adapters", engine_list)
    app.router.add_route("*", "/{tail:.*}", unsupported)  # anything else: a clear answer, and a line in the log
    return app
