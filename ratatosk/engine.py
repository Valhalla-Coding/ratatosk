import asyncio
import os
import re
import time
from pathlib import Path
from typing import Callable

import aiohttp

from ratatosk.settings import Settings


SERVER_SUFFIX = ".exe" if os.name == "nt" else ""
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW: no console flashes up when Ratatosk itself runs hidden


class EngineError(Exception):
    pass


GENERIC = re.compile(r"failed to (create context|create_context|load model)|exiting due to|encountered an error while trying to fit")  # wrappers around the cause


def last_error(log_path: Path, start: int) -> str | None:
    """The engine's own reason for a failed start: the last error line it wrote after `start`, e.g.
    "unknown pre-tokenizer type: 'qwen4'". llama.cpp marks errors with " E " after the timestamp."""
    try:
        with open(log_path, "rb") as f:
            f.seek(start)
            lines = f.read()[-200_000:].decode(errors="replace").splitlines()
    except OSError:
        return None
    errors = [l for l in lines if re.match(r"^[\d.]+ E ", l) and not GENERIC.search(l)]
    if not errors:
        return None
    text = re.sub(r"^[\d.]+ E\s+(?:[a-z]{3,4}\s+)?\w+:\s*", "", errors[-1])  # timestamp, source tag, function name
    return re.sub(r"^(error loading model: )+", "", text).strip()[:300]


class Engine:
    """Starts, stops and health-checks one llama-server child process."""

    def __init__(self, settings: Settings, argv_override: Callable[[Path, int], list[str]] | None = None,
                 poll_seconds: float = 0.5, health_timeout: float = 300.0):
        self._settings = settings
        self._argv_override = argv_override
        self._poll = poll_seconds
        self._health_timeout = health_timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._mmproj: Path | None = None
        self._extra: tuple = ()
        self.loaded: tuple[Path, int] | None = None
        self.starting: tuple[Path, float] | None = None  # (model, monotonic start) while a model loads, for the Home tab

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._settings.engine_port}"

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc and self._proc.returncode is None else None

    def argv(self, model: Path, ctx: int, mmproj: Path | None = None, extra: tuple = ()) -> list[str]:
        s = self._settings
        argv = [f"{s.engine_dir}/backend/llama-server" + SERVER_SUFFIX, "--model", str(model), "--ctx-size", str(ctx),
                "--host", "127.0.0.1", "--port", str(s.engine_port), "--fit", "on", "--flash-attn", "on",
                "--parallel", "1", "--threads", str(s.threads)]
        if mmproj:  # measured on Idun: on the GPU the projector halves the text speed (12.9 vs 25.1 tok/s); on the CPU it does not
            argv += ["--mmproj", str(mmproj), "--image-max-tokens", str(s.image_max_tokens)]
            if not s.mmproj_on_gpu:
                argv.append("--no-mmproj-offload")
        if extra:  # tuned settings: flag/value pairs that replace the same flag above
            flags = set(extra[::2])
            kept, i = [], 0
            while i < len(argv):
                if argv[i] in flags:
                    i += 2
                    continue
                kept.append(argv[i])
                i += 1
            argv = kept + list(extra)
        return argv

    def _env(self) -> dict:
        backend = Path(self._settings.engine_dir) / "backend"
        # a build Ratatosk installed carries its own CUDA libraries; only LM Studio's copy needs the vendor folder
        vendor = "" if (backend / "ratatosk-engine.json").exists() else f":{self._settings.engine_dir}/vendor"
        libs = f"{backend}{vendor}"
        old = os.environ.get("LD_LIBRARY_PATH")
        return {**os.environ, "LD_LIBRARY_PATH": f"{libs}:{old}" if old else libs}

    async def ensure(self, model: Path, ctx: int, mmproj: Path | None = None, extra: tuple = ()) -> None:
        """Make sure llama-server is running this model (with this vision file and these tuned settings) at this context,
        (re)starting it if not."""
        model, extra = Path(model), tuple(extra)
        mmproj = Path(mmproj) if mmproj else None
        if self.loaded == (model, ctx) and self._mmproj == mmproj and self._extra == extra and self.pid is not None:
            return
        await self.stop()
        log_path = Path(self._settings.data_dir) / "engine.log"  # kept so a failed start can be diagnosed
        log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = self._argv_override(model, ctx) if self._argv_override else self.argv(model, ctx, mmproj, extra)
        self.starting = (model, time.monotonic())
        log_start = log_path.stat().st_size if log_path.exists() else 0
        try:
            try:
                with open(log_path, "ab") as log:
                    self._proc = await asyncio.create_subprocess_exec(*argv, env=self._env(), stdout=log, stderr=log,
                                                                      creationflags=NO_WINDOW)
            except OSError as exc:
                raise EngineError(f"cannot start the engine: {exc}") from exc
            try:
                await self._wait_healthy(self._proc)
            except EngineError as exc:
                await self.stop()
                reason = last_error(log_path, log_start)
                raise EngineError(f"{exc}: {reason}" if reason else str(exc)) from exc
            except BaseException:
                await self.stop()
                raise
        finally:
            self.starting = None
        self.loaded, self._mmproj, self._extra = (model, ctx), mmproj, extra

    async def _wait_healthy(self, proc: asyncio.subprocess.Process) -> None:
        deadline = time.monotonic() + self._health_timeout
        async with aiohttp.ClientSession() as session:
            while time.monotonic() < deadline:
                if proc.returncode is not None:
                    raise EngineError(f"the engine exited with code {proc.returncode} while starting")
                try:
                    async with session.get(f"{self.url}/health", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        if resp.status == 200:
                            return
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(self._poll)
        raise EngineError(f"the engine was not healthy after {self._health_timeout:.0f} s")

    async def stop(self) -> None:
        proc, self.loaded, self._mmproj, self._extra = self._proc, None, None, ()
        if proc is None:
            return
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 10)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if self._proc is proc:  # still set if this stop was cancelled half way: the next one then waits for the process too
            self._proc = None

    async def count_tokens(self, text: str) -> int | None:
        """Exact prompt length from the running engine, or None if it is not running."""
        if self.pid is None:
            return None
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{self.url}/tokenize", json={"content": text},
                                        timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    return len((await resp.json())["tokens"])
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError):
            return None

    async def count_chat(self, body: dict) -> int | None:
        """Exact length of a chat request as the model will read it: the engine renders it with the chat template
        (tool definitions, earlier tool calls and thinking included), then counts that. None if it cannot."""
        if self.pid is None:
            return None
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{self.url}/apply-template", json=body, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    prompt = (await resp.json())["prompt"]
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError, TypeError):
            return None
        return await self.count_tokens(prompt)

    async def progress(self) -> dict | None:
        """How far the running request is: prompt tokens read of all, reply tokens written. None if nothing runs."""
        if self.pid is None:
            return None
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.url}/slots", timeout=aiohttp.ClientTimeout(total=1.5)) as resp:
                    slot = next((s for s in await resp.json() if s.get("is_processing")), None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, TypeError, AttributeError):
            return None
        if slot is None:
            return None
        nxt = (slot.get("next_token") or [{}])[0]
        return {"prompt": slot.get("n_prompt_tokens"), "read": slot.get("n_prompt_tokens_processed"),
                "cached": slot.get("n_prompt_tokens_cache"), "written": nxt.get("n_decoded"), "left": nxt.get("n_remain")}
