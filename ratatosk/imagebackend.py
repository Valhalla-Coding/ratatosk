import asyncio
from typing import Callable

import aiohttp

from ratatosk.comfy import Comfy
from ratatosk.settings import Route

# A backend is only usable if it can give its GPU memory back (`free`): without that a text model could
# not be started after a picture. It also says how to tell that it is still busy and how to stop it.
SD_JOBS = ["/sdapi/v1/txt2img", "/sdapi/v1/img2img", "/sdapi/v1/extra-single-image", "/sdapi/v1/extra-batch-images"]  # the last two upscale on the GPU
COMFY_JOBS = ["/prompt", "/api/prompt"]
HTTP_METHODS = ("GET", "POST", "PUT", "DELETE")


def parse_call(text: str) -> tuple[str, str]:
    """"POST /unload" -> ("POST", "/unload"). Raises ValueError for anything else."""
    parts = text.split()
    if len(parts) != 2 or parts[0].upper() not in HTTP_METHODS or not parts[1].startswith("/"):
        raise ValueError('a call looks like "POST /unload"')
    return parts[0].upper(), parts[1]


class ImageBackend:
    """What the scheduler asks of one image door's program. Reads the route afresh, so a changed address takes effect at once."""

    def __init__(self, route_of: Callable[[], Route], session: aiohttp.ClientSession, **comfy_options):
        self._route_of, self._session, self._comfy_options = route_of, session, comfy_options

    @property
    def route(self) -> Route:
        return self._route_of()

    @property
    def kind(self) -> str:
        return self.route.backend

    def base(self) -> str:
        return self.route.address.rstrip("/")

    def job_paths(self) -> list[str]:
        return COMFY_JOBS if self.kind == "comfyui" else SD_JOBS if self.kind == "sdwebui" else list(self.route.job_paths)

    @property
    def blocking(self) -> bool:
        """True when the job call stays open until the picture exists (ComfyUI answers at once and draws afterwards)."""
        return self.kind != "comfyui"

    def _comfy(self) -> Comfy:
        return Comfy(self.base(), self._session, **self._comfy_options)

    async def _call(self, method: str, path: str, **kwargs):
        async with self._session.request(method, self.base() + path, **kwargs) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None) if resp.content_length != 0 else None

    async def free(self) -> None:
        if self.kind == "comfyui":
            await self._comfy().free()
        elif self.kind == "sdwebui":
            await self._call("POST", "/sdapi/v1/unload-checkpoint")
        else:
            await self._call(*parse_call(self.route.unload))

    async def pending(self) -> int:
        """Jobs still running or queued; a custom backend cannot say, so it counts as idle once its job call returns."""
        if self.kind == "comfyui":
            return await self._comfy().pending()
        if self.kind == "sdwebui":
            state = ((await self._call("GET", "/sdapi/v1/progress?skip_current_image=true")) or {}).get("state") or {}
            count = int(state.get("job_count") or 0)
            return 1 if count < 0 else count  # -1 means a job has begun and its size is not known yet
        return 0

    async def interrupt(self) -> None:
        if self.kind == "comfyui":
            await self._comfy().interrupt()
        elif self.kind == "sdwebui":
            await self._call("POST", "/sdapi/v1/interrupt")


class ImageBackends:
    """All image doors' programs, as the scheduler sees them: any of them may hold GPU memory."""

    def __init__(self, backends: Callable[[], list[ImageBackend]]):
        self._backends = backends  # asked every time: doors come and go while the service runs

    @property
    def backends(self) -> list[ImageBackend]:
        return self._backends()

    async def free(self) -> None:
        await asyncio.gather(*(b.free() for b in self.backends), return_exceptions=True)  # one that is down must not stop the rest

    async def free_others(self, keep: "ImageBackend") -> None:
        """Before `keep` draws: every other image program gives its GPU memory back."""
        await asyncio.gather(*(b.free() for b in self.backends if b is not keep), return_exceptions=True)

    async def pending(self) -> int:
        counts = await asyncio.gather(*(b.pending() for b in self.backends), return_exceptions=True)
        return sum(c for c in counts if isinstance(c, int))

    async def interrupt(self) -> None:
        await asyncio.gather(*(b.interrupt() for b in self.backends), return_exceptions=True)
