import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


IMAGE_BACKENDS = {"comfyui": "ComfyUI", "sdwebui": "Stable Diffusion WebUI", "custom": "Custom"}  # each one can unload its model


@dataclass
class Route:
    port: int
    kind: str  # "llm" or "image"
    profile: str = "plain"  # "plain" or "rp"
    max_tokens: int | None = None  # longest reply on this door, 0 for no limit; None falls back to the per-purpose caps
    allow: dict = field(default_factory=lambda: {"vision": True, "reasoning": True, "tools": True})
    name: str = ""  # shown instead of the default name
    backend: str = ""  # image doors: a key of IMAGE_BACKENDS
    address: str = ""  # image doors: where that program listens
    job_paths: list = field(default_factory=list)  # custom backend: POST paths that make a picture
    unload: str = ""  # custom backend: the call that frees its GPU memory, like "POST /unload"
    lan_only: bool = False  # ComfyUI door: its node/model installer (ComfyUI-Manager) answers the local network only
    skills: list = field(default_factory=list)  # text doors: names of the skills added to every request

    def title(self) -> str:
        if self.name:
            return self.name
        return f"{IMAGE_BACKENDS.get(self.backend, 'Image')} images" if self.kind == "image" else "Roleplay" if self.profile == "rp" else "General text"


def default_priority(routes: list["Route"]) -> list[dict]:
    """Roleplay doors first, then other text doors, then image doors: the order Ratatosk always used."""
    rank = lambda r: 0 if r.kind == "llm" and r.profile == "rp" else 1 if r.kind == "llm" else 2
    return [{"door": r.port} for r in sorted(routes, key=rank)]


def _default_routes() -> list[Route]:
    return [Route(11434, "llm", "plain"), Route(11435, "llm", "rp"), Route(8188, "image", backend="comfyui", address="http://127.0.0.1:8189")]


@dataclass
class Settings:
    routes: list[Route] = field(default_factory=_default_routes)
    ui_port: int = 5960
    hf_base_url: str = "https://huggingface.co"  # where "add a model" looks; changed in tests
    engine_port: int = 8081
    engine_dir: str = field(default_factory=lambda: str(Path.home() / "ratatosk" / "engine"))
    threads: int = field(default_factory=lambda: max(1, (os.cpu_count() or 2) // 2))
    model_folders: list[dict] = field(
        default_factory=lambda: [{"path": str(Path.home() / "models"), "label": "Models"}]
    )
    default_model: str = ""
    aliases: dict = field(default_factory=dict)
    max_tokens_cap: int = 1024  # longest reply on a roleplay route
    max_tokens_cap_plain: int = 0  # on other routes; 0 is no limit: a reply runs until it is done or the context is full
    idle_minutes: int = 30
    reserve_gb: int = 5
    image_wait_seconds: int = 600
    data_dir: str = "data"
    keep_content: int = 50  # how many of the newest requests keep their prompt and reply text
    mmproj_files: dict = field(default_factory=dict)  # model id -> vision file, for a model with none beside it
    image_max_tokens: int = 512  # most context one picture may take (a real camera frame measured about 500); larger ones are scaled down
    reply_reserve: int = 2048  # context kept free for a reply when sizing the engine; a 32k context halves the text speed here
    thinking_reserve: int = 16384  # the same for a model that thinks first: a long think on "high" runs to 8,000 tokens and more
    mmproj_on_gpu: bool = False  # on the 8 GB GPU the projector costs half the text speed; on the CPU a picture takes longer
    request_defaults: dict = field(default_factory=dict)  # model name or id -> request fields to add when the client left them out
    tuned_off: list = field(default_factory=list)  # model ids whose benchmark result is not applied
    skills_budget: int = 600  # tokens the selected skills may add before the Skills window warns
    github_api_url: str = "https://api.github.com"  # where "add a skill" looks; changed in tests. Updates use fixed addresses
    github_raw_url: str = "https://raw.githubusercontent.com"
    update_check: bool = True  # look for new commits on GitHub once a day; the Check now button works either way
    engine_auto_update: bool = True  # install a newer llama.cpp by itself when the daily check finds one
    priority: list | None = None  # ordered lines, first goes first; None means default_priority(routes), [] means no lines

    def rules(self) -> list[dict]:
        return default_priority(self.routes) if self.priority is None else self.priority

    def max_tokens_for(self, route: Route) -> int | None:
        """The longest reply this door allows, or None for no limit."""
        limit = route.max_tokens if route.max_tokens is not None else self.max_tokens_cap if route.profile == "rp" else self.max_tokens_cap_plain
        return limit or None


def load_settings(path: Path) -> Settings:
    path = Path(path)
    if not path.exists():
        return Settings()
    return settings_from_dict(json.loads(path.read_text(encoding="utf-8")))


def settings_from_dict(data: dict) -> Settings:
    known = {f.name for f in fields(Settings)}
    kwargs = {k: v for k, v in data.items() if k in known and k != "routes"}
    if kwargs.get("max_tokens_cap_plain") == 8192:  # the old default, saved by every install; the page never offered to change it
        kwargs["max_tokens_cap_plain"] = 0
    if "routes" in data:
        route_keys = {f.name for f in fields(Route)}
        legacy = data.get("comfy_url", "http://127.0.0.1:8189")  # before every image door had its own address
        old = lambda r: {**r, "kind": "image", "backend": "comfyui", "address": r.get("address") or legacy} if r.get("kind") == "comfy" else r
        kwargs["routes"] = [Route(**{k: v for k, v in old(r).items() if k in route_keys}) for r in data["routes"]]
    return Settings(**kwargs)


def save_settings(settings: Settings, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
