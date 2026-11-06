"""The Settings page's skill list: what is installed, what each costs, and adding or removing skills."""
import asyncio
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
from aiohttp import web

from ratatosk import skills
from ratatosk.gateway_llm import AppContext
from ratatosk.settings import save_settings

GITHUB = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?(?:[/?#]|$)|^([\w.-]+/[\w.-]+)$")
COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
SKILL_PATH = re.compile(r"^(?:[\w.-]+/)*SKILL\.md$")
HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "ratatosk-skills"}


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def folder_name(path: str, repo: str) -> str:
    """A safe folder name for a skill found at `path` in `repo`: its own folder, or the repository's name for one at the top."""
    parts = path.split("/")
    raw = parts[-2] if len(parts) > 1 else repo.split("/")[-1]
    return re.sub(r"[^a-z0-9_-]+", "-", raw.lower()).strip("-_")[:64] or "skill"


def add_routes(app: web.Application, ctx: AppContext, settings_path: Path) -> None:
    settings = ctx.settings

    def root() -> Path:
        return skills.skills_dir(settings.data_dir)

    async def count(text: str) -> tuple[int, bool]:
        """Tokens a text takes: the running engine's exact count, else an estimate (and which one it was)."""
        exact = await ctx.engine.count_tokens(text)
        return (exact, True) if exact is not None else (skills.estimate_tokens(text), False)

    async def describe(s: skills.Skill) -> dict:
        tokens, exact = await count(s.text)
        return {"name": s.name, "title": s.title, "description": s.description, "position": s.position, "trigger": list(s.trigger),
                "tokens": tokens, "exact": exact, "bytes": len(s.text.encode()), "source": s.source}

    async def list_skills(_):
        return web.json_response([await describe(s) for s in skills.load_all(root())])

    async def show(request: web.Request):
        name = request.match_info["name"]
        found = skills.load_selected(root(), [name])
        return web.json_response({"name": name, "text": found[0].text}) if found else _error(404, "no such skill")

    async def remove(request: web.Request):
        name = request.match_info["name"]
        if not skills.NAME.match(name) or not (root() / name).is_dir():
            return _error(404, "no such skill")
        shutil.rmtree(root() / name)
        for route in settings.routes:
            route.skills = [n for n in route.skills if n != name]
        save_settings(settings, settings_path)
        return web.json_response({"removed": name})

    async def github_json(session: aiohttp.ClientSession, path: str):
        async with session.get(f"{settings.github_api_url.rstrip('/')}{path}", headers=HEADERS) as resp:
            if resp.status == 404:
                raise FileNotFoundError(path)
            if resp.status in (403, 429):
                raise PermissionError("GitHub is limiting requests right now. Try again later.")
            resp.raise_for_status()
            return await resp.json()

    async def find(request: web.Request):
        """Every SKILL.md in a public GitHub repository. Only called when the user asks."""
        try:
            url = (await request.json()).get("url", "")
        except (ValueError, AttributeError):
            url = ""
        match = GITHUB.match(url.strip()) if isinstance(url, str) else None
        if not match:
            return _error(400, "that does not look like a GitHub address (owner/repo or a github.com link)")
        repo = match[1] or match[2]
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
                commit = (await github_json(session, f"/repos/{repo}/commits/HEAD"))["sha"]
                tree = await github_json(session, f"/repos/{repo}/git/trees/{commit}?recursive=1")
        except FileNotFoundError:
            return _error(404, f"GitHub has no public repository {repo}")
        except PermissionError as exc:
            return _error(429, str(exc))
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError) as exc:
            return _error(502, f"could not reach GitHub: {exc}")
        found = [{"path": e["path"], "name": folder_name(e["path"], repo), "bytes": e.get("size", 0)}
                 for e in tree.get("tree", []) if e.get("type") == "blob" and SKILL_PATH.match(e.get("path", "")) and e.get("size", 0) <= skills.MAX_BYTES]
        installed = {s.name for s in skills.load_all(root())}
        for f in found:
            f["tokens"], f["installed"] = skills.estimate_tokens("x" * f["bytes"]), f["name"] in installed
        return web.json_response({"repo": repo, "commit": commit, "skills": found, "truncated": bool(tree.get("truncated"))})

    async def fetch_in(request: web.Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        repo, commit, paths = body.get("repo", ""), body.get("commit", ""), body.get("paths")
        if not (isinstance(repo, str) and GITHUB.match(repo) and isinstance(commit, str) and COMMIT.match(commit)
                and isinstance(paths, list) and paths and all(isinstance(p, str) and SKILL_PATH.match(p) and ".." not in p.split("/") for p in paths)):
            return _error(400, "send a repository, a commit and the SKILL.md paths to add")
        added = []
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                for path in paths:
                    async with session.get(f"{settings.github_raw_url.rstrip('/')}/{repo}/{commit}/{path}", headers=HEADERS) as resp:
                        resp.raise_for_status()
                        data = await resp.read()
                    if len(data) > skills.MAX_BYTES:
                        return _error(413, f"{path} is larger than {skills.MAX_BYTES // 1000} KB")
                    name, folder = folder_name(path, repo), root() / folder_name(path, repo)
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "SKILL.md").write_bytes(data)
                    (folder / "source.json").write_text(json.dumps({"repo": repo, "path": path, "commit": commit,
                                                                    "imported": datetime.now(timezone.utc).strftime("%Y-%m-%d")}), encoding="utf-8")
                    added.append(name)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return _error(502, f"could not fetch from GitHub: {exc}")
        return web.json_response({"added": added})

    app.router.add_get("/api/skills", list_skills)
    app.router.add_post("/api/skills/find", find)
    app.router.add_post("/api/skills/import", fetch_in)
    app.router.add_get("/api/skills/{name}", show)
    app.router.add_delete("/api/skills/{name}", remove)
