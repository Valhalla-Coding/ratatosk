import asyncio
import sys
from pathlib import Path
from datetime import datetime, timezone

import aiohttp

from ratatosk.engine import NO_WINDOW
from ratatosk.settings import Settings

REPO = "Valhalla-Coding/ratatosk"  # fixed on purpose: where code comes from must not be a setting anyone on the network can edit
DAY_SECONDS = 24 * 3600
HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "ratatosk-update-check"}


class UpdateError(Exception):
    pass


def checkout_root() -> Path | None:
    """The git checkout this copy was installed from (the installers put the virtualenv inside it), if there is one."""
    root = Path(sys.prefix).parent
    return root if (root / ".git").exists() and (root / "pyproject.toml").exists() else None


class Updates:
    """Asks GitHub whether the branch has commits this build lacks, and can pull them into a git checkout.

    Builds are commits (see build.py), so the question is GitHub's "compare <this commit>...main"."""

    def __init__(self, settings: Settings, session: aiohttp.ClientSession, build: str,
                 api: str | None = None, root: Path | None = None, reinstall: list[str] | None = None):
        self.settings, self._session, self.build, self._api = settings, session, build, api
        self.root = root if root is not None else checkout_root()
        self._reinstall = reinstall or [sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(self.root)]
        self.result: dict | None = None

    def _done(self, state: str, message: str, **extra) -> dict:
        self.result = {"state": state, "message": message, "build": self.build, "latest": None, "behind": 0,
                       "checked": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "can_apply": self.root is not None, **extra}
        return self.result

    async def check(self) -> dict:
        repo, sha = REPO, self.build.split()[0]
        if self.build == "dev":
            return self._done("unknown", "This copy does not know which commit it is, so it cannot be compared.")
        url = f"{(self._api or self.settings.github_api_url).rstrip('/')}/repos/{repo}/compare/{sha}...main"
        try:
            async with self._session.get(url, headers=HEADERS, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 404:
                    return self._done("unknown", "GitHub does not know this build (not pushed yet).")
                if resp.status in (403, 429):
                    return self._done("error", "GitHub is limiting requests right now. Try again later.")
                resp.raise_for_status()
                data = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return self._done("error", "Could not reach GitHub.")
        status, ahead = data.get("status"), int(data.get("ahead_by") or 0)
        if status == "identical":
            return self._done("current", "You are up to date.")
        if ahead:  # "ahead" and "diverged" both mean main has commits this build lacks
            last = (data.get("commits") or [{}])[-1]
            title = (last.get("commit", {}).get("message") or "").splitlines()[:1]
            latest = {"sha": (last.get("sha") or "")[:7], "date": (last.get("commit", {}).get("committer", {}).get("date") or "")[:10],
                      "title": title[0] if title else "", "url": last.get("html_url") or data.get("html_url")}
            return self._done("available", f"{ahead} new {'commit' if ahead == 1 else 'commits'} on GitHub.", latest=latest, behind=ahead)
        return self._done("newer", "This build is newer than GitHub's (not pushed yet).")

    async def _run(self, *cmd: str) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(*cmd, cwd=self.root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, creationflags=NO_WINDOW)
            out, _ = await asyncio.wait_for(proc.communicate(), 300)
        except (OSError, asyncio.TimeoutError) as exc:
            raise UpdateError(f"could not run {cmd[0]}: {exc}") from exc
        if proc.returncode:
            raise UpdateError(f"{' '.join(cmd[:2])} failed: {out.decode(errors='replace').strip()[-300:]}")

    async def apply(self) -> None:
        """Pull the newest commits and reinstall. The caller restarts the service afterwards."""
        if self.root is None:
            raise UpdateError("This copy was not installed from a git checkout, so it cannot update itself. "
                              "Download the newest version from GitHub and run the installer again.")
        await self._run("git", "pull", "--ff-only")  # a local change makes this fail instead of being overwritten
        await self._run(*self._reinstall)

    async def loop(self, first_delay: float = 60) -> None:
        await asyncio.sleep(first_delay)
        while True:
            if self.settings.update_check:
                try:
                    await self.check()
                except Exception:  # ponytail: a failed check is retried tomorrow; the Check now button shows errors
                    pass
            await asyncio.sleep(DAY_SECONDS)
