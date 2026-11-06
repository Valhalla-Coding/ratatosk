import subprocess
from functools import lru_cache
from pathlib import Path

# `git archive` fills this in with "<short commit> <commit date>" (see .gitattributes), so a copy installed
# from an archive knows which commit it is without carrying the .git folder.
_ARCHIVED = "$Format:%h %cs$"


@lru_cache(maxsize=1)
def build_id() -> str:
    """Which commit this is running, e.g. "7586cbc 2026-11-06"; "dev" when it cannot tell."""
    if not _ARCHIVED.startswith("$"):
        return _ARCHIVED
    try:  # a checkout: ask git
        out = subprocess.run(["git", "log", "-1", "--format=%h %cs"], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "dev"
    except (OSError, subprocess.SubprocessError):
        return "dev"
