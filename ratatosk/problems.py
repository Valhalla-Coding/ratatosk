"""What went wrong in the background, where no request or button would show it: kept for the Settings page and
written to stderr (the service journal on Linux). Kept in memory only; a restart starts a fresh list."""
import collections
import sys
from datetime import datetime, timezone

_recent: collections.deque = collections.deque(maxlen=50)


def note(where: str, what) -> None:
    text = str(what).strip() or type(what).__name__
    _recent.appendleft({"ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "where": where, "message": text[:500]})
    print(f"ratatosk: {where}: {text}", file=sys.stderr, flush=True)


def recent() -> list[dict]:
    return list(_recent)


def clear() -> None:
    _recent.clear()
