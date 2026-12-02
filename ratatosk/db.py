import json
import sqlite3
from pathlib import Path

# Columns added after the first version; an older database gets them with ALTER TABLE.
_EXTRA = {"client": "TEXT", "user_agent": "TEXT", "path": "TEXT", "stream": "INTEGER", "max_tokens_asked": "INTEGER",
          "max_tokens": "INTEGER", "queue_seconds": "REAL", "tokens_per_second": "REAL", "error": "TEXT",
          "prompt_text": "TEXT", "reply_text": "TEXT", "skills": "TEXT", "skills_tokens": "INTEGER"}
_TEXT = ("prompt_text", "reply_text")  # kept only for the newest requests
_SCHEMA = """CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    route TEXT, profile TEXT, model TEXT, ctx INTEGER,
    prompt_tokens INTEGER, gen_tokens INTEGER, seconds REAL, status TEXT)"""


class Db:
    def __init__(self, path: Path, keep_content: int = 50):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._keep = keep_content
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.execute(_SCHEMA)
        self._con.execute("CREATE TABLE IF NOT EXISTS tunes (model TEXT, bucket INTEGER, data TEXT NOT NULL, PRIMARY KEY (model, bucket))")
        have = {row["name"] for row in self._con.execute("PRAGMA table_info(requests)")}
        for name, kind in _EXTRA.items():
            if name not in have:
                self._con.execute(f"ALTER TABLE requests ADD COLUMN {name} {kind}")
        self._con.commit()
        self._light = "id, ts, route, profile, model, ctx, prompt_tokens, gen_tokens, seconds, status, " + ", ".join(
            n for n in _EXTRA if n not in _TEXT) + ", (prompt_text IS NOT NULL OR reply_text IS NOT NULL) AS has_content"

    def log_request(self, route: str, profile: str, model: str, ctx: int, prompt_tokens: int,
                    gen_tokens: int, seconds: float, status: str, **extra) -> int:
        unknown = set(extra) - set(_EXTRA)
        if unknown:
            raise TypeError(f"unknown request fields: {sorted(unknown)}")
        columns = ["route", "profile", "model", "ctx", "prompt_tokens", "gen_tokens", "seconds", "status", *extra]
        values = [route, profile, model, ctx, prompt_tokens, gen_tokens, seconds, status, *extra.values()]
        cur = self._con.execute(f"INSERT INTO requests ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", values)
        # count only rows that have text, so a client probing every 30 s does not push real chats out
        self._con.execute("UPDATE requests SET prompt_text = NULL, reply_text = NULL WHERE id < (SELECT id FROM requests "
                          "WHERE prompt_text IS NOT NULL OR reply_text IS NOT NULL ORDER BY id DESC LIMIT 1 OFFSET ?)", (self._keep - 1,))
        self._con.commit()
        return cur.lastrowid

    def recent(self, limit: int = 20) -> list[dict]:
        """Newest first, without the (large) prompt and reply text; `has_content` says whether they are still kept."""
        return [dict(r) for r in self._con.execute(f"SELECT {self._light} FROM requests ORDER BY id DESC LIMIT ?", (limit,))]

    def recent_clients(self, limit: int = 30) -> list[dict]:
        """Who has been calling, newest first: one entry per address and program, for the priority list's suggestions."""
        rows = self._con.execute(
            "SELECT client, COALESCE(user_agent, '') AS agent, COUNT(*) AS count, MAX(ts) AS last_seen FROM requests "
            "WHERE client IS NOT NULL GROUP BY client, COALESCE(user_agent, '') ORDER BY MAX(id) DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def door_activity(self) -> dict[str, dict]:
        """Per door (as the port text it was logged under): requests today and the time of the last one (UTC)."""
        rows = self._con.execute("SELECT route, SUM(date(ts) = date('now')) AS today, MAX(ts) AS last_seen FROM requests GROUP BY route")
        return {r["route"]: {"today": r["today"], "last_seen": r["last_seen"]} for r in rows}

    def tune_put(self, doc: dict) -> None:
        """A benchmark's progress and result for one (model, context size); `doc` carries both."""
        self._con.execute("INSERT OR REPLACE INTO tunes (model, bucket, data) VALUES (?, ?, ?)", (doc["model"], doc["bucket"], json.dumps(doc)))
        self._con.commit()

    def tune_get(self, model: str, bucket: int) -> dict | None:
        row = self._con.execute("SELECT data FROM tunes WHERE model = ? AND bucket = ?", (model, bucket)).fetchone()
        return json.loads(row["data"]) if row else None

    def tunes(self, model: str) -> list[dict]:
        return [json.loads(r["data"]) for r in self._con.execute("SELECT data FROM tunes WHERE model = ? ORDER BY bucket", (model,))]

    def tune_delete(self, model: str) -> None:
        self._con.execute("DELETE FROM tunes WHERE model = ?", (model,))
        self._con.commit()

    def delete_requests(self, statuses: tuple | None = None) -> int:
        """Delete logged requests, all or those with one of these statuses; returns how many went."""
        where = f" WHERE status IN ({', '.join('?' * len(statuses))})" if statuses else ""
        n = self._con.execute("DELETE FROM requests" + where, statuses or ()).rowcount
        self._con.commit()
        return n

    def clear_text(self) -> None:
        self._con.execute("UPDATE requests SET prompt_text = NULL, reply_text = NULL")
        self._con.commit()

    def get(self, request_id: int) -> dict | None:
        row = self._con.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        return dict(row) if row else None
