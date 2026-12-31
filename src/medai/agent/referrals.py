"""Where approved referrals go. SQLite stands in for a clinic's booking system."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from threading import Lock


class ReferralStore:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = Lock()
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS referrals ("
                "number INTEGER PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, "
                "created_at TEXT NOT NULL, content TEXT NOT NULL)"
            )

    def add(self, request_key: str, content: dict) -> int:
        """Store a referral once. A retry with the same key returns the same number."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO referrals (request_key, created_at, content) VALUES (?,?,?)",
                (request_key, datetime.now(UTC).isoformat(timespec="seconds"), json.dumps(content)),
            )
            row = self._db.execute(
                "SELECT number FROM referrals WHERE request_key = ?", (request_key,)
            ).fetchone()
        return int(row[0])

    def all(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT number, created_at, content FROM referrals").fetchall()
        return [{"number": n, "created_at": t, **json.loads(c)} for n, t, c in rows]
