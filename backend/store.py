"""SQLite alert store: one row per alert, with the staff review label."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,           -- wall-clock unix time
    source TEXT NOT NULL,            -- file name or "webcam:0"
    video_time REAL NOT NULL,        -- seconds into the source when the window ended
    score REAL NOT NULL,             -- P(theft) from the main verifier
    veto_score REAL,                 -- second-opinion P(theft), NULL if no veto model
    reason TEXT,                     -- one-line VLM description (filled in asynchronously)
    clip TEXT NOT NULL,              -- path relative to alerts_dir
    thumb TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',   -- pending | theft | false_alarm
    reviewed REAL,
    note TEXT                        -- free-text staff note
);
"""


class AlertStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)
            cols = {r[1] for r in self._db.execute("PRAGMA table_info(alerts)")}
            if "note" not in cols:  # databases created before staff notes existed
                self._db.execute("ALTER TABLE alerts ADD COLUMN note TEXT")
                self._db.commit()

    def add(self, **row) -> dict:
        row.setdefault("created", time.time())
        cols = ",".join(row)
        with self._lock:
            cur = self._db.execute(f"INSERT INTO alerts ({cols}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
            self._db.commit()
            return self.get(cur.lastrowid)

    def get(self, alert_id: int) -> dict | None:
        r = self._db.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return dict(r) if r else None

    def list(self, limit: int = 200) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,))]

    def update(self, alert_id: int, **fields) -> dict | None:
        sets = ",".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE alerts SET {sets} WHERE id = ?", (*fields.values(), alert_id))
            self._db.commit()
            return self.get(alert_id)

    def stats(self) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) FROM alerts GROUP BY status").fetchall()
        s = {"pending": 0, "theft": 0, "false_alarm": 0}
        s.update({k: v for k, v in rows})
        s["total"] = sum(s.values())
        return s

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM alerts")
            self._db.commit()
