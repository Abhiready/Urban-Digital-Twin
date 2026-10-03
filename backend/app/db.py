"""SQLite persistence for saved scenarios (lightweight; swap the URL for PostgreSQL later)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from ml import config as C

DB_PATH = C.DATA_ROOT / "backend" / "scenarios.db"


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS scenarios (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        params TEXT NOT NULL,
        summary TEXT NOT NULL)""")
    return con


def save(name: str, params: dict, summary: dict) -> int:
    with _conn() as con:
        cur = con.execute("INSERT INTO scenarios (name, created_at, params, summary) VALUES (?,?,?,?)",
                          (name, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           json.dumps(params), json.dumps(summary)))
        return int(cur.lastrowid)


def list_all() -> list[dict]:
    with _conn() as con:
        rows = con.execute("SELECT * FROM scenarios ORDER BY id DESC").fetchall()
    return [{"id": r["id"], "name": r["name"], "created_at": r["created_at"],
             "params": json.loads(r["params"]), "summary": json.loads(r["summary"])} for r in rows]


def get(sid: int) -> dict | None:
    with _conn() as con:
        r = con.execute("SELECT * FROM scenarios WHERE id = ?", (sid,)).fetchone()
    if not r:
        return None
    return {"id": r["id"], "name": r["name"], "created_at": r["created_at"],
            "params": json.loads(r["params"]), "summary": json.loads(r["summary"])}


def delete(sid: int) -> bool:
    with _conn() as con:
        return con.execute("DELETE FROM scenarios WHERE id = ?", (sid,)).rowcount > 0
