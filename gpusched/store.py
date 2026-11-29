"""Where the planning service keeps plans.

    memory           the last N plans in this process (the default; lost on restart)
    dir:PATH         one JSON file per plan under PATH, written atomically (temp file + rename). Several
                     service replicas can share PATH on a ReadWriteMany volume: plans are immutable and
                     have unique ids, so no locking is needed. Use this for high availability.
    sqlite:PATH      one SQLite database file, for a single replica with a persistent volume.

Every store keeps each plan with a small summary (time, who made it, size, outcome) for listing.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Optional

_ID_CHARS = set("0123456789abcdef")


def _valid(plan_id: str) -> bool:
    return 8 <= len(plan_id) <= 64 and set(plan_id) <= _ID_CHARS


def summary_of(plan_id: str, result: dict, subject: str) -> dict:
    s = result.get("optimised", {})
    return {"plan_id": plan_id, "created": time.time(), "subject": subject,
            "workloads": len(result.get("workloads", [])), "objective": result.get("objective"),
            "deadline_misses": s.get("deadline_misses"), "makespan_h": s.get("makespan_h"),
            "verified": result.get("verified")}


class MemoryStore:
    kind = "memory"

    def __init__(self, keep: int = 256):
        self.keep, self.plans, self.lock = keep, OrderedDict(), threading.Lock()

    def put(self, plan_id: str, result: dict, subject: str = "") -> None:
        with self.lock:
            self.plans[plan_id] = (summary_of(plan_id, result, subject), result)
            while len(self.plans) > self.keep:
                self.plans.popitem(last=False)

    def get(self, plan_id: str) -> Optional[dict]:
        v = self.plans.get(plan_id)
        return None if v is None else v[1]

    def list(self, limit: int = 50) -> list:
        with self.lock:
            return [s for s, _ in reversed(list(self.plans.values()))][:limit]


class DirStore:
    kind = "dir"

    def __init__(self, path: str):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def _file(self, plan_id: str) -> str:
        return os.path.join(self.path, f"{plan_id}.json")

    def put(self, plan_id: str, result: dict, subject: str = "") -> None:
        if not _valid(plan_id):
            raise ValueError("bad plan id")
        data = json.dumps({"summary": summary_of(plan_id, result, subject), "plan": result})
        fd, tmp = tempfile.mkstemp(dir=self.path, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp, self._file(plan_id))
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _read(self, plan_id: str) -> Optional[dict]:
        if not _valid(plan_id):
            return None
        try:
            with open(self._file(plan_id), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def get(self, plan_id: str) -> Optional[dict]:
        d = self._read(plan_id)
        return None if d is None else d["plan"]

    def list(self, limit: int = 50) -> list:
        files = [e for e in os.scandir(self.path) if e.name.endswith(".json") and not e.name.startswith(".")]
        files.sort(key=lambda e: e.stat().st_mtime, reverse=True)
        out = []
        for e in files[:limit]:
            d = self._read(e.name[:-5])
            if d is not None:
                out.append(d["summary"])
        return out


class SqliteStore:
    kind = "sqlite"

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS plans (id TEXT PRIMARY KEY, created REAL, summary TEXT, plan TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS plans_created ON plans (created)")

    @contextlib.contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:  # commits, or rolls back on error
                yield db
        finally:
            db.close()

    def put(self, plan_id: str, result: dict, subject: str = "") -> None:
        s = summary_of(plan_id, result, subject)
        with self.lock, self._db() as db:
            db.execute("INSERT OR REPLACE INTO plans VALUES (?, ?, ?, ?)",
                       (plan_id, s["created"], json.dumps(s), json.dumps(result)))

    def get(self, plan_id: str) -> Optional[dict]:
        with self._db() as db:
            row = db.execute("SELECT plan FROM plans WHERE id = ?", (plan_id,)).fetchone()
        return None if row is None else json.loads(row[0])

    def list(self, limit: int = 50) -> list:
        with self._db() as db:
            rows = db.execute("SELECT summary FROM plans ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]


def open_store(spec: Optional[str], keep: int = 256):
    if not spec or spec == "memory":
        return MemoryStore(keep)
    kind, _, path = spec.partition(":")
    if kind == "dir" and path:
        return DirStore(path)
    if kind == "sqlite" and path:
        return SqliteStore(path)
    raise ValueError("store must be memory, dir:PATH or sqlite:PATH")
