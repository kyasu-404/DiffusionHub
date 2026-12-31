import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .engine import snapshot
from .lease import ExecutionLease


class Store:
    def __init__(self, path: Path):
        self.path = path
        self.lease = ExecutionLease(path.with_suffix(".gpu.lock"))
        self._live_lock = Lock()
        self._live: dict[str, dict] = {}
        if path.name == "database.sqlite3":
            self.images = path.parent / "outputs"
            self.thumbs = path.parent / "thumbnails"
            self.trash = path.parent / "trash"
            self.benchmarks = path.parent / "benchmarks"
        else:
            self.images = path.parent / (path.stem + "-images")
            self.thumbs = path.parent / (path.stem + "-thumbs")
            self.trash = path.parent / (path.stem + "-trash")
            self.benchmarks = path.parent / (path.stem + "-benchmarks")

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys=ON")
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    def migrate(self):
        for folder in (self.images, self.thumbs, self.trash, self.benchmarks):
            if folder.is_symlink():
                raise ValueError("Invalid media directory")
            folder.mkdir(exist_ok=True, parents=True)
        with self.connect() as db:
            db.create_function("legacy_snapshot", 3, snapshot)
            version = db.execute("PRAGMA user_version").fetchone()[0]
            for file in sorted(Path(__file__).with_name("migrations").glob("*.sql")):
                number = int(file.stem)
                if number > version:
                    db.executescript(
                        f"BEGIN;\n{file.read_text()}\nPRAGMA user_version={number}; COMMIT;"
                    )

    def set_live(self, job: str, **fields) -> None:
        with self._live_lock:
            cur = dict(self._live.get(job, {}))
            for k, v in fields.items():
                if v is not None or k not in cur:
                    cur[k] = v
            self._live[job] = cur

    def get_live(self, job: str) -> dict | None:
        with self._live_lock:
            item = self._live.get(job)
            return dict(item) if item else None

    def clear_live(self, job: str) -> None:
        with self._live_lock:
            self._live.pop(job, None)

    def state(self, last=None, *, compact=False):
        with self.connect() as db:
            paused, revision = db.execute(
                "SELECT paused,revision FROM queue"
            ).fetchone()
            if revision == last:
                return None
            scope = (
                """WHERE status IN ('queued','running','cancelling') OR id IN (
              SELECT id FROM jobs WHERE finished_at IS NOT NULL ORDER BY finished_at DESC LIMIT 50)"""
                if compact
                else ""
            )
            rows = db.execute(
                "SELECT * FROM jobs "
                + scope
                + """ ORDER BY
                CASE WHEN status IN ('running','cancelling') THEN 0
                     WHEN status='queued' THEN 1 ELSE 2 END,
                CASE WHEN status='queued' THEN position END,finished_at DESC"""
            )
            return {
                "paused": bool(paused),
                "revision": revision,
                "jobs": [
                    public(row, compact, self.get_live(row["id"])) for row in rows
                ],
            }

    def image(self, job):
        return self.images / (job + ".png")


def public(row, compact=False, live=None):
    data = dict(row)
    params = json.loads(data.pop("snapshot"))
    params.pop("target", None)
    extra = (
        {
            k: live[k]
            for k in ("step", "totalSteps", "startedAt", "etaSec")
            if live and live.get(k) is not None
        }
        if data["status"] in ("running", "cancelling")
        else {}
    )
    if compact:
        return {
            **{
                k: data[k]
                for k in ("id", "status", "progress", "error", "stage", "can_cancel")
            },
            **{k: params[k] for k in ("model", "prompt", "seed", "mode", "size")},
            **extra,
        }
    return {
        **data,
        "snapshot": params,
        **{k: params[k] for k in ("profile", "prompt", "seed")},
        **extra,
    }


def enqueue(db, snapshots):
    position = db.execute("SELECT coalesce(max(position),0) FROM jobs").fetchone()[0]
    ids = []
    for item in snapshots:
        position += 1
        job = uuid4().hex
        db.execute(
            "INSERT INTO jobs(id,snapshot,status,position) VALUES(?,?,'queued',?)",
            (job, item, position),
        )
        ids.append(job)
    return {"id": ids[0], "ids": ids}


def finish(db, job, status, error=None):
    db.execute(
        """UPDATE jobs SET status=?,error=?,
        progress=CASE WHEN ?='done' THEN 100 ELSE progress END,
        finished_at=(SELECT revision+1 FROM queue) WHERE id=?""",
        (status, error, status, job),
    )
