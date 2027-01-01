import json
import sqlite3
import time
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
            row_q = db.execute(
                "SELECT paused,revision,gallery_revision FROM queue"
            ).fetchone()
            paused, revision, gallery_revision = row_q[0], row_q[1], row_q[2]
            if isinstance(last, tuple):
                if (revision, gallery_revision) == last:
                    return None
            elif revision == last:
                return None
            scope = (
                """WHERE j.status IN ('queued','running','cancelling') OR j.id IN (
              SELECT id FROM jobs WHERE finished_at IS NOT NULL AND archived=0
              ORDER BY finished_at DESC LIMIT 50)"""
                if compact
                else "WHERE j.status IN ('queued','running','cancelling') OR j.archived=0"
            )
            rows = db.execute(
                """SELECT j.*,
                g.id AS gallery_id,
                g.trash AS gallery_trash,
                json_extract(g.metadata, '$.duration_ms') AS gallery_duration_ms,
                json_extract(g.metadata, '$.timings') AS gallery_timings,
                json_extract(g.metadata, '$.confirmed.steps') AS confirmed_steps
                FROM jobs j LEFT JOIN gallery g ON g.job_id=j.id """
                + scope
                + """ ORDER BY
                CASE WHEN j.status IN ('running','cancelling') THEN 0
                     WHEN j.status='queued' THEN 1 ELSE 2 END,
                CASE WHEN j.status='queued' THEN j.position END,j.finished_at DESC"""
            )
            return {
                "paused": bool(paused),
                "revision": revision,
                "galleryRevision": gallery_revision,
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
    gallery_id = data.pop("gallery_id", None)
    gallery_trash = data.pop("gallery_trash", None)
    gallery_duration = data.pop("gallery_duration_ms", None)
    gallery_timings = data.pop("gallery_timings", None)
    confirmed_steps = data.pop("confirmed_steps", None)
    data.pop("archived", None)
    data.pop("enqueued_at", None)
    raw_timings = data.pop("timings", None) or gallery_timings
    parsed_timings = None
    if isinstance(raw_timings, str) and raw_timings:
        try:
            obj = json.loads(raw_timings)
            if isinstance(obj, dict):
                parsed_timings = obj
        except ValueError:
            parsed_timings = None
    elif isinstance(raw_timings, dict):
        parsed_timings = raw_timings
    if parsed_timings:
        parsed_timings.pop("cost_key", None)
    raw_dur = data.get("duration_ms")
    if raw_dur is None and isinstance(gallery_duration, (int, float)):
        raw_dur = round(gallery_duration)
    settings_obj = params.get("settings") or {}
    steps = (
        int(confirmed_steps)
        if isinstance(confirmed_steps, (int, float))
        else settings_obj.get("steps") or params.get("steps")
    )
    trashed = bool(gallery_trash) if gallery_id else False
    has_image = data["status"] == "done" and not trashed
    live_keys = (
        "step",
        "totalSteps",
        "startedAt",
        "stageStartedAt",
        "etaSec",
        "stageEndsAt",
        "readyAt",
        "queueWaitSec",
        "substage",
        "pass",
        "detailCompleted",
        "detailTotal",
        "detailUnit",
    )
    extra = (
        {k: live[k] for k in live_keys if live and live.get(k) is not None}
        if data["status"] in ("running", "cancelling")
        else {}
    )
    if live and extra:
        extra["serverTime"] = time.time()
    if compact:
        return {
            **{
                k: data[k]
                for k in ("id", "status", "progress", "error", "stage", "can_cancel")
            },
            **{k: params[k] for k in ("model", "prompt", "seed", "mode", "size")},
            "steps": None if params.get("decode_from") else steps,
            "keep_latent": params.get("keep_latent", False),
            "decode_from": params.get("decode_from"),
            "durationMs": raw_dur,
            "timings": parsed_timings,
            "trashed": trashed,
            "hasImage": has_image,
            **extra,
        }
    return {
        **data,
        "durationMs": raw_dur,
        "timings": parsed_timings,
        "steps": steps,
        "trashed": trashed,
        "hasImage": has_image,
        "snapshot": params,
        **{k: params[k] for k in ("profile", "prompt", "seed")},
        **extra,
    }


def enqueue(db, snapshots):
    position = db.execute("SELECT coalesce(max(position),0) FROM jobs").fetchone()[0]
    now = time.time()
    ids = []
    for item in snapshots:
        position += 1
        job = uuid4().hex
        db.execute(
            "INSERT INTO jobs(id,snapshot,status,position,enqueued_at) VALUES(?,?,'queued',?,?)",
            (job, item, position, now),
        )
        ids.append(job)
    return {"id": ids[0], "ids": ids}


def finish(db, job, status, error=None, duration_ms=None):
    db.execute(
        """UPDATE jobs SET status=?,error=?,
        duration_ms=coalesce(?,duration_ms),
        progress=CASE WHEN ?='done' THEN 100 ELSE progress END,
        finished_at=(SELECT revision+1 FROM queue) WHERE id=?""",
        (status, error, duration_ms, status, job),
    )
