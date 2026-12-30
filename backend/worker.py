import errno
import logging
import os
import sqlite3
from threading import Event, Thread
from uuid import uuid4

from PIL import Image

from .engine import Cancelled, Engine, Snapshot
from .store import Store, finish

log = logging.getLogger(__name__)


def verify(path):
    with path.open("rb") as file:
        file.seek(-12, os.SEEK_END)
        if file.read() != b"\x00\x00\x00\x00IEND\xaeB\x60\x82":
            raise ValueError("Incomplete PNG")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("Expected PNG")
        image.verify()


def publish(path):
    temp = path.with_suffix(".tmp")
    verify(temp)
    os.replace(temp, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save(path, png):
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("xb") as file:
            file.write(png)
            file.flush()
            os.fsync(file.fileno())
        publish(path)
    finally:
        temp.unlink(missing_ok=True)


class Worker:
    def __init__(self, store: Store, engine: Engine):
        self.store = store
        self.engine = engine
        self.stop = Event()
        self.thread = Thread(target=self.loop, name="diffusion-worker")

    def loop(self):
        while not self.stop.is_set():
            try:
                if not self.step():
                    self.stop.wait(0.15)
            except Exception:
                # A DB failure must never resubmit a job to the engine.
                log.exception("Queue unavailable, rechecking active job")
                self.stop.wait(1)

    def step(self):
        with self.store.connect(write=True) as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE status IN ('running','cancelling')"
            ).fetchone()
            recovering = row is not None
            if not recovering:
                if db.execute("SELECT paused FROM queue").fetchone()[0]:
                    return False
                row = db.execute(
                    """UPDATE jobs SET status='running',engine_id=?
                    WHERE id=(SELECT id FROM jobs WHERE status='queued' ORDER BY position LIMIT 1)
                    RETURNING *""",
                    (uuid4().hex,),
                ).fetchone()
                if not row:
                    return False
        job = row["id"]
        path = self.store.image(job)
        error = None
        try:
            if recovering:
                status = self.recover(row, path)
            else:
                png = self.engine.generate(
                    row["engine_id"],
                    Snapshot.model_validate_json(row["snapshot"]),
                    lambda value: self.progress(job, value),
                    lambda: self.cancelled(job),
                )
                save(path, png)
                status = "done"
        except Cancelled:
            status = "cancelled"
        except sqlite3.Error:
            raise
        except Exception as exc:
            log.exception("Job %s failed", job)
            if path.exists() or recovering:
                status = "review"
            else:
                status = "failed"
            error = (
                "space"
                if isinstance(exc, OSError) and exc.errno == errno.ENOSPC
                else "engine"
            )
        # This transaction may fail after rename. The next step checks disk first.
        with self.store.connect(write=True) as db:
            finish(db, job, status, error)
        return True

    def recover(self, row, path):
        if path.exists():
            verify(path)
            return "done"
        temp = path.with_suffix(".tmp")
        if temp.exists():
            try:
                publish(path)
                return "done"
            except (OSError, ValueError, SyntaxError):
                if path.exists():
                    raise
                temp.unlink(missing_ok=True)
        if row["engine_id"]:
            png = self.engine.recover(row["engine_id"])
            if png is not None:
                save(path, png)
                return "done"
        return "review"

    def cancelled(self, job):
        with self.store.connect() as db:
            return (
                db.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0]
                == "cancelling"
            )

    def progress(self, job, value):
        with self.store.connect(write=True) as db:
            db.execute("UPDATE jobs SET progress=? WHERE id=?", (value, job))
