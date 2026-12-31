import errno
import logging
import os
import sqlite3
import time
from threading import Event, Thread
from uuid import uuid4

from PIL import Image

from . import history
from .engine import Cancelled, Engine, Execution, Snapshot, Suspended
from .sdcpp import EngineError
from .store import Store, finish

log = logging.getLogger(__name__)


def verify(path):
    if path.is_symlink():
        raise ValueError("Invalid PNG path")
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
    def __init__(self, store: Store, engine: Engine, monitor_wake=None):
        self.monitor_wake = monitor_wake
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

    def _engine_ready(self):
        healthy = getattr(self.engine, "healthy", None)
        return bool(healthy()) if callable(healthy) else True

    def step(self):
        # Peek read-only before acquiring the GPU lease so an idle worker never contends with benchmarks.
        with self.store.connect() as db:
            has_work = (
                db.execute(
                    """SELECT 1 FROM jobs WHERE status IN ('running','cancelling')
                    OR (status='queued' AND NOT (SELECT paused FROM queue)) LIMIT 1"""
                ).fetchone()
                is not None
            )
        if not has_work:
            return False
        if not self.store.lease.try_acquire("worker"):
            return False
        try:
            return self._step_locked()
        finally:
            self.store.lease.release("worker")

    def _step_locked(self):
        is_http = self.engine.mode in ("external", "managed")
        with self.store.connect(write=True) as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE status IN ('running','cancelling')"
            ).fetchone()
            recovering = row is not None
            if not recovering:
                if db.execute("SELECT paused FROM queue").fetchone()[0]:
                    return False
                if not self._engine_ready():
                    # Keep queued jobs waiting until managed sd-server is ready again.
                    return False
                row = db.execute(
                    """UPDATE jobs SET status='running',engine_id=?
                    WHERE id=(SELECT id FROM jobs WHERE status='queued' ORDER BY position LIMIT 1)
                    RETURNING *""",
                    (uuid4().hex if self.engine.mode == "mock" else None,),
                ).fetchone()
                if not row:
                    return False
        if self.monitor_wake:
            self.monitor_wake.set()
        job = row["id"]
        path = self.store.image(job)
        started = time.monotonic()
        started_wall = time.time()
        run = None
        error = None
        try:
            request = Snapshot.model_validate_json(row["snapshot"])
            if request.mode != self.engine.mode:
                raise EngineError("wrongMode", uncertain=True)
            total_steps = (
                request.settings.steps if request.settings else request.steps
            ) or None
            self.store.set_live(
                job,
                startedAt=started_wall,
                step=None,
                totalSteps=total_steps,
                etaSec=None,
            )
            if recovering and self.recover_file(path):
                status = "done"
            else:
                if (
                    recovering
                    and not self._engine_ready()
                    and not getattr(self.engine, "failed_reason", None)
                ):
                    # Managed server is mid-restart; wait for readiness before resolving.
                    return False
                run = Execution(
                    request,
                    recovering,
                    row["engine_id"],
                    row["remote_created"],
                    row["deadline"],
                    self.stop,
                    lambda: self.cancelled(job),
                    lambda *args, **kwargs: self.progress(job, *args, **kwargs),
                    lambda *args: self.accepted(job, *args),
                )
                png = self.engine.execute(run)
                if png is None:
                    status = "review"
                else:
                    save(path, png)
                    status = "done"
        except Suspended:
            return False
        except EngineError as exc:
            status = "review" if exc.uncertain else "failed"
            error = exc.code
        except Cancelled:
            status = "cancelled"
        except sqlite3.Error:
            raise
        except Exception as exc:
            log.exception("Job %s failed", job)
            if path.exists() or recovering or is_http:
                status = "review"
            else:
                status = "failed"
            error = (
                "space"
                if isinstance(exc, OSError) and exc.errno == errno.ENOSPC
                else "engine"
            )
        record = None
        duration = None
        if status == "done":
            duration = (
                None if recovering else round(1000 * (time.monotonic() - started))
            )
            try:
                record = history.prepare(
                    self.store, job, request, duration, run.observed if run else {}
                )
            except (OSError, ValueError, SyntaxError):
                log.warning("Gallery indexing deferred for %s", job)
        # This transaction may fail after rename. The next step checks disk first.
        self.store.clear_live(job)
        with self.store.connect(write=True) as db:
            if status == "review" and is_http:
                db.execute("UPDATE queue SET paused=1")
            finish(db, job, status, error)
            if duration is not None:
                db.execute("UPDATE jobs SET duration_ms=? WHERE id=?", (duration, job))
            if record:
                history.index(db, record, local_snap=request)
        return True

    def recover_file(self, path):
        if path.exists():
            verify(path)
            return True
        temp = path.with_suffix(".tmp")
        if temp.exists():
            try:
                publish(path)
                return True
            except (OSError, ValueError, SyntaxError):
                if path.exists():
                    raise
                temp.unlink(missing_ok=True)
        return False

    def accepted(self, job, remote, created, deadline):
        with self.store.connect(write=True) as db:
            db.execute(
                "UPDATE jobs SET engine_id=?,remote_created=?,deadline=? WHERE id=?",
                (remote, created, deadline, job),
            )

    def cancelled(self, job):
        with self.store.connect() as db:
            return (
                db.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0]
                == "cancelling"
            )

    def progress(
        self,
        job,
        value,
        stage=None,
        can_cancel=None,
        *,
        step=None,
        total_steps=None,
        eta_s=None,
    ):
        live = self.store.get_live(job) or {}
        started_at = live.get("startedAt")
        resolved_total = (
            total_steps if total_steps is not None else live.get("totalSteps")
        )
        resolved_step = step
        if (
            resolved_step is None
            and self.engine.mode == "mock"
            and resolved_total
            and isinstance(value, int)
            and value > 0
        ):
            resolved_step = min(
                resolved_total, max(1, round((value / 100.0) * resolved_total))
            )
        resolved_eta = eta_s
        if (
            resolved_eta is None
            and started_at is not None
            and isinstance(value, int)
            and 0 < value < 100
        ):
            elapsed = max(0.0, time.time() - started_at)
            if elapsed >= 0.5:
                resolved_eta = round(elapsed * (100 - value) / value, 1)
        prev_step = live.get("step")
        self.store.set_live(
            job,
            step=resolved_step,
            totalSteps=resolved_total,
            etaSec=round(resolved_eta, 1)
            if isinstance(resolved_eta, (int, float))
            else None,
        )
        with self.store.connect(write=True) as db:
            cur = db.execute(
                """UPDATE jobs SET progress=?,stage=?,can_cancel=coalesce(?,can_cancel)
                WHERE id=? AND (progress!=? OR stage IS NOT ? OR can_cancel!=coalesce(?,can_cancel))""",
                (value, stage, can_cancel, job, value, stage, can_cancel),
            )
            if cur.rowcount == 0 and resolved_step != prev_step:
                db.execute("UPDATE queue SET revision=revision+1")
