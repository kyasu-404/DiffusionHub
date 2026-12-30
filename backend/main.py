import asyncio
import fcntl
import json
import os
import random
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .engine import PROFILES, Engine, Mock, Request, snapshot
from .store import Store, enqueue, finish, public
from .worker import Worker

ROOT = Path(__file__).resolve().parent
DATABASE = Path(os.getenv("DIFFUSIONHUB_DATA", ROOT.parent / "data")) / "hub.sqlite3"
MODE = os.getenv("DIFFUSIONHUB_MODE", "mock")
ENGINES: dict[str, Engine] = {"mock": Mock()}


@asynccontextmanager
async def startup(app: FastAPI):
    DATABASE.parent.mkdir(exist_ok=True, parents=True)
    with DATABASE.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "DiffusionHub already running for this database"
            ) from exc
        store = Store(DATABASE)
        store.migrate()
        app.state.store = store
        worker = None
        if MODE in ENGINES:
            worker = Worker(store, ENGINES[MODE])
            worker.thread.start()
        try:
            yield
        finally:
            if worker:
                worker.stop.set()
                await asyncio.to_thread(worker.thread.join)


app = FastAPI(lifespan=startup, docs_url=None, redoc_url=None)


@app.get("/api/config")
def config():
    return {
        "mode": MODE,
        "available": MODE in ENGINES,
        "profiles": [
            {"id": key, "name": value[0], "format": value[1]}
            for key, value in PROFILES.items()
        ],
    }


Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


def command(key, payload, apply):
    if MODE not in ENGINES:
        raise HTTPException(503, f"Engine unavailable: {MODE}")
    with app.state.store.connect(write=True) as db:
        previous = db.execute(
            "SELECT payload,response FROM commands WHERE key=?", (key,)
        ).fetchone()
        if previous:
            if previous["payload"] != payload:
                raise HTTPException(409, "Key already used")
            return json.loads(previous["response"])
        result = apply(db)
        db.execute(
            "INSERT INTO commands VALUES(?,?,?)", (key, payload, json.dumps(result))
        )
        return result


@app.exception_handler(sqlite3.OperationalError)
async def unavailable(request, exc):
    return Response(
        status_code=507 if exc.sqlite_errorcode == sqlite3.SQLITE_FULL else 503
    )


@app.post("/api/jobs", status_code=202)
def create(request: Request, key: Key):
    if request.profile not in PROFILES:
        raise HTTPException(422, "Unknown profile")

    def submit(db):
        seeds = random.SystemRandom().sample(range(2**32), request.count)
        return enqueue(
            db, [snapshot(request.prompt, request.profile, seed) for seed in seeds]
        )

    return command(key, request.model_dump_json(), submit)


class Action(BaseModel):
    action: Literal["pause", "resume", "cancel", "retry", "up", "down"]
    id: str = ""


def lookup(db, job):
    row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
    if not row:
        raise HTTPException(404)
    return row


@app.post("/api/queue")
def change(request: Action, key: Key):
    job, action = request.id, request.action

    def apply(db):
        if action in ("pause", "resume"):
            db.execute(
                "UPDATE queue SET paused=?,revision=revision+1", (action == "pause",)
            )
            return {}
        row = lookup(db, job)
        state = row["status"]
        if action == "retry" and state in ("done", "failed", "cancelled", "review"):
            return enqueue(db, [row["snapshot"]])
        if action == "cancel" and state in ("queued", "running", "cancelling"):
            if state == "queued":
                finish(db, job, "cancelled")
            else:
                db.execute("UPDATE jobs SET status='cancelling' WHERE id=?", (job,))
            return {}
        if action in ("up", "down") and state == "queued":
            comparison, order = ("<", "DESC") if action == "up" else (">", "ASC")
            neighbor = db.execute(
                f"""SELECT id,position FROM jobs WHERE status='queued'
                AND position {comparison} ? ORDER BY position {order} LIMIT 1""",
                (row["position"],),
            ).fetchone()
            if neighbor:
                db.executemany(
                    "UPDATE jobs SET position=? WHERE id=?",
                    [(neighbor["position"], job), (row["position"], neighbor["id"])],
                )
            return {}
        raise HTTPException(409, "Job state changed")

    return command(key, request.model_dump_json(), apply)


@app.get("/api/queue")
def queue():
    return app.state.store.state()


@app.get("/api/events")
async def events():
    async def stream():
        last = None
        idle = 0
        while True:
            state = await run_in_threadpool(app.state.store.state, last, compact=True)
            if state:
                last = state["revision"]
                yield f"id: {last}\ndata: {json.dumps(state, ensure_ascii=False)}\n\n"
                idle = 0
            elif idle >= 10:
                yield "event: heartbeat\ndata: {}\n\n"
                idle = 0
            await asyncio.sleep(0.2)
            idle += 1

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/jobs/{job}")
def status(job: str):
    with app.state.store.connect() as db:
        return public(lookup(db, job))


@app.get("/api/jobs/{job}/image")
def image(job: str):
    store = app.state.store
    with store.connect() as db:
        if lookup(db, job)["status"] != "done":
            raise HTTPException(404)
        legacy = db.execute("SELECT png FROM legacy_jobs WHERE id=?", (job,)).fetchone()
    if legacy:
        return Response(legacy["png"], media_type="image/png")
    return FileResponse(store.image(job), media_type="image/png")
