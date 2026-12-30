import logging
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Response

from .engine import PROFILES, Engine, Mock, Request

ROOT = Path(__file__).resolve().parent
DATABASE = ROOT.parent / "data" / "hub.sqlite3"
MODE = os.getenv("DIFFUSIONHUB_MODE", "mock")
ENGINES: dict[str, Engine] = {"mock": Mock()}


@contextmanager
def database():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


@asynccontextmanager
async def startup(app: FastAPI):
    DATABASE.parent.mkdir(exist_ok=True, parents=True)
    with database() as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        for file in sorted((ROOT / "migrations").glob("*.sql")):
            number = int(file.stem)
            if number > version:
                db.executescript(
                    f"BEGIN;\n{file.read_text()}\nPRAGMA user_version={number}; COMMIT;"
                )
        db.execute("UPDATE jobs SET status='failed' WHERE status='running'")
    yield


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


def run(engine: Engine, job: str, request: Request, seed: int):
    def progress(percent: int):
        with database() as db:
            db.execute("UPDATE jobs SET progress=? WHERE id=?", (percent, job))

    try:
        png = engine.generate(request, seed, progress)
        with database() as db:
            db.execute(
                "UPDATE jobs SET status='done', progress=100, png=? WHERE id=?",
                (png, job),
            )
    except Exception:
        logging.getLogger(__name__).exception("Generation failed for %s", job)
        with database() as db:
            db.execute("UPDATE jobs SET status='failed' WHERE id=?", (job,))


@app.post("/api/jobs", status_code=202)
def create(request: Request, tasks: BackgroundTasks):
    engine = ENGINES.get(MODE)
    if engine is None:
        raise HTTPException(503, f"Engine unavailable: {MODE}")
    if request.profile not in PROFILES:
        raise HTTPException(422, "Unknown profile")
    job = uuid4().hex
    seed = secrets.randbits(32)
    with database() as db:
        db.execute(
            "INSERT INTO jobs(id,prompt,profile,seed,status,progress) VALUES (?,?,?,?,'running',0)",
            (job, request.prompt, request.profile, seed),
        )
    tasks.add_task(run, engine, job, request, seed)
    return {"id": job}


@app.get("/api/jobs/{job}")
def status(job: str):
    with database() as db:
        row = db.execute(
            "SELECT id,status,progress,seed,profile,prompt FROM jobs WHERE id=?", (job,)
        ).fetchone()
    if not row:
        raise HTTPException(404)
    return dict(row)


@app.get("/api/jobs/{job}/image")
def image(job: str):
    with database() as db:
        row = db.execute("SELECT png FROM jobs WHERE id=?", (job,)).fetchone()
    if not row or not row["png"]:
        raise HTTPException(404)
    return Response(row["png"], media_type="image/png")
