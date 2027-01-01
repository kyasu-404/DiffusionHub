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
from fastapi import Request as HTTPRequest
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import auth, benchmark, gallery, history, latents, monitor, server_info
from .engine import (
    PROFILES,
    Engine,
    Mock,
    Request,
    Snapshot,
    configured_snapshot,
    snapshot,
)
from .external import External
from .managed import Managed
from .profiles import demo_templates, validate
from .sdcpp import EngineError
from .store import Store, enqueue, finish, public
from .worker import Worker

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DIFFUSIONHUB_DATA", ROOT.parent / "data"))
DATABASE = Path(
    os.getenv(
        "DIFFUSIONHUB_DB",
        DATA_DIR
        / (
            "database.sqlite3"
            if (DATA_DIR / "database.sqlite3").exists()
            or os.getenv("DIFFUSIONHUB_LAYOUT") == "production"
            else "hub.sqlite3"
        ),
    )
)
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
        gallery.reconcile_purges(store)
        history.backfill(store)
        app.state.store = store
        worker = None
        engine = ENGINES.get(MODE)
        app.state.problem = None
        if MODE == "external":
            try:
                engine = External.from_env()
            except (KeyError, ValueError):
                app.state.problem = "settingsMissing"
        elif MODE == "managed":
            try:
                engine = Managed.from_env(DATABASE.parent)
                await asyncio.to_thread(engine.start)
            except (KeyError, ValueError, RuntimeError, OSError) as exc:
                engine = None
                code = str(exc)
                app.state.problem = (
                    code
                    if code in ("managedStartFailed", "managedCrashed")
                    else "settingsMissing"
                )
        with store.connect() as db:
            if db.execute(
                """SELECT 1 FROM jobs WHERE status IN ('queued','running','cancelling')
                AND json_extract(snapshot,'$.mode')!=? LIMIT 1""",
                (MODE,),
            ).fetchone():
                if isinstance(engine, Managed):
                    await asyncio.to_thread(engine.stop)
                engine = None
                app.state.problem = "wrongMode"
        app.state.engine = engine
        collector = monitor.Collector(
            store, pid_getter=lambda: getattr(app.state.engine, "pid", None)
        )
        app.state.collector = collector
        collector.thread.start()
        bench = benchmark.Runner(store, collector, lambda: app.state.engine)
        app.state.bench = bench
        if engine is not None:
            worker = Worker(store, engine, collector.wake)
            worker.thread.start()
        try:
            yield
        finally:
            await asyncio.to_thread(bench.stop_all)
            if worker:
                worker.stop.set()
                await asyncio.to_thread(worker.thread.join)
            if isinstance(engine, Managed):
                await asyncio.to_thread(engine.stop)
            collector.stop.set()
            collector.wake.set()
            await asyncio.to_thread(collector.thread.join)


app = FastAPI(lifespan=startup, docs_url=None, redoc_url=None, openapi_url=None)


app.add_middleware(auth.Access)
app.include_router(auth.router)
app.include_router(gallery.router)
app.include_router(benchmark.router)


@app.get("/api/monitor")
def metrics(history: bool = False, job: str = "", since: float = 0):
    samples = app.state.collector.snapshot(history)
    if since:
        samples = [sample for sample in samples if sample["at"] > since]
    if not job:
        return {"samples": samples, "peaks": {}}
    with app.state.store.connect() as db:
        row = db.execute(
            "SELECT metrics FROM job_peaks WHERE job_id=?", (job,)
        ).fetchone()
    return {"samples": samples, "peaks": json.loads(row[0]) if row else {}}


@app.get("/api/server")
def server_status():
    return server_info.collect_server_info(
        app.state.store,
        app.state.engine,
        MODE,
        app.state.problem,
        PROFILES,
    )


@app.get("/api/config")
def config():
    engine = app.state.engine
    engine_build = getattr(engine, "build_name", None) or (
        os.getenv("DIFFUSIONHUB_ENGINE_VERSION") if MODE == "external" else None
    )
    response = {
        "mode": MODE if MODE in ("mock", "external", "managed") else "unknown",
        "engineBuild": engine_build,
        "latentProfiles": latents.capabilities(engine),
        "available": False,
        "profiles": [],
        "templates": [],
        "problem": app.state.problem,
        "cancel": False,
        "queueEnabled": engine is not None,
    }
    if not engine:
        return response
    profiles = PROFILES
    cancel = True
    if isinstance(engine, External):
        try:
            cancel, templates, errors = engine.catalog(engine.profiles)
            response["templates"] = list(templates.values())
        except EngineError as exc:
            response["problem"] = exc.code
            return response
        profiles = [name for name in engine.profiles if name not in errors]
        if not profiles and engine.profiles:
            response["problem"] = errors.get(next(iter(engine.profiles)))
        elif not templates:
            response["problem"] = "selection"
    else:
        response["templates"] = demo_templates(PROFILES)
    response.update(
        available=bool(response["templates"]),
        cancel=cancel,
        profiles=[
            {
                "id": name,
                "name": PROFILES[name][0],
                "format": PROFILES[name][1]
                if MODE == "mock"
                else engine.profiles[name].recipe,
                "steps": (4 if name == "qwen" else None)
                if MODE == "mock"
                else engine.profiles[name].steps,
            }
            for name in profiles
        ],
    )
    return response


Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


def command(key, payload, apply, *, require_engine=True):
    if require_engine and not app.state.engine:
        raise HTTPException(
            503,
            f"Engine unavailable: {MODE if MODE in ('mock', 'external', 'managed') else 'invalid'}",
        )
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
    engine = app.state.engine
    is_known_profile = request.profile in PROFILES
    if not is_known_profile and not request.settings:
        raise HTTPException(422, "Unknown profile")
    resolved_recipe = None
    resolved_model_name = None
    resolved_model_format = None
    effective_request = request
    if request.settings and engine:
        # Discovery may block on the network. Never hold a SQLite writer lock here.
        with app.state.store.connect() as db:
            prior = db.execute(
                "SELECT payload,response FROM commands WHERE key=?", (key,)
            ).fetchone()
            if prior:
                if prior["payload"] != request.model_dump_json():
                    raise HTTPException(409, "Key already used")
                return json.loads(prior["response"])
        try:
            if isinstance(engine, External):
                _, templates, _ = engine.catalog(engine.profiles)
            else:
                templates = {p["id"]: p for p in demo_templates(PROFILES)}
            if request.profile not in templates:
                if not is_known_profile:
                    raise HTTPException(422, "Unknown profile")
                raise EngineError("selection")
            tpl = templates[request.profile]
            resolved_recipe = tpl["recipe"]
            resolved_model_name = tpl.get("name")
            resolved_model_format = tpl.get("architecture") or resolved_recipe
            if tpl.get("tilingLocked") and not request.settings.vae_tiling:
                effective_request = request.model_copy(
                    update={
                        "settings": request.settings.model_copy(
                            update={"vae_tiling": True}
                        )
                    }
                )
            if effective_request.keep_latent:
                latents.check(
                    engine,
                    Snapshot.model_validate_json(
                        configured_snapshot(
                            effective_request, 0, MODE, None, resolved_recipe
                        )
                    ),
                )
            validate(
                tpl,
                effective_request.settings,
                effective_request.components,
                effective_request.loras,
                allow_incompatible=effective_request.allow_incompatible,
            )
        except EngineError as exc:
            raise HTTPException(422, exc.code) from None
    elif isinstance(engine, External) and request.profile not in engine.profiles:
        raise HTTPException(422, "selection")

    def submit(db):
        make_snapshot = engine.snapshot if isinstance(engine, External) else snapshot
        seeds = (
            random.SystemRandom().sample(range(2**32), request.count)
            if request.seed is None
            else [(request.seed + i) % 2**32 for i in range(request.count)]
        )
        if effective_request.settings:
            return enqueue(
                db,
                [
                    configured_snapshot(
                        effective_request,
                        seed,
                        MODE,
                        getattr(engine, "target", None),
                        recipe=resolved_recipe,
                        model_name=resolved_model_name,
                        model_format=resolved_model_format,
                    )
                    for seed in seeds
                ],
            )
        return enqueue(
            db, [make_snapshot(request.prompt, request.profile, seed) for seed in seeds]
        )

    return command(
        key,
        request.model_dump_json(exclude_unset=False)
        if request.settings or request.seed is not None
        else request.model_dump_json(include={"prompt", "profile", "count"}),
        submit,
    )


class Action(BaseModel):
    action: Literal[
        "pause",
        "resume",
        "cancel",
        "retry",
        "decode",
        "up",
        "down",
        "remove",
        "clear_history",
    ]
    id: str = ""


def lookup(db, job):
    row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
    if not row:
        raise HTTPException(404)
    return row


@app.post("/api/queue")
def change(request: Action, key: Key):
    job, action = request.id, request.action
    engine_label = MODE if MODE in ("mock", "external", "managed") else "invalid"
    # Safe local state operations (pause, reorder queued, cancel queued, history cleanup)
    # remain usable even when the engine is disabled (e.g. wrongMode), while execution
    # commands and cancelling active remote jobs require a running engine.
    require_engine = action in ("resume", "retry", "decode")
    if action == "resume":
        blocked = app.state.store.lease.blocked_info()
        if (
            blocked
            and blocked.get("engine_id")
            and isinstance(app.state.engine, External)
        ):
            try:
                remote = app.state.engine.client.job(blocked["engine_id"])
                if remote.get("status") in ("queued", "generating"):
                    raise HTTPException(409, "stopUnconfirmed")
            except EngineError as exc:
                if exc.code != "lostJob":
                    raise HTTPException(409, "stopUnconfirmed") from None

    def apply(db):
        if action in ("pause", "resume"):
            if action == "resume":
                app.state.store.lease.clear_block()
            db.execute(
                "UPDATE queue SET paused=?,revision=revision+1", (action == "pause",)
            )
            return {}
        if action == "clear_history":
            # Always archive 'done' jobs (preserving snapshots, legacy BLOBs and backfill ability).
            # Only delete 'failed'/'cancelled' records; never touch active or unresolved 'review' jobs.
            c1 = db.execute(
                """UPDATE jobs SET archived=1
                WHERE status='done' AND archived=0"""
            ).rowcount
            removable = [
                r["id"]
                for r in db.execute(
                    """SELECT id FROM jobs
                    WHERE status IN ('failed','cancelled')
                    AND NOT EXISTS (SELECT 1 FROM gallery g WHERE g.job_id=jobs.id)"""
                ).fetchall()
            ]
            for uid in removable:
                db.execute("DELETE FROM job_peaks WHERE job_id=?", (uid,))
                db.execute("DELETE FROM jobs WHERE id=?", (uid,))
            db.execute("UPDATE queue SET revision=revision+1")
            return {"cleared": c1 + len(removable)}
        row = lookup(db, job)
        state = row["status"]
        if action == "remove":
            if state == "done":
                db.execute("UPDATE jobs SET archived=1 WHERE id=?", (job,))
                return {}
            if state in ("failed", "cancelled"):
                linked = db.execute(
                    "SELECT 1 FROM gallery WHERE job_id=?", (job,)
                ).fetchone()
                if linked:
                    db.execute("UPDATE jobs SET archived=1 WHERE id=?", (job,))
                else:
                    db.execute("DELETE FROM job_peaks WHERE job_id=?", (job,))
                    db.execute("DELETE FROM jobs WHERE id=?", (job,))
                return {}
            if state == "review":
                raise HTTPException(409, "unresolvedReview")
            raise HTTPException(409, "Job state changed")
        if action == "decode":
            if (
                state != "done"
                or not db.execute(
                    "SELECT id FROM gallery WHERE job_id=? AND trash=0", (job,)
                ).fetchone()
            ):
                raise HTTPException(422, "latentExpired")
            try:
                snap = latents.decode_request(
                    app.state.engine, Snapshot.model_validate_json(row["snapshot"]), job
                )
                return enqueue(db, [snap.model_dump_json()])
            except EngineError as exc:
                raise HTTPException(422, exc.code) from None
        if action == "retry" and state in ("done", "failed", "cancelled", "review"):
            if json.loads(row["snapshot"])["mode"] != MODE:
                raise HTTPException(409, "wrongMode")
            return enqueue(db, [row["snapshot"]])
        if action == "cancel" and state in ("queued", "running", "cancelling"):
            if state == "queued":
                finish(db, job, "cancelled")
                return {}
            if not app.state.engine:
                raise HTTPException(503, f"Engine unavailable: {engine_label}")
            if state == "running" and not row["can_cancel"]:
                raise HTTPException(409, "cancelUnsupported")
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

    return command(key, request.model_dump_json(), apply, require_engine=require_engine)


@app.get("/api/queue")
def queue():
    return app.state.store.state()


@app.get("/api/events")
async def events(request: HTTPRequest):
    async def stream():
        last = None
        idle = 0
        while True:
            state = await run_in_threadpool(app.state.store.state, last, compact=True)
            if (state or idle >= 10) and not await run_in_threadpool(
                auth.valid, request
            ):
                yield "event: revoked\ndata: {}\n\n"
                return
            if state:
                last = (state["revision"], state.get("galleryRevision", 0))
                eid = f"{state['revision']}-{state.get('galleryRevision', 0)}"
                yield f"id: {eid}\ndata: {json.dumps(state, ensure_ascii=False)}\n\n"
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
        row = db.execute(
            """SELECT j.*,
            g.id AS gallery_id,
            g.trash AS gallery_trash,
            json_extract(g.metadata, '$.duration_ms') AS gallery_duration_ms,
            json_extract(g.metadata, '$.timings') AS gallery_timings,
            json_extract(g.metadata, '$.confirmed.steps') AS confirmed_steps
            FROM jobs j LEFT JOIN gallery g ON g.job_id=j.id WHERE j.id=?""",
            (job,),
        ).fetchone()
        if not row:
            raise HTTPException(404)
        item = public(row, live=app.state.store.get_live(job))
        peaks = db.execute(
            "SELECT metrics FROM job_peaks WHERE job_id=?", (job,)
        ).fetchone()
        item["peaks"] = json.loads(peaks[0]) if peaks else {}
        return item


@app.get("/api/jobs/{job}/remote")
def remote_status(job: str):
    """Read-only inspection of a job's remote sd-server status by local job ID."""
    with app.state.store.connect() as db:
        row = lookup(db, job)
    engine_id = row["engine_id"]
    base = {
        "job_id": job,
        "local_status": row["status"],
        "engine_id": engine_id,
    }
    if not engine_id:
        return {**base, "remote_status": "unknown", "reason": "noRemoteId"}
    engine = app.state.engine
    if not isinstance(engine, External):
        return {**base, "remote_status": "unavailable", "reason": "notHttpEngine"}
    try:
        reply = engine.client.job(engine_id)
    except EngineError as exc:
        return {**base, "remote_status": "error", "error": exc.code}
    prog = reply.get("progress")
    stage = prog.get("stage") if isinstance(prog, dict) else None
    return {
        **base,
        "remote_status": reply.get("status"),
        "created": reply.get("created"),
        "cancel_requested": bool(reply.get("cancel_requested", False)),
        "stage": stage,
    }


@app.get("/api/jobs/{job}/image")
def image(job: str):
    store = app.state.store
    with store.connect() as db:
        if lookup(db, job)["status"] != "done":
            raise HTTPException(404)
        gal = db.execute(
            "SELECT trash FROM gallery WHERE id=? OR job_id=?", (job, job)
        ).fetchone()
        if gal and gal["trash"]:
            raise HTTPException(404)
        legacy = db.execute("SELECT png FROM legacy_jobs WHERE id=?", (job,)).fetchone()
    if legacy:
        return Response(legacy["png"], media_type="image/png")
    return Response(
        gallery.original(store, job, allow_unindexed=True), media_type="image/png"
    )


def _static_root() -> Path | None:
    configured = os.getenv("DIFFUSIONHUB_STATIC")
    if configured:
        root = Path(configured).resolve()
        return root if (root / "index.html").is_file() else None
    sibling = ROOT.parent / "frontend"
    if (sibling / "index.html").is_file():
        return sibling.resolve()
    return None


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(404)
    root = _static_root()
    if root is None:
        raise HTTPException(404)
    rel = full_path.lstrip("/")
    if rel:
        candidate = (root / rel).resolve()
        if (
            candidate.is_relative_to(root)
            and candidate.is_file()
            and not (root / rel).is_symlink()
        ):
            headers = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if rel.startswith("assets/")
                else {"Cache-Control": "no-cache"}
            )
            return FileResponse(candidate, headers=headers)
    index = root / "index.html"
    if not index.is_file():
        raise HTTPException(404)
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
