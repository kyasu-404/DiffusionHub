import errno
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from uuid import uuid4

import pytest
from PIL import Image

from tests.local import local_client

from . import main, worker
from .engine import Cancelled, Mock, Snapshot, landscape, snapshot
from .store import Store

PARAMS = {"profile": "qwen", "prompt": "Звёзды"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("DIFFUSIONHUB_URL", raising=False)
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")


def post(client, key=None, **params):
    path = "/api/queue" if "action" in params else "/api/jobs"
    return client.post(
        path, json=params, headers={"Idempotency-Key": key or uuid4().hex}
    )


def wait(client, job, state):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        row = client.get("/api/jobs/" + job).json()
        if row["status"] == state:
            return row
        time.sleep(0.03)
    pytest.fail(f"{job} did not reach {state}: {row}")


def test_generation():
    with local_client(main.app) as client:
        for invalid in [{"prompt": " "}, {"profile": "other"}, {"count": 17}]:
            assert post(client, **(PARAMS | invalid)).status_code == 422
        assert client.post("/api/jobs", json=PARAMS).status_code == 422
        response = post(client, "once", **PARAMS)
        assert response.status_code == 202
        job = response.json()["id"]
        row = wait(client, job, "done")
        assert (
            row["progress"] == 100
            and row["seed"] >= 0
            and row["prompt"] == PARAMS["prompt"]
        )
    with local_client(main.app) as client:
        assert post(client, "once", **PARAMS).json() == response.json()
        result = client.get(f"/api/jobs/{job}/image")
        assert result.headers["content-type"] == "image/png"
        image = Image.open(BytesIO(result.content))
        assert image.size == (1024, 1024) and image.format == "PNG"
        image.verify()


@pytest.mark.parametrize("mode", ["external", "managed", "invalid"])
def test_unavailable(monkeypatch, mode):
    monkeypatch.setattr(main, "MODE", mode)
    with local_client(main.app) as client:
        assert not client.get("/api/config").json()["available"]
        response = post(client, **PARAMS)
        assert response.status_code == 503 and mode in response.json()["detail"]


class Controlled(Mock):
    def __init__(self):
        self.release = Event()
        self.calls = []
        self.lookups = []
        self.result = None

    def generate(self, engine_id, request, progress, cancelled):
        self.calls.append((engine_id, request.seed))
        progress(10)
        assert self.release.wait(5)
        if cancelled():
            raise Cancelled
        return landscape(request)

    def recover(self, engine_id):
        self.lookups.append(engine_id)
        return self.result


@pytest.fixture
def engine(monkeypatch):
    fake = Controlled()
    monkeypatch.setitem(main.ENGINES, "mock", fake)
    return fake


def rows(client):
    return client.get("/api/queue").json()["jobs"]


def test_concurrent_batch_pause_cancel_restart_retry(engine):
    with local_client(main.app) as c:
        with ThreadPoolExecutor(4) as pool:
            responses = list(
                pool.map(
                    lambda _: post(c, "double", **PARAMS, count=3).json(), range(6)
                )
            )
        assert all(r == responses[0] for r in responses)
        assert post(c, "double", **PARAMS).status_code == 409
        a, b, d = responses[0]["ids"]
        wait(c, a, "running")
        jobs = rows(c)
        assert len(jobs) == len({j["seed"] for j in jobs}) == 3
        assert jobs[1]["snapshot"]["lora"] and jobs[1]["snapshot"]["steps"] == 4
        with (
            main.app.state.store.connect(write=True) as db,
            pytest.raises(sqlite3.IntegrityError),
        ):
            db.execute("UPDATE jobs SET snapshot='{}'")
        post(c, action="pause")
        post(c, action="up", id=d)
        assert [j["id"] for j in rows(c)] == [a, d, b]
        post(c, action="cancel", id=a)
        wait(c, a, "cancelling")
        assert len(engine.calls) == 1
        engine.release.set()
        wait(c, a, "cancelled")
        assert c.get(f"/api/jobs/{a}/image").status_code == 404
    with local_client(main.app) as c:
        assert c.get("/api/queue").json()["paused"]
        assert [j["id"] for j in rows(c)][:2] == [d, b]
        post(c, action="cancel", id=b)
        wait(c, b, "cancelled")
        retry = post(c, "retry", action="retry", id=a).json()
        assert post(c, "retry", action="retry", id=a).json() == retry
        assert wait(c, retry["id"], "queued")["snapshot"] == jobs[0]["snapshot"]
        post(c, action="resume")
        wait(c, retry["id"], "done")
        assert [seed for _, seed in engine.calls] == [
            jobs[i]["seed"] for i in [0, 2, 0]
        ]
        assert len(list(main.app.state.store.images.glob("*.png"))) == 2


@pytest.mark.parametrize("failure", ["space", "engine"])
def test_failure_does_not_drop_neighbors(engine, monkeypatch, failure):
    engine.release.set()
    if failure == "space":
        replace = os.replace

        def fail_once(src, dst):
            if len(engine.calls) == 1:
                raise OSError(errno.ENOSPC, "no space")
            replace(src, dst)

        monkeypatch.setattr(worker.os, "replace", fail_once)
    else:
        generate = engine.generate

        def fail_once(*args):
            png = generate(*args)
            if len(engine.calls) == 1:
                raise RuntimeError("engine error")
            return png

        monkeypatch.setattr(engine, "generate", fail_once)
    with local_client(main.app) as c:
        a, b, d = post(c, **PARAMS, count=3).json()["ids"]
        assert wait(c, a, "failed")["error"] == failure
        wait(c, b, "done")
        wait(c, d, "done")
        assert len(engine.calls) == 3
        assert {p.stem for p in main.app.state.store.images.iterdir()} == {b, d}


def child(code):
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env={
            **os.environ,
            "DIFFUSIONHUB_DATA": str(main.DATABASE.parent),
            "DIFFUSIONHUB_MODE": "mock",
        },
        timeout=10,
        capture_output=True,
    )


def test_second_process_rejected(engine):
    with local_client(main.app) as c:
        job = post(c, **PARAMS).json()["id"]
        wait(c, job, "running")
        process = child(
            "from tests.local import local_client; from backend.main import app; local_client(app).__enter__()"
        )
        assert process.returncode != 0 and b"already running" in process.stderr
        engine.release.set()
        wait(c, job, "done")
        assert len(engine.calls) == 1


@pytest.mark.parametrize("crash", ["unknown", "lookup", "rename", "temp", "partial"])
def test_process_crash(engine, crash):
    # Exit the entire process from the worker without cleanup or SQLite finalization.
    code = """
import os,time
from tests.local import local_client
from backend import main,worker
from backend.engine import landscape
def generate(self,engine_id,request,progress,cancelled):
    if crash in ('unknown','lookup'):
        os._exit(42)
    return landscape(request)
main.Mock.generate=generate
if crash=='rename':
    worker.finish=lambda *args:os._exit(42)
if crash=='partial':
    def interrupted(path):
        path.with_suffix('.tmp').write_bytes(b'broken')
        os._exit(42)
    worker.publish=interrupted
if crash=='temp':
    worker.publish=lambda *args:os._exit(42)
with local_client(main.app) as c:
    c.post('/api/jobs',json={'prompt':'test','profile':'wai','count':3},headers={'Idempotency-Key':'crash'})
    time.sleep(6)
"""
    process = child(f"crash={crash!r}\n" + code)
    assert process.returncode == 42, process.stderr
    store = Store(main.DATABASE)
    first, second, third = store.state()["jobs"]
    assert first["status"] == "running"
    if crash == "lookup":
        engine.result = landscape(Snapshot(**first["snapshot"]))
    engine.release.set()
    for _ in range(2):
        with local_client(main.app) as c:
            wait(c, third["id"], "done")
            wait(
                c, first["id"], "review" if crash in ("unknown", "partial") else "done"
            )
            assert len(rows(c)) == 3
            assert [seed for _, seed in engine.calls] == [second["seed"], third["seed"]]
            assert engine.lookups == (
                [first["engine_id"]]
                if crash in ("lookup", "unknown", "partial")
                else []
            )
            assert {p.name for p in store.images.iterdir()} == {
                j["id"] + suffix
                for j in rows(c)
                if j["status"] == "done"
                for suffix in [".png", ".json"]
            }


def test_migrate_v1():
    png = landscape(Snapshot.model_validate_json(snapshot("old", "wai", 12)))
    with sqlite3.connect(main.DATABASE) as db:
        db.executescript(
            (main.ROOT / "migrations/001.sql").read_text() + "PRAGMA user_version=1;"
        )
        db.executemany(
            "INSERT INTO jobs(id,prompt,profile,seed,status,progress,png) VALUES(?,'old','wai',12,?,0,?)",
            [("old", "done", png), ("lost", "running", None)],
        )
    with local_client(main.app) as c:
        assert c.get("/api/jobs/old/image").content == png
        assert c.get("/api/jobs/lost").json()["status"] == "review"


def test_full_database_rolls_back_whole_batch(monkeypatch):
    connect = sqlite3.connect

    def capped(*args, **kwargs):
        db = connect(*args, **kwargs)
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        db.execute(f"PRAGMA max_page_count={pages}")
        return db

    with local_client(main.app) as c:
        post(c, action="pause")
        request = {"profile": "wai", "prompt": "z" * 1800, "count": 16}
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", capped)
            assert post(c, "full", **request).status_code == 507
            assert rows(c) == []
        assert len(post(c, "full", **request).json()["ids"]) == 16
        assert len(rows(c)) == 16


def test_fixed_seed_batch_snapshot():
    with local_client(main.app) as c:
        post(c, action="pause")
        item = c.get("/api/config").json()["templates"][0]
        data = item["initial"]
        data["settings"].update(width=832, height=1152, flow_shift=2.5)
        ids = post(c, **PARAMS, **data, seed=2**32 - 1, count=3).json()["ids"]
        snapshots = [wait(c, i, "queued")["snapshot"] for i in ids]
        assert [s["seed"] for s in snapshots] == [2**32 - 1, 0, 1]
        assert all(
            s["settings"] == data["settings"]
            and s["loras"] == data["loras"]
            and s["size"] == [832, 1152]
            for s in snapshots
        )
