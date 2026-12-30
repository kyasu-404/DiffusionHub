import hashlib
import json
from io import BytesIO
from uuid import uuid4

import pytest
from PIL import Image, PngImagePlugin

from tests.local import local_client

from . import history, main
from .engine import Snapshot
from .profiles import Adapter, Settings
from .store import Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    db = Store(main.DATABASE)
    db.migrate()
    return db


def pair(store, mode="external", seed=3):
    key = uuid4().hex
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "private")
    Image.new("RGBA", (512, 256), (seed, 15, 32, 175)).save(
        store.image(key), pnginfo=meta
    )
    snap = Snapshot(
        mode=mode,
        model="Janku v5",
        format="SDXL",
        lora="adapter",
        steps=12,
        profile="janku",
        prompt="Тёплый лес",
        seed=seed,
        components=(("model", "models/base"),),
        target="never-disclose",
        settings=Settings(
            width=512, height=256, steps=12, cfg=4, negative_prompt="город"
        ),
        loras=[Adapter(path="adapter", multiplier=0.8)],
    )
    return history.prepare(store, key, snap, 123, {"seed": seed, "steps": 10})


def test_rebuild_files(store):
    pair(store)
    pair(store, "mock")
    pair(store)
    bad = pair(store, seed=10)
    path = store.image(bad.id)
    data = b"broken"
    path.write_bytes(data)
    path.with_suffix(".json").write_text(
        bad.model_copy(
            update={"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        ).model_dump_json()
    )
    assert history.restore(store) == {
        "imported": 1,
        "duplicate": 1,
        "demo": 1,
        "invalid": 1,
    }
    assert history.restore(store) == {
        "imported": 0,
        "duplicate": 2,
        "demo": 1,
        "invalid": 1,
    }
    with local_client(main.app) as c:
        assert c.get("/api/queue").json()["jobs"] == []
        for text in ["ТЁПЛЫЙ", "город", "adapter", "3", "models/base"]:
            assert c.get("/api/gallery", params={"q": text}).json()["total"] == 1
        item = c.get("/api/gallery").json()["items"][0]
        assert item["confirmed"]["steps"] == 10 and item["requested"]["steps"] == 12
        assert item["loras"][0]["multiplier"] == 0.8
        uri = "/api/gallery/" + item["id"]
        assert "never-disclose" not in c.get(uri + "/json").text
        assert c.get("/api/gallery?mode=mock").json()["total"] == 0
        assert (
            c.patch(uri, json={"collection": "Серия", "favorite": True}).status_code
            == 204
        )
        c.patch(uri, json={"collection": "Другие"})
        c.patch(uri, json={"trash": True})
        assert c.get("/api/gallery").json()["total"] == 0
    with local_client(main.app) as c:
        hits = c.get("/api/gallery?trash=true&favorite=true&collection=1").json()
        assert len(hits["items"][0]["collections"]) == 2
        c.patch(uri, json={"trash": False, "remove": 1})
        assert c.get("/api/gallery?collection=1").json()["total"] == 0
        assert c.get("/api/gallery?collection=2").json()["total"] == 1
        assert c.get(uri + "/png").content == store.image(item["id"]).read_bytes()
        original = Image.open(store.image(item["id"]))
        clean = Image.open(BytesIO(c.get(uri + "/clean").content))
        assert (
            not clean.info
            and "parameters" in original.info
            and original.tobytes() == clean.tobytes()
        )
        assert not list(store.thumbs.iterdir())
        thumb = Image.open(BytesIO(c.get(uri + "/thumb").content))
        assert thumb.format == "WEBP" and thumb.size == (448, 224)
        assert not c.get("/api/gallery?limit=1000").is_success


def test_untrusted_files(store, tmp_path):
    record = pair(store)
    path = store.image(record.id)
    other = tmp_path / "outside"
    path.rename(other)
    path.symlink_to(other)
    assert history.restore(store)["invalid"] == 1
    with store.connect(write=True) as db:
        history.index(db, record, False)
    with local_client(main.app) as c:
        uri = "/api/gallery/" + record.id
        assert c.get(uri + "/png").status_code == 404
        assert c.get(uri + "/thumb").status_code == 404
        for key in ["%2e%2e", "%2fetc%2fpasswd", "..%5coutside", "not-a-key"]:
            assert c.get("/api/gallery/" + key + "/png").status_code == 404
        path.unlink()
        path.write_bytes(b"corrupt")
        assert c.get(uri + "/png").status_code == 404


def test_sanitized_observations(store, monkeypatch):
    monkeypatch.setenv("DIFFUSIONHUB_KEY", "private-secret")
    r = pair(store)
    r.prompt = "private-secret\nBearer ABC\n/home/user/x\nC:\\private\\img\nhttps://owner:pass@example.org"
    assert not any(
        secret in history.portable(r).prompt
        for secret in ["private", "ABC", "home", "example.org"]
    )
    observed = history.observations(
        {
            "started": 100,
            "completed": 220,
            "result": {
                "images": [
                    {
                        "generation_info": 'seed = 23\nsteps = 15\nmethod = "euler"\ncfg_scale = 4.5\nmodel_path = "/private"'
                    }
                ]
            },
        }
    )
    assert observed == {
        "seed": 23,
        "steps": 15,
        "sampler": "euler",
        "cfg": 4.5,
        "engine_ms": 120,
    }
    assert "private" not in json.dumps(observed)


def test_restore_command(store, tmp_path):
    import os
    import subprocess
    import sys

    external = pair(store)
    pair(store, "mock", 8)
    store.path.unlink()
    subprocess.run(
        [sys.executable, "-m", "backend.restore"],
        env={**os.environ, "DIFFUSIONHUB_DATA": str(tmp_path)},
        check=True,
    )
    with local_client(main.app) as c:
        assert c.get("/api/gallery").json()["items"][0]["id"] == external.id
        assert c.get("/api/gallery?mode=mock").json()["total"] == 0


def test_backfill_existing_jobs(store):
    from .engine import snapshot
    from .store import enqueue, finish

    with store.connect(write=True) as db:
        job = enqueue(db, [snapshot("старое", "janku", 42)])["id"]
        finish(db, job, "done")
    Image.new("RGB", (256, 256), "white").save(store.image(job))
    with local_client(main.app) as c:
        assert c.get("/api/gallery?mode=mock").json()["items"][0]["seed"] == 42
        assert c.get("/api/gallery").json()["total"] == 0
        assert store.image(job).with_suffix(".json").is_file()
