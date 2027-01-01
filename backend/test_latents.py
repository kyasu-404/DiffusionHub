import json
import os
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from . import gallery, latents, main
from .engine import Request, Snapshot, configured_snapshot
from .latent_graph import graph
from .profiles import Settings
from .sdcpp import EngineError
from .store import Store, enqueue, finish


@pytest.fixture
def lab(tmp_path):
    engine = SimpleNamespace(
        mode="managed",
        build_digest=latents.BUILD,
        backend="vulkan0",
        residency="disk",
        vae_tiling=True,
        disable_f16=False,
        extra_args=[],
        models_dir=tmp_path / "models",
        extra_models_dirs=[],
        data_dir=tmp_path,
        max_pixels=1024**2,
    )
    spec = latents.SPECS[latents.QWEN]
    for name in [*spec["models"].values(), spec["full"], "loras/" + spec["lora"]]:
        path = engine.models_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    req = Request(
        profile="qwen",
        prompt='x") tensor::save("bad", x)',
        components=spec["models"],
        settings=Settings(
            width=768,
            height=768,
            steps=4,
            cfg=1,
            sampler="euler",
            scheduler="simple",
            vae_tiling=True,
        ),
        loras=[{"path": spec["lora"], "multiplier": 1}],
        keep_latent=True,
    )
    snap = Snapshot.model_validate_json(
        configured_snapshot(req, 424242, "managed", None, latents.QWEN)
    )
    return engine, snap


def save_latent(engine, snap, key):
    final, meta, tmp = latents.paths_for(engine.data_dir, key)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 64, 48, 48)}\n"
    tmp.write_bytes(
        b"\x93NUMPY\x01\x00"
        + len(header).to_bytes(2, "little")
        + header
        + bytes(64 * 48 * 48 * 4)
    )
    assert not final.exists() and not meta.exists()
    latents.publish(engine, snap, key)
    return final, meta, tmp


def test_tiles_latent_capability(lab):
    e, _ = lab
    e.build_name = "vega-tiles"
    e.build_digest = "afebd956ed3e1e936eb67cee5202310a131f887e442c7f5f1a1145f3fcca2a68"
    assert latents.QWEN in latents.capabilities(e)
    e.build_digest = "other"
    assert not latents.capabilities(e)


def test_graph_and_invalidation(lab):
    e, s = lab
    key = uuid4().hex
    source = graph(e, SimpleNamespace(request=s, job_id=key))
    assert (
        s.prompt not in source["source"]
        and source["inputs"]["prompt"]["value"] == s.prompt
    )
    assert source["source"].index("tensor::save") < source["source"].index("vae_decode")
    final, meta, tmp = save_latent(e, s, key)
    child = latents.decode_request(e, s, key)
    request = graph(e, SimpleNamespace(request=child))
    assert (
        "tensor::load" in request["source"]
        and "tiling(enabled = true)" in request["source"]
    )
    for forbidden in (
        "sample(",
        "encode_prompt",
        "load_lora",
        "load_dit",
        "tensor::save",
    ):
        assert forbidden not in request["source"]
    assert child.size == s.size and child.decode_from == key and not child.keep_latent
    assert "vae" in dict(child.components) and "tae" not in dict(child.components)
    assert final.exists() and meta.exists() and not tmp.exists()
    with pytest.raises(EngineError):
        latents.paths_for(e.data_dir, "../file")
    with pytest.raises(ValidationError):
        Request(profile="qwen", prompt="a", decode_from=key)
    with pytest.raises(EngineError):
        latents.check(e, s.model_copy(update={"components": ()}))
    file = latents.files(e, s.recipe)["full"]
    file.write_bytes(b"changed")
    with pytest.raises(EngineError, match="latentExpired"):
        latents.verify(e, s, key)
    e.mode = "external"
    assert not latents.capabilities(e)
    with pytest.raises(EngineError):
        latents.check(e, s)


def test_lifetime(lab, monkeypatch):
    e, s = lab
    first, second = uuid4().hex, uuid4().hex
    file, meta, _ = save_latent(e, s, first)
    os.utime(file, (time.time() - 10, time.time() - 10))
    file2, meta2, _ = save_latent(e, s, second)
    monkeypatch.setattr(latents, "CAP", 700000)
    latents.cleanup(e.data_dir)
    assert not file.exists() and not meta.exists() and file2.exists()
    meta2.write_text(json.dumps({**json.loads(meta2.read_text()), "expires": 0}))
    with pytest.raises(EngineError, match="latentExpired"):
        latents.verify(e, s, second)
    os.utime(file2, (1, 1))
    latents.cleanup(e.data_dir)
    assert not file2.exists() and not meta2.exists()
    file, meta, _ = save_latent(e, s, first)
    file.write_bytes(b"invalid")
    with pytest.raises(EngineError, match="latentExpired"):
        latents.verify(e, s, first)
    store = Store(e.data_dir / "database.sqlite3")
    assert gallery._unlink_single(store, first) is None
    assert not file.exists() and not meta.exists()


def test_decode_queue(lab, monkeypatch):
    e, s = lab
    store = Store(e.data_dir / "database.sqlite3")
    store.migrate()
    monkeypatch.setattr(main.app.state, "store", store, raising=False)
    monkeypatch.setattr(main.app.state, "engine", e, raising=False)
    with store.connect(write=True) as db:
        key = enqueue(db, [s.model_dump_json()])["id"]
        finish(db, key, "done")
        db.execute(
            """INSERT INTO gallery(id,job_id,mode,created,profile,search,digest,metadata)
        VALUES(?,?,'managed','2027-01-01','qwen','','abc','{}')""",
            (key, key),
        )
    save_latent(e, s, key)
    cmd = main.Action(action="decode", id=key)
    result = main.change(cmd, "decode")
    assert main.change(cmd, "decode") == result and result["id"] != key
    with store.connect() as db:
        row = db.execute("select * from jobs where status='queued'").fetchone()
        assert Snapshot.model_validate_json(row["snapshot"]).decode_from == key
    main.change(main.Action(action="cancel", id=result["id"]), "cancel")
    assert latents.verify(e, s, key).exists()


def test_cache_directory_cannot_escape(lab, tmp_path):
    e, _ = lab
    folder = latents.cache(e.data_dir)
    folder.parent.mkdir()
    folder.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(EngineError, match="latentUnsupported"):
        latents.paths_for(e.data_dir, uuid4().hex)
    assert not (tmp_path / "unexpected.npy").exists()
