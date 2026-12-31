"""Regression tests for v0.1.6 re-review findings (P1, P2-1..P2-10, P3)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from backend import (
    benchmark,
    components,
    gallery,
    history,
    lease,
    main,
    monitor,
    profiles,
    server_info,
)
from backend.engine import Snapshot, landscape, snapshot
from backend.sdcpp import EngineError
from backend.store import Store
from backend.test_api import local_client, post, wait
from backend.test_review_fixes import _install_fake_engine

ROOT = Path(__file__).resolve().parent.parent


def _write_gguf(path: Path, kv: dict[str, object]) -> None:
    """Write a minimal valid GGUF v3 file with given string/uint32 metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", 0)  # tensor_count
    buf += struct.pack("<Q", len(kv))  # kv_count
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
            buf += struct.pack("<Q", len(vb)) + vb
        elif isinstance(v, int):
            buf += struct.pack("<I", 4)  # GGUF_TYPE_UINT32
            buf += struct.pack("<I", v)
        else:
            raise TypeError(type(v))
    path.write_bytes(bytes(buf))


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]] | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    for name, (dtype, shape) in (tensors or {}).items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


# --- P1: Rollback aborts cleanly if safety backup fails ---


@pytest.mark.skipif(os.geteuid() == 0, reason="chmod 0500 does not block root")
def test_p1_rollback_aborts_cleanly_when_safety_backup_fails(tmp_path):
    prefix = tmp_path / "opt" / "diffusionhub"
    data = tmp_path / "var" / "lib" / "diffusionhub"
    etc = tmp_path / "etc" / "diffusionhub"
    models = tmp_path / "models"
    models.mkdir(parents=True)
    install_sh = ROOT / "deploy" / "install.sh"

    common = [
        "bash",
        str(install_sh),
        "--no-systemd",
        "--source",
        str(ROOT),
        "--prefix",
        str(prefix),
        "--data",
        str(data),
        "--etc",
        str(etc),
        "--models-dir",
        str(models),
        "--mode",
        "mock",
        "--port",
        "18095",
    ]
    subprocess.run([*common, "--version", "v1"], check=True, capture_output=True)
    subprocess.run([*common, "--version", "v2"], check=True, capture_output=True)
    assert (prefix / "current").read_text(encoding="utf-8").strip() == "v2"

    # Write a unique v2 marker row to live DB
    db_path = data / "database.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute("INSERT INTO collections(name) VALUES('keep-v2')")
        db.commit()

    backups_dir = data / "backups"
    backups_dir.chmod(0o500)
    try:
        res = subprocess.run(
            [
                "bash",
                str(install_sh),
                "--no-systemd",
                "--prefix",
                str(prefix),
                "--data",
                str(data),
                "--etc",
                str(etc),
                "--rollback",
                "v1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert (prefix / "current").read_text(encoding="utf-8").strip() == "v2"
        with sqlite3.connect(db_path) as db:
            row = db.execute(
                "SELECT name FROM collections WHERE name='keep-v2'"
            ).fetchone()
            assert row is not None and row[0] == "keep-v2"
    finally:
        backups_dir.chmod(0o755)


# --- P2-1 & P2-2: Durable purge tombstone, 503 on unlink error, 409 on non-trashed delete ---


@pytest.mark.skipif(os.geteuid() == 0, reason="chmod 0500 does not block root")
def test_p2_1_and_p2_2_durable_purge_tombstone_and_409_trash_guard(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")

    with local_client(main.app) as c:
        j1 = post(c, "purge-1", prompt="Snowy pines", profile="wai").json()["id"]
        wait(c, j1, "done")
        store = main.app.state.store

        # P2-2: Stale delete on restored (trash=0) image MUST return 409 notInTrash
        assert c.patch(f"/api/gallery/{j1}", json={"trash": True}).status_code == 204
        assert c.patch(f"/api/gallery/{j1}", json={"trash": False}).status_code == 204
        stale = c.delete(f"/api/gallery/{j1}")
        assert stale.status_code == 409
        assert stale.json()["detail"] == "notInTrash"
        assert store.image(j1).is_file()

        # P2-1: Trash image, make outputs dir read-only -> DELETE returns 503 purgeIncomplete
        assert c.patch(f"/api/gallery/{j1}", json={"trash": True}).status_code == 204
        store.images.chmod(0o500)
        try:
            resp = c.delete(f"/api/gallery/{j1}")
            assert resp.status_code == 503
            assert resp.json()["detail"] == "purgeIncomplete"
            assert store.image(j1).is_file()
            # Tombstone is recorded with completed=0 and blocks restore from resurrecting PNG!
            with store.connect() as db:
                tomb = db.execute(
                    "SELECT completed FROM gallery_purges WHERE id=?", (j1,)
                ).fetchone()
                assert tomb is not None and tomb[0] == 0
            restored = history.restore(store)
            assert restored["imported"] == 0
            assert restored.get("purged", 0) >= 1
            assert c.get("/api/gallery?mode=mock").json()["total"] == 0
            assert c.get("/api/gallery?mode=mock&trash=true").json()["total"] == 0
            assert c.get(f"/api/jobs/{j1}/image").status_code == 404
        finally:
            store.images.chmod(0o755)

        # Once directory is writable again, reconcile_purges removes leftover files and marks completed=1
        done_ids, failed_ids = gallery.reconcile_purges(store)
        assert j1 in done_ids and failed_ids == []
        assert not store.image(j1).exists()
        assert not store.image(j1).with_suffix(".json").exists()
        with store.connect() as db:
            tomb = db.execute(
                "SELECT completed FROM gallery_purges WHERE id=?", (j1,)
            ).fetchone()
            assert tomb is not None and tomb[0] == 1


# --- P2-3: Safe history cleanup preserves unindexed legacy BLOB & unresolved review ---


@pytest.mark.skipif(os.geteuid() == 0, reason="chmod 0500 does not block root")
def test_p2_3_clear_history_preserves_legacy_blob_and_review_jobs(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "hub.sqlite3"
    monkeypatch.setattr(main, "DATABASE", db_path)
    monkeypatch.setattr(main, "MODE", "mock")

    legacy_id = uuid4().hex
    snap = Snapshot.model_validate_json(snapshot("Legacy mountain", "wai", 77))
    png = landscape(snap)

    # Create v1 DB with legacy BLOB and block images/ directory during startup so backfill fails
    with sqlite3.connect(db_path) as db:
        db.executescript(
            (main.ROOT / "migrations/001.sql").read_text() + "PRAGMA user_version=1;"
        )
        db.execute(
            "INSERT INTO jobs(id,prompt,profile,seed,status,progress,png) "
            "VALUES(?,'Legacy mountain','wai',77,'done',100,?)",
            (legacy_id, png),
        )

    images_dir = Store(db_path).images
    images_dir.mkdir(parents=True, exist_ok=True)
    images_dir.chmod(0o500)
    try:
        with local_client(main.app) as c:
            store = main.app.state.store
            # Backfill failed to write PNG, so gallery doesn't have it yet, but history still serves it
            assert c.get("/api/gallery?mode=mock").json()["total"] == 0
            assert c.get(f"/api/jobs/{legacy_id}/image").content == png

            # Insert an unresolved review job with engine_id
            rev_id = uuid4().hex
            with store.connect(write=True) as db:
                db.execute(
                    "INSERT INTO jobs(id,snapshot,status,progress,position,engine_id,error) "
                    "VALUES(?,?,'review',50,999,'eng-99','unknownPost')",
                    (rev_id, snap.model_dump_json()),
                )

            # clear_history archives done job (does NOT delete legacy_jobs or jobs) and skips review
            res = post(c, "clear-safe", action="clear_history")
            assert res.status_code == 200
            with store.connect() as db:
                arch = db.execute(
                    "SELECT archived FROM jobs WHERE id=?", (legacy_id,)
                ).fetchone()
                assert arch is not None and arch[0] == 1
                assert (
                    db.execute(
                        "SELECT count(*) FROM legacy_jobs WHERE id=?", (legacy_id,)
                    ).fetchone()[0]
                    == 1
                )
                assert (
                    db.execute(
                        "SELECT status FROM jobs WHERE id=?", (rev_id,)
                    ).fetchone()[0]
                    == "review"
                )
            # Single-item remove refuses unresolved review job with 409
            rm_rev = post(c, "rm-rev", action="remove", id=rev_id)
            assert rm_rev.status_code == 409
            assert rm_rev.json()["detail"] == "unresolvedReview"

            # Unindexed legacy BLOB is STILL intact and backfills once images_dir is writable!
            images_dir.chmod(0o755)
            history.backfill(store)
            gal = c.get("/api/gallery?mode=mock").json()
            assert gal["total"] == 1
            assert gal["items"][0]["id"] == legacy_id
    finally:
        images_dir.chmod(0o755)


# --- P2-4: Persistent GPU block, uncertain POST, review busy check, resume reconciliation ---


def test_p2_4_persistent_gpu_block_uncertain_post_and_resume_reconcile(
    tmp_path, monkeypatch
):
    lock_path = tmp_path / "gpu.lock"
    l1 = lease.ExecutionLease(lock_path)
    l2 = lease.ExecutionLease(lock_path)

    # Persistent block written by instance 1 is immediately enforced by instance 2!
    l1.block("uncertainSubmit", job_id="b1", engine_id="eng-42", target="http://local")
    assert l2.blocked_reason() == "uncertainSubmit"
    assert l2.blocked_info()["engine_id"] == "eng-42"
    assert l2.try_acquire("other") is False

    # Uncertain POST in benchmark._exec_real_server returns stop_unconfirmed=True
    from backend.external import External

    store = Store(tmp_path / "bench.sqlite3")
    store.migrate()

    class _FakeUncertainClient:
        def submit(self, _body):
            raise EngineError("unknownPost", uncertain=True)

    tpl = {
        "id": "wai",
        "name": "WAI",
        "recipe": "sdxl-checkpoint",
        "initial": {
            "settings": {
                "width": 1024,
                "height": 1024,
                "steps": 4,
                "cfg": 1.0,
                "sampler": "lcm",
                "scheduler": "discrete",
                "negative_prompt": "",
                "clip_skip": None,
                "flow_shift": None,
                "vae_tiling": True,
            },
            "components": {"model": "checkpoints/wai.safetensors"},
            "loras": [],
        },
        "slots": [],
    }

    class _FakeEngine(External):
        def __init__(self):
            self.client = _FakeUncertainClient()
            self.profiles = {}
            self.url = "http://127.0.0.1:8370"

        def _catalog_with_recipes(self, _profiles):
            return (
                True,
                {"wai": tpl},
                {},
                {"sdxl-checkpoint": {"id": "sdxl-checkpoint", "models": {}}},
            )

    fake_eng = _FakeEngine()
    runner = benchmark.Runner(store, engine_getter=lambda: fake_eng)
    req = benchmark.BenchRequest(
        series="existing",
        profile="wai",
        prompt="test",
        steps=4,
        cfg=1.0,
        confirm=True,
    )
    res = runner._exec_real_server(
        req,
        {"id": "v1", "label": "v1", "params": {"vae_tiling": True}},
        {"kind": "measured", "iteration": 1},
        {},
    )
    assert res["stop_unconfirmed"] is True
    assert res["error"] == "uncertainSubmit"

    # _queue_busy MUST treat unresolved 'review' job as busy
    snap = Snapshot(
        mode="external",
        model="WAI",
        format="SDXL",
        lora=None,
        steps=20,
        profile="wai",
        prompt="p",
        seed=1,
    )
    with store.connect(write=True) as db:
        db.execute(
            "INSERT INTO jobs(id,snapshot,status,progress,position) "
            "VALUES('rev1',?,'review',50,1)",
            (snap.model_dump_json(),),
        )
    assert runner._queue_busy() is True

    # API resume reconciles remote engine_id before clearing persistent GPU block
    monkeypatch.setattr(main, "DATABASE", tmp_path / "api.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    remote_state = {"status": "generating"}

    class _FakeReconcileClient:
        def job(self, eid):
            assert eid == "eng-777"
            return {"status": remote_state["status"]}

    with local_client(main.app) as c:
        st = main.app.state.store
        st.lease.block("stopUnconfirmed", job_id="b2", engine_id="eng-777")
        fake_ext = _FakeEngine()
        fake_ext.client = _FakeReconcileClient()
        main.app.state.engine = fake_ext
        # While remote job is still generating, resume MUST refuse with 409 and keep block
        r1 = post(c, "res-1", action="resume")
        assert r1.status_code == 409
        assert r1.json()["detail"] == "stopUnconfirmed"
        assert st.lease.blocked_reason() == "stopUnconfirmed"

        # Once remote job reaches terminal 'completed', resume clears persistent block
        remote_state["status"] = "completed"
        r2 = post(c, "res-2", action="resume")
        assert r2.status_code == 200
        assert st.lease.blocked_reason() is None


# --- P2-5: Hard component compatibility gates & unknown compatibility status ---


def test_p2_5_hard_component_gates_and_unknown_status(tmp_path):
    # Create synthetic GGUF files with exact dimensions
    _write_gguf(
        tmp_path / "text_encoders" / "qwen3vl_8b.gguf",
        {"general.architecture": "qwen3vl", "qwen3vl.embedding_length": 4096},
    )
    _write_gguf(
        tmp_path / "text_encoders" / "mmproj_2048.gguf",
        {
            "general.architecture": "clip",
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": 2048,
        },
    )
    _write_gguf(
        tmp_path / "text_encoders" / "qwen3_06b.gguf",
        {"general.architecture": "qwen3", "qwen3.embedding_length": 1024},
    )
    _write_gguf(
        tmp_path / "text_encoders" / "qwen3_4b.gguf",
        {"general.architecture": "qwen3", "qwen3.embedding_length": 2560},
    )
    _write_gguf(
        tmp_path / "text_encoders" / "qwen3_8b.gguf",
        {"general.architecture": "qwen3", "qwen3.embedding_length": 4096},
    )
    _write_safetensors(tmp_path / "vae_approx" / "taesd.safetensors", {})
    _write_safetensors(tmp_path / "vae_approx" / "taesdxl.safetensors", {})
    _write_safetensors(tmp_path / "vae" / "mystery_vae.safetensors", {})

    # 1. Qwen3VL 4096 + mmproj 2048 -> dimMismatch, NOT compatible, NOT recommended, rejected by validate()
    qwen_recipe = {
        "id": "qwen-image-21",
        "name": "Qwen Image 2.1",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {
                "id": "llm",
                "required": True,
                "categories": ["text_encoders"],
                "label": "Qwen 3 VL 8B",
            },
            {"id": "llm_vision", "required": False, "categories": ["text_encoders"]},
            {"id": "vae", "required": False, "categories": ["vae"]},
        ],
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg_scale": 1},
    }
    qwen_files = {
        "diffusion_models/qwen-image-2.1-Q4_K_M.gguf": "diffusion_models",
        "text_encoders/qwen3vl_8b.gguf": "text_encoders",
        "text_encoders/mmproj_2048.gguf": "text_encoders",
        "vae/mystery_vae.safetensors": "vae",
    }
    caps = {
        "samplers": ["euler"],
        "schedulers": ["discrete"],
        "loras": [
            {"path": "sd15-turbo-4step.safetensors"},
            {"path": "sd3-turbo-8step.safetensors"},
        ],
    }
    tpl = profiles.template(
        "qwen",
        "Qwen",
        qwen_recipe,
        qwen_files,
        caps,
        {},
        trusted_roots=(tmp_path.resolve(),),
    )
    vis_slot = next(s for s in tpl["slots"] if s["id"] == "llm_vision")
    vis_opt = next(
        o for o in vis_slot["options"] if o["id"] == "text_encoders/mmproj_2048.gguf"
    )
    assert vis_opt["compatible"] is False
    assert vis_opt["reason"] == "dimMismatch"
    assert vis_opt["recommended"] is False
    assert vis_slot["recommended"] is None

    # Unknown-arch VAE gets compatibilityStatus="unknown" and recommended=False (never ★!)
    vae_slot = next(s for s in tpl["slots"] if s["id"] == "vae")
    vae_opt = next(
        o for o in vae_slot["options"] if o["id"] == "vae/mystery_vae.safetensors"
    )
    assert vae_opt["compatible"] is True
    assert vae_opt["compatibilityStatus"] == "unknown"
    assert vae_opt["recommended"] is False

    # sd15-turbo-4step & sd3-turbo-8step MUST NOT be classified as Qwen accelerators!
    assert tpl["accelerators"]["qwen_4step"] is None
    assert tpl["accelerators"]["qwen_8step"] is None
    for lo in tpl["loraOptions"]:
        assert lo["compatible"] is False
        assert lo["reason"] == "wrongLoraArch"

    # Server-side validate() rejects mismatched llm + llm_vision pair unless allow_incompatible=True
    caps_with_qwen = {
        **caps,
        "loras": [*caps["loras"], {"path": "qwen-omni-4step.safetensors"}],
    }
    tpl_v = profiles.template(
        "qwen",
        "Qwen",
        qwen_recipe,
        qwen_files,
        caps_with_qwen,
        {},
        trusted_roots=(tmp_path.resolve(),),
    )
    q_lora = [profiles.Adapter(path="qwen-omni-4step.safetensors", multiplier=1.0)]
    bad_models = {
        "diffusion_model": "diffusion_models/qwen-image-2.1-Q4_K_M.gguf",
        "llm": "text_encoders/qwen3vl_8b.gguf",
        "llm_vision": "text_encoders/mmproj_2048.gguf",
        "vae": "vae/mystery_vae.safetensors",
    }
    with pytest.raises(EngineError) as exc_info:
        profiles.validate(
            tpl_v,
            profiles.Settings(**tpl_v["initial"]["settings"]),
            bad_models,
            q_lora,
            allow_incompatible=False,
        )
    assert exc_info.value.code == "selection"
    # Explicit allow_incompatible=True permits experimental override
    profiles.validate(
        tpl_v,
        profiles.Settings(**tpl_v["initial"]["settings"]),
        bad_models,
        q_lora,
        allow_incompatible=True,
    )

    # 2. Z-Image rejects Qwen3-0.6B and Qwen3-8B, accepts ONLY Qwen3-4B!
    z_recipe = {
        "id": "z-image-turbo-v2-q8",
        "name": "Z-Image",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {
                "id": "llm",
                "required": True,
                "categories": ["text_encoders"],
                "label": "Qwen 3 4B",
            },
            {"id": "vae", "required": True, "categories": ["vae"]},
        ],
        "defaults": {"width": 768, "height": 768, "steps": 8, "cfg_scale": 1},
    }
    z_files = {
        "diffusion_models/z_image_turbo-Q8_0.gguf": "diffusion_models",
        "text_encoders/qwen3_06b.gguf": "text_encoders",
        "text_encoders/qwen3_4b.gguf": "text_encoders",
        "text_encoders/qwen3_8b.gguf": "text_encoders",
        "vae/ae.safetensors": "vae",
    }
    ztpl = profiles.template(
        "zimage",
        "Z-Image",
        z_recipe,
        z_files,
        caps,
        {},
        trusted_roots=(tmp_path.resolve(),),
    )
    zllm = next(s for s in ztpl["slots"] if s["id"] == "llm")
    by_id = {o["id"]: o for o in zllm["options"]}
    assert by_id["text_encoders/qwen3_4b.gguf"]["compatible"] is True
    assert by_id["text_encoders/qwen3_06b.gguf"]["compatible"] is False
    assert by_id["text_encoders/qwen3_06b.gguf"]["reason"] == "wrongEncoderSize"
    assert by_id["text_encoders/qwen3_8b.gguf"]["compatible"] is False
    assert by_id["text_encoders/qwen3_8b.gguf"]["reason"] == "wrongEncoderSize"

    # 3. Pure SD 1.5 taesd.safetensors is REJECTED on SDXL; taesdxl.safetensors is accepted
    sdxl_recipe = {
        "id": "sdxl-checkpoint",
        "name": "SDXL",
        "slots": [
            {"id": "model", "required": True, "categories": ["checkpoints"]},
            {"id": "tae", "required": False, "categories": ["vae_approx"]},
        ],
        "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 5},
    }
    sdxl_files = {
        "checkpoints/wai_sdxl.safetensors": "checkpoints",
        "vae_approx/taesd.safetensors": "vae_approx",
        "vae_approx/taesdxl.safetensors": "vae_approx",
    }
    stpl = profiles.template(
        "wai",
        "WAI",
        sdxl_recipe,
        sdxl_files,
        caps,
        {},
        trusted_roots=(tmp_path.resolve(),),
    )
    tae_slot = next(s for s in stpl["slots"] if s["id"] == "tae")
    t_by_id = {o["id"]: o for o in tae_slot["options"]}
    assert t_by_id["vae_approx/taesd.safetensors"]["compatible"] is False
    assert t_by_id["vae_approx/taesd.safetensors"]["reason"] == "wrongTaeArch"
    assert t_by_id["vae_approx/taesdxl.safetensors"]["compatible"] is True


# --- P2-6: Exact FLUX variant discovery (Dev vs Schnell vs Klein; skip ambiguous) ---


def test_p2_6_flux_variant_discovery_does_not_misbind_to_dev(tmp_path):
    entries = [
        {
            "id": "diffusion_models/flux1-dev-Q4_K_M.gguf",
            "category": "diffusion_models",
        },
        {
            "id": "diffusion_models/flux1-schnell-Q4_K_M.gguf",
            "category": "diffusion_models",
        },
        {
            "id": "diffusion_models/flux2-klein-4b-Q4_K_M.gguf",
            "category": "diffusion_models",
        },
        {
            "id": "diffusion_models/flux-mystery-custom-Q4_K_M.gguf",
            "category": "diffusion_models",
        },
    ]
    infos = {
        e["id"]: components.inspect_component(
            e["id"], e["category"], raw_entry=e, trusted_roots=(tmp_path.resolve(),)
        )
        for e in entries
    }
    recipes = {
        "flux1-dev": {
            "id": "flux1-dev",
            "name": "FLUX.1 Dev",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                }
            ],
            "defaults": {"steps": 20, "cfg_scale": 1},
        },
        "flux1-schnell": {
            "id": "flux1-schnell",
            "name": "FLUX.1 Schnell",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                }
            ],
            "defaults": {"steps": 4, "cfg_scale": 1},
        },
        "flux2-klein-4b": {
            "id": "flux2-klein-4b",
            "name": "FLUX.2 Klein 4B",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                },
                {
                    "id": "llm",
                    "required": True,
                    "categories": ["text_encoders"],
                    "label": "Qwen3 4B",
                },
            ],
            "defaults": {"steps": 4, "cfg_scale": 1},
        },
    }
    discovered = components.discover_extra_recipes({}, recipes, infos)
    by_model = {r["models"]["diffusion_model"]: r for _, _, r in discovered}
    assert by_model["diffusion_models/flux1-dev-Q4_K_M.gguf"]["id"] == "flux1-dev"
    assert (
        by_model["diffusion_models/flux1-schnell-Q4_K_M.gguf"]["id"] == "flux1-schnell"
    )
    assert (
        by_model["diffusion_models/flux1-schnell-Q4_K_M.gguf"]["defaults"]["steps"] == 4
    )
    assert (
        by_model["diffusion_models/flux2-klein-4b-Q4_K_M.gguf"]["id"]
        == "flux2-klein-4b"
    )
    # Ambiguous FLUX file MUST NOT silently bind to flux1-dev!
    assert "diffusion_models/flux-mystery-custom-Q4_K_M.gguf" not in by_model


# --- P2-7: CLI benchmark uses unified component catalog for renamed GGUF headers ---


def test_p2_7_cli_benchmark_resolves_renamed_gguf_via_component_catalog(tmp_path):
    mdir = tmp_path / "models"
    _write_gguf(
        mdir / "diffusion_models" / "qwen_custom_renamed.gguf",
        {"general.architecture": "qwen_image"},
    )
    _write_gguf(
        mdir / "text_encoders" / "enc_vl.gguf",
        {"general.architecture": "qwen3vl", "qwen3vl.embedding_length": 4096},
    )
    _write_gguf(
        mdir / "text_encoders" / "custom_renamed_projector.gguf",
        {
            "general.architecture": "clip",
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": 4096,
        },
    )
    _write_safetensors(
        mdir / "vae" / "qwen_vae.safetensors",
        {"decoder.conv_in.weight": ("F16", [128, 16, 3, 3, 3])},
    )
    _write_safetensors(
        mdir / "loras" / "qwen-omni-4step.safetensors",
        {"transformer_blocks.0.attn.to_q.lora.down.weight": ("F16", [16, 4096])},
    )

    eff: dict = {}
    cli_req = benchmark.BenchRequest(
        series="ab",
        profile="qwen",
        prompt="test",
        confirm=True,
    )
    args, _hashes = benchmark._resolve_model_cli_args(
        "qwen",
        mdir,
        cli_req,
        {"qwen_decoder": "vae"},
        effective_out=eff,
    )
    assert "--diffusion-model" in args
    assert (
        str((mdir / "diffusion_models" / "qwen_custom_renamed.gguf").resolve()) in args
    )
    assert "--llm" in args
    assert str((mdir / "text_encoders" / "enc_vl.gguf").resolve()) in args
    assert "--llm_vision" in args
    assert (
        str((mdir / "text_encoders" / "custom_renamed_projector.gguf").resolve())
        in args
    )
    assert "--vae" in args
    assert eff["components"]["llm"] == "text_encoders/enc_vl.gguf"
    assert (
        eff["components"]["llm_vision"] == "text_encoders/custom_renamed_projector.gguf"
    )


# --- P2-9: galleryRevision increments on every gallery mutation ---


def test_p2_9_gallery_revision_increments_on_all_mutations(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "rev.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")

    with local_client(main.app) as c:
        r0 = c.get("/api/queue").json()["galleryRevision"]
        j1 = post(c, "rev-1", prompt="Rev test", profile="wai").json()["id"]
        wait(c, j1, "done")
        r1 = c.get("/api/queue").json()["galleryRevision"]
        assert r1 > r0

        assert c.patch(f"/api/gallery/{j1}", json={"favorite": True}).status_code == 204
        r2 = c.get("/api/queue").json()["galleryRevision"]
        assert r2 > r1

        assert c.patch(f"/api/gallery/{j1}", json={"trash": True}).status_code == 204
        r3 = c.get("/api/queue").json()["galleryRevision"]
        assert r3 > r2

        assert c.delete(f"/api/gallery/{j1}").status_code == 204
        r4 = c.get("/api/queue").json()["galleryRevision"]
        assert r4 > r3


# --- P2-10: Passive server inventory never executes unverified/inactive binaries & verifies all ---


def test_p2_10_server_info_passive_inventory_no_exec_and_verifies_all_bins(
    tmp_path, monkeypatch
):
    engines = tmp_path / "engines"
    marker = tmp_path / "TRAP_EXECUTED"

    # 1. Inactive build with trap binary & valid SHA256SUMS: MUST NOT execute --version!
    inactive = engines / "inactive-trap"
    (inactive / "bin").mkdir(parents=True)
    trap_bin = inactive / "bin" / "sd-server"
    trap_bin.write_text(
        f"#!/bin/sh\ntouch '{marker}'\necho trap 1.0\n", encoding="utf-8"
    )
    trap_bin.chmod(0o755)
    h_trap = hashlib.sha256(trap_bin.read_bytes()).hexdigest()
    (inactive / "SHA256SUMS").write_text(f"{h_trap}  bin/sd-server\n", encoding="utf-8")

    # 2. Tampered build where sd-server passes SHA256SUMS but sd-cli is tampered -> checksumOk=False!
    tampered = engines / "tampered-cli"
    (tampered / "bin").mkdir(parents=True)
    ok_srv = tampered / "bin" / "sd-server"
    ok_srv.write_text(f"#!/bin/sh\ntouch '{marker}'\necho ok\n", encoding="utf-8")
    ok_srv.chmod(0o755)
    bad_cli = tampered / "bin" / "sd-cli"
    bad_cli.write_text("#!/bin/sh\necho tampered\n", encoding="utf-8")
    bad_cli.chmod(0o755)
    h_srv = hashlib.sha256(ok_srv.read_bytes()).hexdigest()
    (tampered / "SHA256SUMS").write_text(
        f"{h_srv}  bin/sd-server\n{'0' * 64}  bin/sd-cli\n",
        encoding="utf-8",
    )

    # 3. Passive manifest build: reads BUILD_INFO.json without executing binary
    passive = engines / "passive-meta"
    (passive / "bin").mkdir(parents=True)
    p_srv = passive / "bin" / "sd-server"
    p_srv.write_text(f"#!/bin/sh\ntouch '{marker}'\n", encoding="utf-8")
    p_srv.chmod(0o755)
    h_p = hashlib.sha256(p_srv.read_bytes()).hexdigest()
    (passive / "SHA256SUMS").write_text(f"{h_p}  bin/sd-server\n", encoding="utf-8")
    (passive / "BUILD_INFO.json").write_text(
        json.dumps({"commit": "400a530"}), encoding="utf-8"
    )

    # 4. Active verified build (fake engine)
    _install_fake_engine(engines, "vega-current")
    monkeypatch.setenv("DIFFUSIONHUB_ENGINES_DIR", str(engines))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINE", "vega-current")

    store = Store(tmp_path / "srv.sqlite3")
    store.migrate()
    server_info._CHECKSUM_CACHE.clear()
    server_info._VERSION_CACHE.clear()

    class _ActiveEng:
        build_name = "vega-current"
        binary = (engines / "vega-current" / "bin" / "sd-server").resolve()
        vae_tiling = True
        disable_f16 = False

        @staticmethod
        def healthy():
            return True

    info = server_info.collect_server_info(store, _ActiveEng(), "managed", None, {})
    by_name = {e["name"]: e for e in info["engines"]}

    # Trap marker MUST NEVER be created!
    assert not marker.exists()
    assert by_name["inactive-trap"]["checksumOk"] is True
    assert by_name["inactive-trap"]["version"] is None
    assert by_name["tampered-cli"]["checksumOk"] is False
    assert by_name["passive-meta"]["checksumOk"] is True
    assert by_name["passive-meta"]["version"] == "stable-diffusion.cpp (400a530)"
    assert by_name["vega-current"]["checksumOk"] is True


# --- P3: Synchronous swapActivity peak ---


def test_p3_synchronous_swap_activity_peak(tmp_path):
    store = Store(tmp_path / "mon.sqlite3")
    store.migrate()
    snap = Snapshot(
        mode="mock",
        model="WAI",
        format="SDXL",
        lora=None,
        steps=20,
        profile="wai",
        prompt="p",
        seed=1,
    )
    with store.connect(write=True) as db:
        db.execute(
            "INSERT INTO jobs(id,snapshot,status,progress,position) "
            "VALUES('jmon',?,'running',10,1)",
            (snap.model_dump_json(),),
        )

    # Alternating read-only and write-only spikes: synchronous peak is 100, NOT 200!
    monitor.save_peaks(
        store, "jmon", {"swapIn": 100.0, "swapOut": 0.0, "swapActivity": 100.0}
    )
    monitor.save_peaks(
        store, "jmon", {"swapIn": 0.0, "swapOut": 100.0, "swapActivity": 100.0}
    )
    with store.connect() as db:
        peaks = json.loads(
            db.execute("SELECT metrics FROM job_peaks WHERE job_id='jmon'").fetchone()[
                0
            ]
        )
    assert peaks["swapIn"] == 100.0
    assert peaks["swapOut"] == 100.0
    assert peaks["swapActivity"] == 100.0
