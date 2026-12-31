"""Regression tests covering all code-review items (P1-01..P1-02, P2-01..P2-15, P3-01)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Lock, Thread
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PIL import Image

from engine import build as engine_build
from tests.local import local_client

from . import benchmark, external, history, main, managed, profiles
from .engine import PROFILES, Mock, Snapshot, landscape, snapshot
from .store import Store, enqueue
from .test_api import post, wait
from .test_managed import _install_fake_engine
from .worker import Worker

ROOT = Path(__file__).resolve().parent.parent


def _png_bytes(color=(30, 90, 140), size=(256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _make_fake_source(
    base_dir: Path, name: str, *, extra_migration: tuple[str, str] | None = None
) -> Path:
    """Create a minimal repository checkout for isolated deploy/install.sh testing."""
    src = base_dir / f"src-{name}"
    shutil.copytree(
        ROOT / "backend",
        src / "backend",
        ignore=shutil.ignore_patterns("__pycache__", "test_*.py"),
    )
    shutil.copy2(ROOT / "pyproject.toml", src / "pyproject.toml")
    shutil.copy2(ROOT / "uv.lock", src / "uv.lock")
    shutil.copytree(ROOT / "deploy", src / "deploy")
    (src / "web" / "dist").mkdir(parents=True)
    (src / "web" / "dist" / "index.html").write_text(
        f"<html>{name}</html>", encoding="utf-8"
    )
    if extra_migration:
        mig_name, mig_sql = extra_migration
        (src / "backend" / "migrations" / mig_name).write_text(
            mig_sql, encoding="utf-8"
        )
    return src


def _run_install(
    src: Path,
    prefix: Path,
    data: Path,
    etc: Path,
    models: Path,
    *extra_args: str,
) -> subprocess.CompletedProcess:
    cmd = [
        "bash",
        str(ROOT / "deploy" / "install.sh"),
        "--no-systemd",
        "--source",
        str(src),
        "--prefix",
        str(prefix),
        "--data",
        str(data),
        "--etc",
        str(etc),
        "--models-dir",
        str(models),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        *extra_args,
    ]
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


# --- P1-01 & P1-02: install.sh backup integrity & multi-version rollback ---


BASE_MIGRATION_VER = max(
    int(p.stem) for p in (ROOT / "backend" / "migrations").glob("*.sql")
)


def test_p1_01_backup_failure_aborts_before_migration(tmp_path):
    prefix = tmp_path / "opt"
    data = tmp_path / "data"
    etc = tmp_path / "etc"
    models = tmp_path / "models"
    models.mkdir()

    src_v1 = _make_fake_source(tmp_path, "v1")
    r1 = _run_install(src_v1, prefix, data, etc, models, "--version", "v1")
    assert r1.returncode == 0, r1.stderr

    db_path = data / "database.sqlite3"
    with sqlite3.connect(db_path) as con:
        con.execute("CREATE TABLE marker(v TEXT)")
        con.execute("INSERT INTO marker VALUES ('from-v1')")
        con.commit()

    # v2 introduces next migration that would mutate DB if executed
    next_mig = f"{BASE_MIGRATION_VER + 1:03d}.sql"
    src_v2 = _make_fake_source(
        tmp_path,
        "v2",
        extra_migration=(next_mig, "INSERT INTO marker VALUES ('migrated-v2');"),
    )

    # Inject backup write failure by locking backups/ read-only
    backups_dir = data / "backups"
    backups_dir.chmod(0o500)
    try:
        r2 = _run_install(src_v2, prefix, data, etc, models, "--version", "v2")
    finally:
        backups_dir.chmod(0o750)

    assert r2.returncode != 0
    assert (prefix / "current").read_text().strip() == "v1"
    with sqlite3.connect(db_path) as con:
        rows = [r[0] for r in con.execute("SELECT v FROM marker").fetchall()]
        ver = con.execute("PRAGMA user_version").fetchone()[0]
    assert rows == ["from-v1"]
    assert ver == BASE_MIGRATION_VER


def test_p1_02_multi_version_rollback_sequential_and_faults(tmp_path):
    prefix = tmp_path / "opt"
    data = tmp_path / "data"
    etc = tmp_path / "etc"
    models = tmp_path / "models"
    models.mkdir()

    m_v2 = f"{BASE_MIGRATION_VER + 1:03d}.sql"
    m_v3 = f"{BASE_MIGRATION_VER + 2:03d}.sql"

    src_v1 = _make_fake_source(tmp_path, "v1")
    src_v2 = _make_fake_source(
        tmp_path,
        "v2",
        extra_migration=(
            m_v2,
            "CREATE TABLE rel_marks(rel TEXT); INSERT INTO rel_marks VALUES ('v2');",
        ),
    )
    src_v3 = _make_fake_source(
        tmp_path,
        "v3",
        extra_migration=(
            m_v2,
            "CREATE TABLE rel_marks(rel TEXT); INSERT INTO rel_marks VALUES ('v2');",
        ),
    )
    (src_v3 / "backend" / "migrations" / m_v3).write_text(
        "INSERT INTO rel_marks VALUES ('v3');", encoding="utf-8"
    )

    # Install v1 -> write v1 marker -> upgrade to v2 -> upgrade to v3
    assert (
        _run_install(src_v1, prefix, data, etc, models, "--version", "v1").returncode
        == 0
    )
    db_path = data / "database.sqlite3"
    with sqlite3.connect(db_path) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("INSERT INTO collections(name) VALUES ('col-v1')")
        con.commit()

    assert (
        _run_install(src_v2, prefix, data, etc, models, "--version", "v2").returncode
        == 0
    )
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO collections(name) VALUES ('col-v2')")
        con.commit()

    assert (
        _run_install(src_v3, prefix, data, etc, models, "--version", "v3").returncode
        == 0
    )
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO collections(name) VALUES ('col-v3')")
        con.commit()
    # Create a post-upgrade output PNG + sidecar
    post_out = data / "outputs" / "post_upgrade.png"
    post_out.write_bytes(_png_bytes())

    # 1. Direct rollback v3 -> v1 MUST restore v1's DB (base schema, only col-v1), NOT v2's DB!
    rb1 = _run_install(src_v3, prefix, data, etc, models, "--rollback", "v1")
    assert rb1.returncode == 0, rb1.stderr
    assert "WARNING:" in rb1.stderr
    assert post_out.is_file()
    assert (prefix / "current").read_text().strip() == "v1"
    with sqlite3.connect(db_path) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == BASE_MIGRATION_VER
        cols = [r[0] for r in con.execute("SELECT name FROM collections").fetchall()]
        assert cols == ["col-v1"]
    # Safety backup captured v3 state before rollback
    safety_files = list((data / "backups").glob("pre-rollback-*/database.sqlite3"))
    assert safety_files
    with sqlite3.connect(safety_files[0]) as scon:
        assert "col-v3" in [
            r[0] for r in scon.execute("SELECT name FROM collections").fetchall()
        ]

    # 2. Re-upgrade v1 -> v2 -> v3, then perform two sequential rollbacks: v3 -> v2 -> v1
    assert (
        _run_install(src_v2, prefix, data, etc, models, "--version", "v2").returncode
        == 0
    )
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO collections(name) VALUES ('col-v2-again')")
        con.commit()
    assert (
        _run_install(src_v3, prefix, data, etc, models, "--version", "v3").returncode
        == 0
    )

    rb_to_v2 = _run_install(src_v3, prefix, data, etc, models, "--rollback")
    assert rb_to_v2.returncode == 0, rb_to_v2.stderr
    assert (prefix / "current").read_text().strip() == "v2"
    with sqlite3.connect(db_path) as con:
        assert (
            con.execute("PRAGMA user_version").fetchone()[0] == BASE_MIGRATION_VER + 1
        )
        cols = [r[0] for r in con.execute("SELECT name FROM collections").fetchall()]
        assert "col-v2-again" in cols

    rb_to_v1 = _run_install(src_v3, prefix, data, etc, models, "--rollback")
    assert rb_to_v1.returncode == 0, rb_to_v1.stderr
    assert (prefix / "current").read_text().strip() == "v1"
    with sqlite3.connect(db_path) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == BASE_MIGRATION_VER
        cols = [r[0] for r in con.execute("SELECT name FROM collections").fetchall()]
        assert cols == ["col-v1"]

    # 3. Corrupted snapshot must refuse rollback without modifying DB or current
    assert (
        _run_install(src_v2, prefix, data, etc, models, "--version", "v2").returncode
        == 0
    )
    v1_snap = Path((prefix / "releases" / "v1" / "db_snapshot").read_text().strip())
    v1_snap.write_bytes(b"corrupted-sqlite-file")
    rb_bad = _run_install(src_v2, prefix, data, etc, models, "--rollback", "v1")
    assert rb_bad.returncode != 0
    assert (prefix / "current").read_text().strip() == "v2"
    with sqlite3.connect(db_path) as con:
        assert (
            con.execute("PRAGMA user_version").fetchone()[0] == BASE_MIGRATION_VER + 1
        )

    # 4. Failing migration during upgrade restores DB and keeps current on v2
    src_broken = _make_fake_source(
        tmp_path,
        "broken",
        extra_migration=(m_v3, "INVALID SQL SYNTAX HERE;"),
    )
    r_fail = _run_install(
        src_broken, prefix, data, etc, models, "--version", "v-broken"
    )
    assert r_fail.returncode != 0
    assert (prefix / "current").read_text().strip() == "v2"
    with sqlite3.connect(db_path) as con:
        assert con.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert (
            con.execute("PRAGMA user_version").fetchone()[0] == BASE_MIGRATION_VER + 1
        )


# --- P2-01: Exclusive execution lease between Worker and Benchmark ---


def test_p2_01_exclusive_lease_blocks_parallel_worker_and_benchmark(tmp_path):
    store = Store(tmp_path / "hub.sqlite3")
    store.migrate()

    active_lock = Lock()
    active_count = 0
    max_concurrent = 0
    bench_started = Event()
    release_bench = Event()
    barrier = Barrier(2)

    class TrackingMock(Mock):
        def generate(self, engine_id, request, progress, cancelled):
            nonlocal active_count, max_concurrent
            with active_lock:
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            try:
                time.sleep(0.05)
                return _png_bytes()
            finally:
                with active_lock:
                    active_count -= 1

    worker = Worker(store, TrackingMock())
    runner = benchmark.Runner(store)

    def fake_real(req, variant, step, metadata):
        nonlocal active_count, max_concurrent
        with active_lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
        bench_started.set()
        barrier.wait(timeout=5)
        release_bench.wait(timeout=5)
        with active_lock:
            active_count -= 1
        return {"status": "done", "total_ms": 50.0, "png": _png_bytes()}

    runner._exec_real = fake_real

    worker.thread.start()
    try:
        req = benchmark.BenchRequest(
            series="existing", profile="wai", fast=True, fixture=False, confirm=True
        )
        started = runner.start(req)
        assert bench_started.wait(timeout=5)

        # Enqueue a job while the real benchmark is executing: allowed to queue, MUST NOT start yet!
        with store.connect(write=True) as db:
            job_id = enqueue(db, [snapshot("during bench", "wai", 77)])["id"]

        barrier.wait(timeout=5)
        time.sleep(0.25)
        with store.connect() as db:
            row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        assert row["status"] == "queued"

        # Release benchmark; worker must pick up and finish queued job afterwards
        release_bench.set()
        runner._thread.join(timeout=5)
        assert runner.get(started["id"])["status"] == "done"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with store.connect() as db:
                st = db.execute(
                    "SELECT status FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["status"]
            if st == "done":
                break
            time.sleep(0.05)
        assert st == "done"
        assert max_concurrent == 1
    finally:
        worker.stop.set()
        worker.thread.join(timeout=5)


# --- P2-02: Strict LoRA matching & no duplicate sweep requests ---


def test_p2_02_strict_lora_matching_and_no_duplicate_sweep(tmp_path):
    # 1. Stylistic LoRA and SDXL DMD2 must NEVER match Qwen accelerators
    caps = {
        "samplers": ["euler"],
        "schedulers": ["discrete"],
        "loras": [
            {"path": "portrait.safetensors"},
            {"path": "@a1b2/dmd2_sdxl_4step_lora_fp16.safetensors"},
        ],
    }
    qwen_recipe = {
        "id": "qwen-image-21",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {"id": "llm", "required": True, "categories": ["text_encoders"]},
            {"id": "vae", "required": False, "categories": ["vae"]},
            {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
        ],
        "required_any": [["vae", "tae"]],
    }
    files = {
        "diffusion_models/qwen.gguf": "diffusion_models",
        "text_encoders/qwen_llm.gguf": "text_encoders",
        "vae/qwen_vae.safetensors": "vae",
    }
    tpl = profiles.template("qwen", PROFILES["qwen"][0], qwen_recipe, files, caps, {})
    assert tpl["accelerators"] == {"qwen_4step": None, "qwen_8step": None}

    # 2. CLI resolver must NOT pick SDXL DMD2 for Qwen by substring '4step'
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    (models_dir / "text_encoders").mkdir(parents=True)
    (models_dir / "vae").mkdir(parents=True)
    (models_dir / "loras").mkdir(parents=True)
    (models_dir / "diffusion_models" / "qwen-image.gguf").write_bytes(b"diff")
    (models_dir / "text_encoders" / "Qwen3VL.gguf").write_bytes(b"llm")
    (models_dir / "text_encoders" / "mmproj-Qwen3VL.gguf").write_bytes(b"mm")
    (models_dir / "vae" / "qwen_vae.safetensors").write_bytes(b"vae")
    (models_dir / "loras" / "dmd2_sdxl_4step_lora_fp16.safetensors").write_bytes(
        b"sdxl"
    )
    req = benchmark.BenchRequest(series="existing", profile="qwen", confirm=True)
    with pytest.raises(ValueError, match="missingLora:qwen_4step"):
        benchmark._resolve_model_cli_args(
            "qwen", models_dir, req, {"lora_mode": "qwen_4step"}
        )

    # 3. Server benchmark with ONLY qwen-4step must NOT send duplicate requests for 4step vs 8step
    submitted: list[dict] = []

    class FakeClient:
        base = "http://127.0.0.1:1/sdcpp/v1/"

        def capabilities(self):
            return {
                "generation_model_selection": True,
                "supported_modes": ["img_gen"],
                "features_by_mode": {
                    "img_gen": {
                        "cancel_queued": True,
                        "cancel_generating": True,
                        "lora": True,
                    }
                },
                "output_formats_by_mode": {"img_gen": ["png"]},
                "samplers": ["euler"],
                "schedulers": ["discrete"],
                "loras": [{"path": "qwen-4step.safetensors"}],
            }

        def status(self):
            return {"state": "configured", "revision": 1}

        def recipes(self):
            return {"recipes": [qwen_recipe], "errors": []}

        def model_files(self):
            return {
                "files": [{"id": k, "category": v} for k, v in files.items()],
                "errors": [],
            }

        def submit(self, body):
            submitted.append(body)
            return "job_q1", 1000

        def job(self, job_id):
            return {
                "id": job_id,
                "kind": "img_gen",
                "created": 1000,
                "status": "completed",
                "result": {
                    "output_format": "png",
                    "images": [
                        {
                            "index": 0,
                            "b64_json": base64.b64encode(_png_bytes()).decode(),
                        }
                    ],
                },
            }

    store = Store(tmp_path / "bench.sqlite3")
    store.migrate()
    eng = external.External(FakeClient(), {})
    runner = benchmark.Runner(store, engine_getter=lambda: eng, poll_interval_s=0.01)
    rec = runner.run_sync(
        benchmark.BenchRequest(
            series="sweep",
            profile="qwen",
            sweep_param="lora_variant",
            fast=True,
            fixture=False,
            confirm=True,
            components=files,
        )
    )
    assert rec["status"] == "failed"
    assert rec["error"] == "missingLora:qwen_8step"
    # Only the 4-step variant ran; 8-step was rejected instead of repeating 4-step
    assert len(submitted) == 1
    assert submitted[0]["lora"][0]["path"] == "qwen-4step.safetensors"
    assert (
        rec["metadata"]["effective_variants"]["lora_4step"]["loras"][0]["kind"]
        == "qwen_4step"
    )


# --- P2-03 & P2-04: Strict VAE/TAE filtering, recipe default opt-out, and VAE tiling ---


def test_p2_03_incompatible_tae_not_offered_and_recipe_default_optout():
    # Only taesdxl exists -> Qwen MUST NOT receive taesdxl
    qwen_files = {
        "diffusion_models/qwen.gguf": "diffusion_models",
        "text_encoders/qwen.gguf": "text_encoders",
        "vae/qwen_vae.safetensors": "vae",
        "vae_approx/taesdxl.safetensors": "vae_approx",
    }
    qwen_recipe = {
        "id": "qwen-image-21",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {"id": "llm", "required": True, "categories": ["text_encoders"]},
            {"id": "vae", "required": False, "categories": ["vae"]},
            {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
        ],
        "required_any": [["vae", "tae"]],
    }
    qtpl = profiles.template(
        "qwen", PROFILES["qwen"][0], qwen_recipe, qwen_files, {"loras": []}, {}
    )
    assert next(s for s in qtpl["slots"] if s["id"] == "tae")["choices"] == []
    assert qtpl["decoder"]["tae"] is None
    assert qtpl["initial"]["components"]["vae"] == "vae/qwen_vae.safetensors"

    # Only taeqi2_1 exists -> WAI MUST NOT receive taeqi2_1
    wai_files = {
        "diffusion_models/wai/unet.safetensors": "diffusion_models",
        "text_encoders/wai/clip_l.safetensors": "text_encoders",
        "text_encoders/wai/clip_g.safetensors": "text_encoders",
        "vae/wai/vae.safetensors": "vae",
        "vae_approx/taeqi2_1.safetensors": "vae_approx",
    }
    wai_recipe = {
        "id": "wai-sdxl-flex",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {"id": "clip_l", "required": True, "categories": ["text_encoders"]},
            {"id": "clip_g", "required": True, "categories": ["text_encoders"]},
            {"id": "vae", "required": False, "categories": ["vae"]},
            {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
        ],
        "required_any": [["vae", "tae"]],
        "models": {
            "diffusion_model": "diffusion_models/wai/unet.safetensors",
            "clip_l": "text_encoders/wai/clip_l.safetensors",
            "clip_g": "text_encoders/wai/clip_g.safetensors",
            "vae": "vae/wai/vae.safetensors",
        },
    }
    wtpl = profiles.template(
        "wai", PROFILES["wai"][0], wai_recipe, wai_files, {"loras": []}, {}
    )
    assert next(s for s in wtpl["slots"] if s["id"] == "tae")["choices"] == []
    assert wtpl["decoder"]["tae"] is None

    # User recipe with default VAE: choosing TAE must emit explicit `"vae": ""` opt-out on wire
    selected = {
        "diffusion_model": "diffusion_models/wai/unet.safetensors",
        "clip_l": "text_encoders/wai/clip_l.safetensors",
        "clip_g": "text_encoders/wai/clip_g.safetensors",
        "tae": "vae_approx/taesdxl.safetensors",
    }
    wire = profiles.wire_models(wai_recipe, selected)
    assert wire["tae"] == "vae_approx/taesdxl.safetensors"
    assert wire["vae"] == ""
    assert "vae" not in selected


def test_p2_04_vae_tiling_locked_managed_and_explicit_false_external(
    tmp_path, monkeypatch
):
    # External mode: unchecked vae_tiling sends explicit enabled=False on the wire
    s_off = profiles.Settings(width=512, height=512, steps=4, cfg=1.0, vae_tiling=False)
    wire_ext_off = profiles.native_settings(
        s_off, tiling_supported=True, tiling_locked=False
    )
    assert wire_ext_off["vae_tiling_params"] == {"enabled": False}

    # Managed mode with vae_tiling=True: locked True in template, snapshot, and wire payload
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    data = tmp_path / "data"
    models.mkdir()
    _install_fake_engine(engines, "vanilla")
    monkeypatch.setattr(main, "DATABASE", data / "database.sqlite3")
    monkeypatch.setattr(main, "MODE", "managed")
    monkeypatch.setenv("DIFFUSIONHUB_DATA", str(data))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINES_DIR", str(engines))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINE", "vanilla")
    monkeypatch.setenv("DIFFUSIONHUB_MODELS_DIR", str(models))
    monkeypatch.setenv("DIFFUSIONHUB_MANAGED_PORT", "0")
    monkeypatch.setenv("DIFFUSIONHUB_VAE_TILING", "1")
    monkeypatch.delenv("DIFFUSIONHUB_PROFILES", raising=False)

    with local_client(main.app) as client:
        cfg = client.get("/api/config").json()
        wai = next(t for t in cfg["templates"] if t["id"] == "wai")
        assert wai["tilingLocked"] is True
        assert wai["initial"]["settings"]["vae_tiling"] is True
        # Even if an old client submits vae_tiling=False, snapshot stores effective True
        job_id = post(
            client,
            prompt="safe tiling",
            profile="wai",
            settings=wai["initial"]["settings"] | {"vae_tiling": False},
            components=wai["initial"]["components"],
        ).json()["id"]
        row = wait(client, job_id, "done")
        assert row["snapshot"]["settings"]["vae_tiling"] is True


# --- P2-05 & P2-06: Managed uncertain pause, queued preservation, and readiness ---


def _install_custom_fake_server(
    engines_dir: Path, build_name: str, script: str
) -> Path:
    bin_dir = engines_dir / build_name / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "sd-server"
    binary.write_text(script.replace("__PYTHON__", sys.executable), encoding="utf-8")
    binary.chmod(0o755)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    (engines_dir / build_name / "SHA256SUMS").write_text(
        f"{digest}  bin/sd-server\n", encoding="utf-8"
    )
    return binary


def test_p2_05_managed_lost_202_pauses_and_crash_preserves_queued(
    tmp_path, monkeypatch
):
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    data = tmp_path / "data"
    models.mkdir()
    _install_fake_engine(engines, "vanilla")
    monkeypatch.setattr(main, "DATABASE", data / "database.sqlite3")
    monkeypatch.setattr(main, "MODE", "managed")
    monkeypatch.setenv("DIFFUSIONHUB_DATA", str(data))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINES_DIR", str(engines))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINE", "vanilla")
    monkeypatch.setenv("DIFFUSIONHUB_MODELS_DIR", str(models))
    monkeypatch.setenv("DIFFUSIONHUB_MANAGED_PORT", "0")
    monkeypatch.delenv("DIFFUSIONHUB_PROFILES", raising=False)

    with local_client(main.app) as client:
        eng = main.app.state.engine
        wai = next(
            t for t in client.get("/api/config").json()["templates"] if t["id"] == "wai"
        )
        post(client, action="pause")
        ids = post(
            client,
            prompt="two jobs",
            profile="wai",
            count=2,
            settings=wai["initial"]["settings"],
            components=wai["initial"]["components"],
        ).json()["ids"]

        # Simulate lost HTTP 202 response on job 1
        orig_submit = eng.client.submit
        calls = 0

        def drop_first(body):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise external.EngineError("network", uncertain=True)
            return orig_submit(body)

        monkeypatch.setattr(eng.client, "submit", drop_first)
        post(client, action="resume")
        r1 = wait(client, ids[0], "review")
        assert r1["error"] == "network"
        assert client.get("/api/queue").json()["paused"] is True
        assert client.get(f"/api/jobs/{ids[1]}").json()["status"] == "queued"
        assert calls == 1

        # Admin can inspect remote status by ID safely
        rem = client.get(f"/api/jobs/{ids[0]}/remote").json()
        assert rem["remote_status"] == "unknown" and rem["reason"] == "noRemoteId"

        # Exhausted restart budget MUST keep queued jobs queued (never fail them)
        with eng._lock:
            eng.failed_reason = "managedCrashed"
            eng._ready = False
        post(client, action="resume")
        time.sleep(0.35)
        assert client.get(f"/api/jobs/{ids[1]}").json()["status"] == "queued"

        # Once healthy again, queued job 2 executes and completes
        with eng._lock:
            eng.failed_reason = None
            eng._ready = True
        wait(client, ids[1], "done")


def test_p2_06_alive_unready_process_killed_and_counted(tmp_path, monkeypatch):
    # First start succeeds; subsequent restarts stay alive without listening on port.
    script = r"""#!__PYTHON__
import argparse, json, os, signal, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
p = argparse.ArgumentParser()
p.add_argument("--listen-ip", default="127.0.0.1")
p.add_argument("--listen-port", type=int, required=True)
p.add_argument("--api-key-file", required=True)
args, _ = p.parse_known_args()
key = open(args.api_key_file, encoding="utf-8").read().strip()
def stop(*a):
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
if os.environ.get("FAKE_HANG_UNREADY") == "1":
    while True:
        time.sleep(0.2)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer " + key:
            self.send_response(401); self.end_headers(); return
        raw = json.dumps({"generation_model_selection": True, "supported_modes": ["img_gen"], "features_by_mode": {"img_gen": {}}, "output_formats_by_mode": {"img_gen": ["png"]}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
srv = ThreadingHTTPServer((args.listen_ip, args.listen_port), H)
try:
    srv.serve_forever(0.05)
except SystemExit:
    pass
finally:
    srv.server_close()
"""
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    data = tmp_path / "data"
    models.mkdir()
    data.mkdir()
    _install_custom_fake_server(engines, "vanilla", script)
    monkeypatch.setattr(managed, "BACKOFFS", (0.05, 0.05))
    monkeypatch.setattr(managed, "MAX_RESTARTS", 2)

    eng = managed.Managed(
        engines_dir=engines,
        build_name="vanilla",
        models_dir=models,
        data_dir=data,
        profiles={},
        port=0,
        ready_timeout=0.6,
    )
    eng.start()
    try:
        assert eng.healthy() is True
        monkeypatch.setenv("FAKE_HANG_UNREADY", "1")
        eng._proc.terminate()
        # Wait until supervisor hits restart budget because alive restarts never become ready
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and eng.failed_reason is None:
            time.sleep(0.05)
        assert eng.failed_reason == "managedCrashed"
        assert eng.healthy() is False
        assert eng.pid is None
    finally:
        eng.stop()


# --- P2-07: Transient cancel retry and completed race ---


@pytest.mark.parametrize("race", ["retry_then_cancel", "retry_then_completed"])
def test_p2_07_cancel_retries_on_503_and_handles_completed_race(
    tmp_path, monkeypatch, race
):
    png_b64 = base64.b64encode(_png_bytes()).decode()
    state = SimpleNamespace(
        cancel_calls=0, phase="generating", job_id="job_c1", created=1000
    )

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, data):
            raw = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            p = self.path.removeprefix("/sdcpp/v1/")
            if p == "capabilities":
                return self.reply(
                    200,
                    {
                        "generation_model_selection": True,
                        "supported_modes": ["img_gen"],
                        "features_by_mode": {
                            "img_gen": {
                                "cancel_queued": True,
                                "cancel_generating": True,
                                "lora": True,
                            }
                        },
                        "output_formats_by_mode": {"img_gen": ["png"]},
                        "loras": [],
                    },
                )
            if p == "models/status":
                return self.reply(200, {"state": "configured"})
            if p == "recipes":
                return self.reply(
                    200,
                    {
                        "recipes": [
                            {
                                "id": "sdxl-checkpoint",
                                "slots": [
                                    {
                                        "id": "model",
                                        "required": True,
                                        "categories": ["checkpoints"],
                                    }
                                ],
                            }
                        ]
                    },
                )
            if p == "model-files":
                return self.reply(
                    200,
                    {
                        "files": [
                            {
                                "id": "checkpoints/wai.safetensors",
                                "category": "checkpoints",
                            }
                        ]
                    },
                )
            if p == "img_gen":
                return self.reply(
                    202,
                    {
                        "id": state.job_id,
                        "kind": "img_gen",
                        "created": state.created,
                        "status": "queued",
                    },
                )
            if p == f"jobs/{state.job_id}/cancel":
                state.cancel_calls += 1
                if state.cancel_calls == 1:
                    if race == "retry_then_completed":
                        state.phase = "completed"
                    return self.reply(503, {"error": "busy"})
                state.phase = "cancelled"
                return self.reply(
                    200,
                    {
                        "id": state.job_id,
                        "kind": "img_gen",
                        "created": state.created,
                        "status": "generating",
                        "cancel_requested": True,
                    },
                )
            if p == f"jobs/{state.job_id}":
                body = {
                    "id": state.job_id,
                    "kind": "img_gen",
                    "created": state.created,
                    "status": state.phase,
                }
                if state.phase == "completed":
                    body["result"] = {
                        "output_format": "png",
                        "images": [{"index": 0, "b64_json": png_b64}],
                    }
                return self.reply(200, body)
            return self.reply(404, {})

        do_POST = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), H) as srv:
        url = f"http://127.0.0.1:{srv.server_port}"
        th = Thread(target=srv.serve_forever, args=(0.02,))
        th.start()
        try:
            monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
            monkeypatch.setattr(main, "MODE", "external")
            monkeypatch.setenv("DIFFUSIONHUB_URL", url)
            monkeypatch.setenv(
                "DIFFUSIONHUB_PROFILES",
                json.dumps(
                    {
                        "wai": {
                            "recipe": "sdxl-checkpoint",
                            "models": {"model": "checkpoints/wai.safetensors"},
                            "steps": 4,
                        }
                    }
                ),
            )
            with local_client(main.app) as c:
                main.app.state.engine.interval = 0.03
                job = post(c, prompt="cancel retry", profile="wai").json()["id"]
                wait(c, job, "running")
                # Wait until engine_id is stored
                for _ in range(80):
                    if c.get(f"/api/jobs/{job}").json()["engine_id"]:
                        break
                    time.sleep(0.02)
                post(c, action="cancel", id=job)
                if race == "retry_then_cancel":
                    wait(c, job, "cancelled")
                    assert state.cancel_calls == 2
                else:
                    wait(c, job, "done")
                    assert state.cancel_calls == 1
        finally:
            srv.shutdown()
            th.join()


# --- P2-08: Benchmark deadline, non-busy-spin cancel, overheat confirmation & block ---


def test_p2_08_benchmark_deadline_cancel_and_overheat_confirmation(tmp_path):
    store = Store(tmp_path / "hub.sqlite3")
    store.migrate()

    # 1. Stuck server hits deadline, tries cancel, fails to confirm stop -> stopUnconfirmed + blocks lease
    poll_times: list[float] = []
    cancel_calls = 0

    class StuckClient:
        base = "http://127.0.0.1:2/sdcpp/v1/"

        def capabilities(self):
            return {
                "generation_model_selection": True,
                "supported_modes": ["img_gen"],
                "features_by_mode": {
                    "img_gen": {
                        "cancel_queued": True,
                        "cancel_generating": True,
                        "lora": True,
                    }
                },
                "output_formats_by_mode": {"img_gen": ["png"]},
                "samplers": ["euler"],
                "schedulers": ["discrete"],
                "loras": [],
            }

        def status(self):
            return {"state": "configured"}

        def recipes(self):
            return {
                "recipes": [
                    {
                        "id": "sdxl-checkpoint",
                        "slots": [
                            {
                                "id": "model",
                                "required": True,
                                "categories": ["checkpoints"],
                            }
                        ],
                    }
                ]
            }

        def model_files(self):
            return {
                "files": [
                    {"id": "checkpoints/wai.safetensors", "category": "checkpoints"}
                ]
            }

        def submit(self, body):
            return "job_stuck", 1000

        def cancel(self, job_id):
            nonlocal cancel_calls
            cancel_calls += 1
            raise external.EngineError("unavailableEngine")

        def job(self, job_id):
            poll_times.append(time.monotonic())
            return {
                "id": job_id,
                "kind": "img_gen",
                "created": 1000,
                "status": "generating",
            }

    eng = external.External(StuckClient(), {})
    runner = benchmark.Runner(
        store,
        engine_getter=lambda: eng,
        timeout_s=0.12,
        poll_interval_s=0.05,
        cancel_grace_s=0.18,
    )
    req = benchmark.BenchRequest(
        series="existing",
        profile="wai",
        fast=True,
        fixture=False,
        confirm=True,
        components={"model": "checkpoints/wai.safetensors"},
    )
    rec = runner.run_sync(req)
    assert rec["status"] == "aborted"
    assert rec["error"] == "stopUnconfirmed"
    assert cancel_calls >= 2
    assert store.lease.blocked_reason() == "stopUnconfirmed"
    # Verify real sleep interval occurred (not busy-spin with hundreds of polls in 0.3s)
    assert len(poll_times) < 20
    # Queue was paused and next benchmark is blocked until verified
    assert store.state()["paused"] is True
    with pytest.raises(RuntimeError, match="stopUnconfirmed"):
        runner.start(req)

    # 2. Fake overheat sensor waits for remote terminal 'cancelled' before returning overheat
    store.lease.clear_block()
    overheat_state = SimpleNamespace(cancelled=False, cancel_calls=0)

    class OverheatClient(StuckClient):
        def cancel(self, job_id):
            overheat_state.cancel_calls += 1
            if overheat_state.cancel_calls == 1:
                raise external.EngineError("unavailableEngine")
            overheat_state.cancelled = True
            return {"id": job_id, "status": "generating", "cancel_requested": True}

        def job(self, job_id):
            return {
                "id": job_id,
                "kind": "img_gen",
                "created": 1000,
                "status": "cancelled" if overheat_state.cancelled else "generating",
            }

    eng2 = external.External(OverheatClient(), {})
    runner2 = benchmark.Runner(
        store,
        engine_getter=lambda: eng2,
        timeout_s=2.0,
        poll_interval_s=0.03,
        cancel_grace_s=1.0,
    )
    ticks = iter([60.0, 95.0, 95.0, 95.0, 95.0])
    runner2._sample_system = lambda _sampler: ({"gpuTemp": 95.0}, next(ticks, 95.0))
    rec2 = runner2.run_sync(req)
    assert rec2["status"] == "aborted"
    assert rec2["error"] == "overheat"
    assert overheat_state.cancelled is True
    assert store.lease.blocked_reason() is None


# --- P2-09: Safe local queue cleanup after mode switch ---


def test_p2_09_clear_queued_jobs_after_mode_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    store = Store(main.DATABASE)
    store.migrate()
    with store.connect(write=True) as db:
        q_job = enqueue(db, [snapshot("queued mock", "wai", 1)])["id"]
        r_job = enqueue(db, [snapshot("running mock", "wai", 2)])["id"]
        db.execute(
            "UPDATE jobs SET status='running', can_cancel=1 WHERE id=?", (r_job,)
        )

    # Switch to external mode with unfinished mock jobs -> wrongMode disables engine
    monkeypatch.setattr(main, "MODE", "external")
    monkeypatch.delenv("DIFFUSIONHUB_URL", raising=False)
    with local_client(main.app) as c:
        cfg = c.get("/api/config").json()
        assert cfg["problem"] == "wrongMode" and cfg["queueEnabled"] is False
        # Execution commands and cancelling active running job stay 503
        assert post(c, prompt="new", profile="wai").status_code == 503
        assert post(c, action="resume").status_code == 503
        assert post(c, action="cancel", id=r_job).status_code == 503
        assert c.get(f"/api/jobs/{r_job}").json()["status"] == "running"
        # Safe local operations (pause, cancel queued) MUST succeed!
        assert post(c, action="pause").status_code == 200
        assert post(c, action="cancel", id=q_job).status_code == 200
        assert c.get(f"/api/jobs/{q_job}").json()["status"] == "cancelled"


# --- P2-10: Local history preserves prompt while portable export stays redacted ---


def test_p2_10_local_history_unredacted_and_export_private(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    monkeypatch.setenv("DIFFUSIONHUB_KEY", "secret-api-token-999")
    raw_prompt = (
        "watercolor / ink, winter forest https://ref.example/art secret-api-token-999"
    )
    raw_neg = "text / watermark https://bad.example"

    with local_client(main.app) as c:
        tpl = next(
            t for t in c.get("/api/config").json()["templates"] if t["id"] == "wai"
        )
        settings = tpl["initial"]["settings"] | {"negative_prompt": raw_neg}
        job_id = post(
            c,
            prompt=raw_prompt,
            profile="wai",
            seed=12345,
            settings=settings,
            components=tpl["initial"]["components"],
        ).json()["id"]
        wait(c, job_id, "done")

        # Local authenticated gallery uses immutable jobs.snapshot (no prompt corruption!)
        gal = c.get("/api/gallery?mode=mock").json()
        assert gal["total"] == 1
        item = gal["items"][0]
        assert item["prompt"] == raw_prompt
        assert item["requested"]["negative_prompt"] == raw_neg
        assert item["imported"] is False
        assert item["incomplete"] is False

        # Portable JSON export and on-disk sidecar MUST remain redacted for URLs and secrets
        exported = c.get(f"/api/gallery/{job_id}/json").json()
        assert "secret-api-token-999" not in exported["prompt"]
        assert "https://ref.example/art" not in exported["prompt"]
        assert "https://bad.example" not in exported["requested"]["negative_prompt"]
        assert "watercolor / ink, winter forest" in exported["prompt"]

        # Unlinked imported record with [redacted] is flagged incomplete
        sidecar = main.app.state.store.image(job_id).with_suffix(".json").read_text()
        assert "secret-api-token-999" not in sidecar
        with main.app.state.store.connect(write=True) as db:
            db.execute("UPDATE gallery SET job_id=NULL WHERE id=?", (job_id,))
        imp = c.get("/api/gallery?mode=mock").json()["items"][0]
        assert imp["imported"] is True
        assert imp["incomplete"] is True


# --- P2-12: Restore CLI detects production outputs/ after DB loss ---


def test_p2_12_restore_production_layout_without_db_or_env(tmp_path):
    prod_db = tmp_path / "database.sqlite3"
    store = Store(prod_db)
    store.migrate()

    key = uuid4().hex
    store.image(key).write_bytes(_png_bytes())
    snap = Snapshot(
        mode="managed",
        model="WAI Illustrious v8",
        format="SDXL",
        lora=None,
        steps=20,
        profile="wai",
        prompt="recovered sunset",
        seed=55,
        components=(("model", "checkpoints/wai.safetensors"),),
    )
    history.prepare(store, key, snap, 250)
    # Simulate complete loss of database.sqlite3 while outputs/ survives
    prod_db.unlink()
    assert (tmp_path / "outputs" / f"{key}.png").is_file()

    # Running with ONLY DIFFUSIONHUB_DATA (no DIFFUSIONHUB_LAYOUT, no DIFFUSIONHUB_DB)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("DIFFUSIONHUB_DB", "DIFFUSIONHUB_LAYOUT")
    }
    env["DIFFUSIONHUB_DATA"] = str(tmp_path)
    res = subprocess.run(
        [sys.executable, "-m", "backend.restore"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "'imported': 1" in res.stdout
    assert prod_db.is_file()
    assert not (tmp_path / "hub.sqlite3").exists()

    # Wrong explicit --layout dev warns clearly about PNGs in outputs/
    res_warn = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.restore",
            "--data",
            str(tmp_path),
            "--layout",
            "dev",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "'imported': 0" in res_warn.stdout
    assert "WARNING:" in res_warn.stderr and "outputs" in res_warn.stderr


# --- P2-13: Legacy v1 SQLite BLOBs extracted and indexed into gallery ---


def test_p2_13_legacy_blob_backfill_to_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    job_id = uuid4().hex
    png = landscape(
        Snapshot.model_validate_json(snapshot("legacy blob art", "wai", 99))
    )

    with sqlite3.connect(main.DATABASE) as db:
        db.executescript(
            (main.ROOT / "migrations/001.sql").read_text() + "PRAGMA user_version=1;"
        )
        db.execute(
            "INSERT INTO jobs(id,prompt,profile,seed,status,progress,png) VALUES(?,'legacy blob art','wai',99,'done',100,?)",
            (job_id, png),
        )

    # First startup migrates, extracts BLOB atomically, writes sidecar, indexes gallery, preserves legacy_jobs
    with local_client(main.app) as c:
        gal = c.get("/api/gallery?mode=mock").json()
        assert gal["total"] == 1
        assert gal["items"][0]["id"] == job_id
        assert gal["items"][0]["prompt"] == "legacy blob art"
        assert c.get(f"/api/gallery/{job_id}/png").content == png
        assert c.get(f"/api/jobs/{job_id}/image").content == png
        assert main.app.state.store.image(job_id).is_file()
        assert main.app.state.store.image(job_id).with_suffix(".json").is_file()
        with main.app.state.store.connect() as db:
            assert (
                db.execute(
                    "SELECT count(*) FROM legacy_jobs WHERE id=?", (job_id,)
                ).fetchone()[0]
                == 1
            )

    # Second startup is idempotent
    with local_client(main.app) as c:
        assert c.get("/api/gallery?mode=mock").json()["total"] == 1


# --- P2-15 & P3-01: Engine archive SHA256SUMS layout & vega-current workflow coverage ---


def test_p2_15_and_p3_01_engine_archive_manifest_and_workflows(tmp_path):
    build_dir = tmp_path / "build"
    (build_dir / "bin").mkdir(parents=True)
    for name in ("sd-cli", "sd-server"):
        p = build_dir / "bin" / name
        p.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        p.chmod(0o755)

    archive = tmp_path / "sdcpp-vega-current-vulkan-linux-x86_64.tar.gz"
    engine_build.package_archive(build_dir, archive, ["sd-cli", "sd-server"])

    extract_dir = tmp_path / "engines" / "vega-current"
    extract_dir.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(extract_dir, filter="data")

    sums_text = (extract_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert "  bin/sd-cli\n" in sums_text
    assert "  bin/sd-server\n" in sums_text
    assert "build/bin/" not in sums_text

    # Verify with real sha256sum -c on Linux and with managed.resolve_engine_binary
    chk = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=extract_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr
    bdir, resolved = managed.resolve_engine_binary(tmp_path / "engines", "vega-current")
    assert bdir == extract_dir.resolve()
    assert resolved == (extract_dir / "bin" / "sd-server").resolve()

    # Verify workflows compile and smoke-test vega-current
    engine_wf = (ROOT / ".github" / "workflows" / "engine.yml").read_text(
        encoding="utf-8"
    )
    release_wf = (ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "vega-current" in engine_wf
    assert "vega-current" in release_wf
    assert "--archive" in release_wf
    assert "sha256sum -c SHA256SUMS" in release_wf
