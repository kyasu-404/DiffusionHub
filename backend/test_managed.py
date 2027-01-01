"""Tests for Stage 09 managed sd-server lifecycle, verification, and static serving."""

import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from tests.local import local_client

from . import main, managed
from .test_api import post, wait

FAKE_SERVER = r"""#!__PYTHON__
import argparse, base64, io, json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--listen-ip", default="127.0.0.1")
parser.add_argument("--listen-port", type=int, required=True)
parser.add_argument("--api-key-file", required=True)
parser.add_argument("--model-dir", required=True)
args, _ = parser.parse_known_args()

key = open(args.api_key_file, encoding="utf-8").read().strip()
if os.environ.get("FAKE_CRASH_IMMEDIATELY") == "1":
    sys.exit(17)

buf = io.BytesIO()
Image.new("RGB", (256, 256), (40, 120, 90)).save(buf, "PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
job_id = "job_managed_01"
created = 1775401200000

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer " + key:
            return self.reply(401, {"error": "unauthorized"})
        p = self.path.removeprefix("/sdcpp/v1/")
        if p == "capabilities":
            return self.reply(200, {
                "generation_model_selection": True,
                "supported_modes": ["img_gen"],
                "features_by_mode": {"img_gen": {"cancel_queued": True, "cancel_generating": True, "lora": True}},
                "output_formats_by_mode": {"img_gen": ["png"]},
                "loras": [],
                "samplers": ["euler"],
                "schedulers": ["discrete"],
            })
        if p == "models/status":
            return self.reply(200, {"state": "configured", "revision": 1})
        if p == "recipes":
            return self.reply(200, {"recipes": [{
                "id": "wai-sdxl",
                "slots": [
                    {"id": "diffusion_model", "required": True, "categories": ["diffusion_models"]},
                    {"id": "clip_l", "required": True, "categories": ["text_encoders"]},
                    {"id": "clip_g", "required": True, "categories": ["text_encoders"]},
                    {"id": "vae", "required": True, "categories": ["vae"]},
                ],
                "models": {
                    "diffusion_model": "diffusion_models/wai/unet.safetensors",
                    "clip_l": "text_encoders/wai/clip_l.safetensors",
                    "clip_g": "text_encoders/wai/clip_g.safetensors",
                    "vae": "vae/wai/vae.safetensors",
                },
            }], "errors": []})
        if p == "model-files":
            return self.reply(200, {"files": [
                {"id": "diffusion_models/wai/unet.safetensors", "category": "diffusion_models"},
                {"id": "text_encoders/wai/clip_l.safetensors", "category": "text_encoders"},
                {"id": "text_encoders/wai/clip_g.safetensors", "category": "text_encoders"},
                {"id": "vae/wai/vae.safetensors", "category": "vae"},
            ], "errors": []})
        if p == "img_gen":
            return self.reply(202, {"id": job_id, "kind": "img_gen", "created": created, "status": "queued"})
        if p == "jobs/" + job_id:
            return self.reply(200, {
                "id": job_id, "kind": "img_gen", "created": created, "status": "completed",
                "started": 1000, "completed": 1450,
                "result": {"output_format": "png", "images": [{"index": 0, "b64_json": b64}]},
            })
        return self.reply(404, {})
    do_POST = do_GET

srv = ThreadingHTTPServer((args.listen_ip, args.listen_port), H)
def stop(*a):
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
try:
    srv.serve_forever(0.05)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    srv.server_close()
"""


def _install_fake_engine(engines_dir: Path, build_name: str = "vanilla") -> Path:
    bin_dir = engines_dir / build_name / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "sd-server"
    binary.write_text(
        FAKE_SERVER.replace("__PYTHON__", sys.executable), encoding="utf-8"
    )
    binary.chmod(0o755)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    (engines_dir / build_name / "SHA256SUMS").write_text(
        f"{digest}  bin/sd-server\n", encoding="utf-8"
    )
    return binary


def test_tiles_isolated_to_verified_build(tmp_path, monkeypatch):
    engines = tmp_path / "engines"
    _install_fake_engine(engines, "vega-tiles")
    for option in ("DH_LAB_LARGE_Q", "DH_LAB_Z3840", "DH_LAB_TRACE_Q"):
        monkeypatch.setenv(option, "1")
    engine = managed.Managed(
        engines_dir=engines,
        build_name="vega-tiles",
        models_dir=tmp_path,
        data_dir=tmp_path,
        profiles={},
    )
    assert not any(k.startswith("DH_LAB_") for k in engine._build_env())
    engine.build_digest = (
        "afebd956ed3e1e936eb67cee5202310a131f887e442c7f5f1a1145f3fcca2a68"
    )
    env = engine._build_env()
    assert env["DH_LAB_LARGE_Q"] == env["DH_LAB_Z3840"] == "1"
    assert "DH_LAB_TRACE_Q" not in env
    engine.build_name = "vega-current"
    assert not any(k.startswith("DH_LAB_") for k in engine._build_env())


def test_resolve_engine_binary_verification(tmp_path):
    engines = tmp_path / "engines"
    binary = _install_fake_engine(engines, "vanilla")
    bdir, resolved = managed.resolve_engine_binary(engines, "vanilla")
    assert bdir == (engines / "vanilla").resolve()
    assert resolved == binary.resolve()

    # Reject path traversal and symlinks
    with pytest.raises(ValueError):
        managed.resolve_engine_binary(engines, "../etc")

    bad_dir = engines / "sym" / "bin"
    bad_dir.mkdir(parents=True)
    (bad_dir / "sd-server").symlink_to(binary)
    with pytest.raises(ValueError, match="symlink"):
        managed.resolve_engine_binary(engines, "sym")

    # Reject tampered binary failing SHA256SUMS
    binary.write_text(binary.read_text() + "\n# tampered\n")
    with pytest.raises(ValueError, match="SHA256"):
        managed.resolve_engine_binary(engines, "vanilla")


def test_managed_lifecycle_generation_and_static_spa(tmp_path, monkeypatch):
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    data = tmp_path / "data"
    static = tmp_path / "frontend"
    models.mkdir()
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html><body>DH-SPA</body></html>")
    (static / "assets" / "app.js").write_text("console.log('ok');")
    _install_fake_engine(engines, "vanilla")

    monkeypatch.setattr(main, "DATABASE", data / "database.sqlite3")
    monkeypatch.setattr(main, "MODE", "managed")
    monkeypatch.setenv("DIFFUSIONHUB_DATA", str(data))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINES_DIR", str(engines))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINE", "vanilla")
    monkeypatch.setenv("DIFFUSIONHUB_MODELS_DIR", str(models))
    monkeypatch.setenv("DIFFUSIONHUB_MANAGED_PORT", "0")
    monkeypatch.setenv("DIFFUSIONHUB_STATIC", str(static))
    monkeypatch.delenv("DIFFUSIONHUB_PROFILES", raising=False)

    with local_client(main.app) as client:
        eng = main.app.state.engine
        assert isinstance(eng, managed.Managed) and eng.healthy()
        # Key file must be 0600 and never leaked
        mode_bits = stat.S_IMODE(eng._key_file.stat().st_mode)
        assert mode_bits == 0o600
        cfg = client.get("/api/config").json()
        assert cfg["mode"] == "managed" and cfg["available"]
        assert eng._key not in json.dumps(cfg)

        # Split SDXL recipe wai-sdxl is auto-selected and prefilled
        wai = next(t for t in cfg["templates"] if t["id"] == "wai")
        assert wai["recipe"] == "wai-sdxl"
        assert (
            wai["initial"]["components"]["clip_l"]
            == "text_encoders/wai/clip_l.safetensors"
        )

        # Generate image in managed mode and confirm gallery indexing
        job = post(
            client,
            prompt="forest sunrise",
            profile="wai",
            settings=wai["initial"]["settings"],
            components=wai["initial"]["components"],
        ).json()["id"]
        wait(client, job, "done")
        gal = client.get("/api/gallery?mode=managed").json()
        assert gal["total"] == 1
        assert (data / "outputs" / f"{job}.png").is_file()

        # Static frontend served from same origin; /api/* never falls back to HTML
        assert "DH-SPA" in client.get("/").text
        assert "console.log" in client.get("/assets/app.js").text
        assert client.get("/api/does-not-exist").status_code == 404

        key_file = eng._key_file
        pid = eng._proc.pid

    # Graceful shutdown cleans up child process and secret key file
    assert not key_file.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_managed_bounded_restarts(tmp_path, monkeypatch):
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    data = tmp_path / "data"
    models.mkdir()
    data.mkdir()
    _install_fake_engine(engines, "vanilla")
    monkeypatch.setattr(managed, "BACKOFFS", (0.05, 0.05, 0.05))
    monkeypatch.setattr(managed, "MAX_RESTARTS", 2)

    eng = managed.Managed(
        engines_dir=engines,
        build_name="vanilla",
        models_dir=models,
        data_dir=data,
        profiles={},
        port=0,
        ready_timeout=5.0,
    )
    eng.start()
    try:
        # Force subsequent spawns to crash immediately
        monkeypatch.setenv("FAKE_CRASH_IMMEDIATELY", "1")
        eng._proc.terminate()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and eng.failed_reason is None:
            time.sleep(0.1)
        assert eng.failed_reason == "managedCrashed"
    finally:
        eng.stop()
