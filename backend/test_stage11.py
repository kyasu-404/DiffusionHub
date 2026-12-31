"""Stage 11 tests: decoder selection (VAE/TAE/Auto), DMD2 profiles, extra model dirs,
deep memory diagnostics (/proc PSI, smaps_rollup, stat, io), and benchmark comparison."""

from pathlib import Path

from fastapi.testclient import TestClient

from tests.local import local_client

from . import auth, benchmark, external, main, managed, monitor, profiles
from .engine import PROFILES
from .store import Store
from .test_managed import _install_fake_engine


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_decoder_selection_and_family_filtering():
    files = {
        "diffusion_models/wai/unet.safetensors": "diffusion_models",
        "text_encoders/wai/clip_l.safetensors": "text_encoders",
        "text_encoders/wai/clip_g.safetensors": "text_encoders",
        "vae/wai/vae.safetensors": "vae",
        "vae/qwen_image_vae.safetensors": "vae",
        "vae_approx/taesdxl.safetensors": "vae_approx",
        "vae_approx/taeqi2_1.safetensors": "vae_approx",
        "diffusion_models/qwen-image-2.1.gguf": "diffusion_models",
        "text_encoders/Qwen3VL.gguf": "text_encoders",
        "text_encoders/mmproj-Qwen3VL.gguf": "text_encoders",
    }
    caps = {
        "samplers": ["euler", "euler_a", "lcm"],
        "schedulers": ["discrete", "sgm_uniform"],
        "loras": [
            {"path": "sdxl_lightning_8step_lora.safetensors"},
            {"path": "dmd2_sdxl_4step_lora_fp16.safetensors"},
        ],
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
        },
        "defaults": {"width": 1024, "height": 1024, "steps": 24, "cfg_scale": 5},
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
            {"id": "llm_vision", "required": False, "categories": ["text_encoders"]},
            {"id": "vae", "required": False, "categories": ["vae"]},
            {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
        ],
        "required_any": [["vae", "tae"]],
        "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 1},
    }

    wai_tpl = profiles.template("wai", PROFILES["wai"][0], wai_recipe, files, caps, {})
    assert wai_tpl["decoder"]["default"] == "auto"
    assert wai_tpl["decoder"]["vae"] == "vae/wai/vae.safetensors"
    assert wai_tpl["decoder"]["tae"] == "vae_approx/taesdxl.safetensors"
    # Default preserves Full VAE
    assert wai_tpl["initial"]["components"]["vae"] == "vae/wai/vae.safetensors"
    assert "tae" not in wai_tpl["initial"]["components"]
    # TAE slot must NOT offer Qwen's taeqi2_1 for SDXL
    wai_tae_slot = next(s for s in wai_tpl["slots"] if s["id"] == "tae")
    assert wai_tae_slot["choices"] == ["vae_approx/taesdxl.safetensors"]
    assert wai_tae_slot["required"] is False

    # Switching from Full VAE to TAE validates cleanly for final decoding
    tae_models = {
        "diffusion_model": "diffusion_models/wai/unet.safetensors",
        "clip_l": "text_encoders/wai/clip_l.safetensors",
        "clip_g": "text_encoders/wai/clip_g.safetensors",
        "tae": "vae_approx/taesdxl.safetensors",
    }
    settings = profiles.Settings(**wai_tpl["initial"]["settings"])
    profiles.validate(wai_tpl, settings, tae_models, ())
    # check_profile accepts tae replacing default vae when required_any includes both
    sel = external.Selection(recipe="wai-sdxl-flex", models=tae_models, steps=4)
    assert (
        external.check_profile(sel, {"wai-sdxl-flex": wai_recipe}, files, caps) is None
    )

    # Qwen TAE slot must NOT offer SDXL's taesdxl
    qwen_tpl = profiles.template(
        "qwen", PROFILES["qwen"][0], qwen_recipe, files, caps, {}
    )
    assert qwen_tpl["decoder"]["vae"] == "vae/qwen_image_vae.safetensors"
    assert qwen_tpl["decoder"]["tae"] == "vae_approx/taeqi2_1.safetensors"
    qwen_tae_slot = next(s for s in qwen_tpl["slots"] if s["id"] == "tae")
    assert qwen_tae_slot["choices"] == ["vae_approx/taeqi2_1.safetensors"]

    # Experimental DMD2 profile pre-selects DMD2 LoRA at CFG 1, 4 steps without touching Lightning
    dmd2_tpl = profiles.template(
        "wai_dmd2", PROFILES["wai_dmd2"][0], wai_recipe, files, caps, {}
    )
    assert dmd2_tpl["needsLora"] is True
    assert dmd2_tpl["initial"]["settings"]["steps"] == 4
    assert dmd2_tpl["initial"]["settings"]["cfg"] == 1.0
    assert dmd2_tpl["initial"]["loras"] == [
        {"path": "dmd2_sdxl_4step_lora_fp16.safetensors", "multiplier": 1.0}
    ]
    assert "sdxl_lightning_8step_lora.safetensors" in dmd2_tpl["loras"]

    # Z-Image Turbo v2 Q8_0 uses FLUX 16-ch VAE and must NOT mix SDXL/Qwen TAEs
    z_files = {
        **files,
        "diffusion_models/z_image_nsfw_v2-Q8_0.gguf": "diffusion_models",
        "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf": "text_encoders",
        "vae/flux-ae.safetensors": "vae",
    }
    z_recipe = {
        "id": "z-image-turbo-v2-q8",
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
        "models": {
            "diffusion_model": "diffusion_models/z_image_nsfw_v2-Q8_0.gguf",
            "llm": "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "vae": "vae/flux-ae.safetensors",
        },
        "defaults": {
            "width": 768,
            "height": 768,
            "steps": 8,
            "cfg_scale": 1,
            "sampling_method": "euler",
            "scheduler": "discrete",
        },
        "features": ["flow_shift"],
    }
    z_tpl = profiles.template(
        "zimage", PROFILES["zimage"][0], z_recipe, z_files, caps, {}
    )
    assert z_tpl["recipe"] == "z-image-turbo-v2-q8"
    assert z_tpl["needsLora"] is False
    assert z_tpl["initial"]["settings"]["width"] == 768
    assert z_tpl["initial"]["settings"]["steps"] == 8
    assert z_tpl["initial"]["settings"]["cfg"] == 1.0
    assert z_tpl["initial"]["settings"]["sampler"] == "euler"
    assert z_tpl["initial"]["settings"]["scheduler"] == "discrete"
    assert z_tpl["initial"]["settings"]["vae_tiling"] is True
    assert z_tpl["initial"]["components"]["vae"] == "vae/flux-ae.safetensors"
    assert z_tpl["decoder"]["tae"] is None
    z_tae_slot = next(s for s in z_tpl["slots"] if s["id"] == "tae")
    assert z_tae_slot["choices"] == []


def test_managed_extra_model_dirs(tmp_path, monkeypatch):
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    extra = tmp_path / "extra_models"
    data = tmp_path / "data"
    models.mkdir()
    extra.mkdir()
    data.mkdir()
    _install_fake_engine(engines, "vanilla")

    monkeypatch.setenv("DIFFUSIONHUB_ENGINES_DIR", str(engines))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINE", "vanilla")
    monkeypatch.setenv("DIFFUSIONHUB_MODELS_DIR", str(models))
    monkeypatch.setenv("DIFFUSIONHUB_EXTRA_MODELS_DIRS", str(extra))
    monkeypatch.delenv("DIFFUSIONHUB_PROFILES", raising=False)

    eng = managed.Managed.from_env(data)
    argv = eng._build_argv()
    model_dirs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--model-dir"]
    assert model_dirs == [str(models.resolve()), str(extra.resolve())]


def test_deep_memory_diagnostics_proc_parsers(tmp_path):
    proc = tmp_path / "proc"
    _write(
        proc / "pressure" / "memory",
        "some avg10=1.25 avg60=0.50 avg300=0.10 total=42000\n"
        "full avg10=0.40 avg60=0.10 avg300=0.00 total=15000\n",
    )
    _write(
        proc / "1234" / "smaps_rollup",
        "00000000-ffffffff ---p 00000000 00:00 0 [rollup]\n"
        "Rss:             5242880 kB\n"
        "Pss:             4194304 kB\n"
        "Swap:              65536 kB\n",
    )
    _write(
        proc / "1234" / "stat",
        "1234 (sd-cli) R 1 1234 1234 0 -1 4194304 98765 0 42 0 100 50 0 0 20 0 6 0 1000\n",
    )
    _write(
        proc / "1234" / "io",
        "rchar: 9999999\nwchar: 888888\nread_bytes: 1073741824\nwrite_bytes: 4194304\n",
    )
    _write(proc / "vmstat", "pswpin 10\npswpout 5\npgmajfault 100\n")

    psi = monitor.memory_psi(proc)
    assert psi["psiSomeAvg10"] == 1.25
    assert psi["psiFullAvg10"] == 0.40
    assert psi["psiSomeTotalUs"] == 42000
    assert psi["psiFullTotalUs"] == 15000

    pdiag = monitor.process_diagnostics(1234, proc)
    assert pdiag["procRss"] == 5242880 * 1024
    assert pdiag["procPss"] == 4194304 * 1024
    assert pdiag["procSwap"] == 65536 * 1024
    assert pdiag["procMinFlt"] == 98765
    assert pdiag["procMajFlt"] == 42
    assert pdiag["procReadBytes"] == 1073741824
    assert pdiag["procWriteBytes"] == 4194304

    sampler = monitor.Sampler(tmp_path, tmp_path / "sys", proc)
    assert sampler.page_fault_rate(1.0)["majFltRate"] is None
    _write(proc / "vmstat", "pswpin 14\npswpout 7\npgmajfault 130\n")
    assert sampler.page_fault_rate(3.0)["majFltRate"] == 15.0


def test_benchmark_compare_endpoint_and_tae_detection(tmp_path, monkeypatch):
    assert benchmark.detect_tae_final_decode("[INFO] using TAESD decoder\n") is True
    assert benchmark.detect_tae_final_decode("[INFO] tae_preview_only=true\n") is False
    assert benchmark.detect_tae_final_decode("[INFO] loading vae only\n") is False

    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    store = Store(main.DATABASE)
    store.migrate()
    runner = benchmark.Runner(store)
    rec1 = runner.run_sync(
        benchmark.BenchRequest(
            series="sweep",
            profile="wai",
            sweep_param="vae_type",
            fast=True,
            fixture=True,
            confirm=True,
        ),
        fixture_faults={"delay_s": 0},
    )
    assert rec1["status"] == "done"

    with local_client(main.app) as client:
        r = client.get(
            "/api/benchmarks/compare",
            params={
                "a": rec1["id"],
                "va": "vae_std",
                "b": rec1["id"],
                "vb": "vae_taesdxl",
            },
        )
        assert r.status_code == 200
        cmp_data = r.json()
        assert cmp_data["a"]["variant"] == "vae_std"
        assert cmp_data["b"]["variant"] == "vae_taesdxl"
        assert cmp_data["stages"]["vae_ms"]["speedup"] > 1.0
        assert cmp_data["image"]["ssim"] is not None
        assert cmp_data["a"]["image_url"] and cmp_data["b"]["image_url"]
        assert cmp_data["same_model"] is True

        # Cross-model comparison (wai vs qwen) must flag different_models warning
        rec_qwen = runner.run_sync(
            benchmark.BenchRequest(
                series="existing",
                profile="qwen",
                fast=True,
                fixture=True,
                confirm=True,
            ),
            fixture_faults={"delay_s": 0},
        )
        assert rec_qwen["status"] == "done"
        r_cross = client.get(
            "/api/benchmarks/compare",
            params={"a": rec1["id"], "va": "vae_std", "b": rec_qwen["id"]},
        )
        assert r_cross.status_code == 200
        cross = r_cross.json()
        assert cross["same_model"] is False
        assert cross["image_warning"] == "different_models"

        # /api/config exposes engineBuild (None in mock, build_name in managed)
        cfg = client.get("/api/config").json()
        assert "engineBuild" in cfg
        assert cfg["engineBuild"] is None


def test_home_lan_http_auth_security_and_remember_30d(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    monkeypatch.setenv("DIFFUSIONHUB_LAN_HTTP", "1")
    monkeypatch.setenv("DIFFUSIONHUB_LAN_SUBNETS", "192.168.0.0/24")
    store = Store(main.DATABASE)
    store.migrate()
    pw = "home lan owner password 2026"
    login_hdr = {"X-DH-CSRF": "login", "Origin": "http://192.168.0.100:8000"}

    # Before password is set, LAN HTTP must stay blocked (403)
    with TestClient(
        main.app,
        base_url="http://192.168.0.100:8000",
        client=("192.168.0.134", 54321),
    ) as c:
        assert c.get("/api/auth").status_code == 403
        assert c.get("/api/config").status_code == 403

    auth.set_password(store, pw)

    # Allowed home subnet over plain HTTP: login, 30-day remember, HttpOnly, SameSite, CSRF
    with TestClient(
        main.app,
        base_url="http://192.168.0.100:8000",
        client=("192.168.0.134", 54321),
    ) as c:
        assert c.get("/api/auth").json() == {
            "configured": True,
            "authenticated": False,
            "temporary": None,
            "csrf": None,
        }
        assert c.get("/api/config").status_code == 401
        # Missing CSRF header rejected
        assert c.post("/api/auth/login", json={"password": pw}).status_code == 403
        # Wrong Origin rejected
        assert (
            c.post(
                "/api/auth/login",
                json={"password": pw},
                headers={"X-DH-CSRF": "login", "Origin": "http://evil.example"},
            ).status_code
            == 403
        )
        # Spoofed forwarded header on direct HTTP rejected
        assert (
            c.get("/api/auth", headers={"X-Forwarded-For": "192.168.0.134"}).status_code
            == 403
        )
        # Valid login with remember=True -> 30 days, HttpOnly, SameSite=strict, NO Secure over HTTP
        res = c.post(
            "/api/auth/login",
            json={"password": pw, "remember": True},
            headers=login_hdr,
        )
        assert res.status_code == 204
        cookie = res.headers["set-cookie"]
        assert "HttpOnly" in cookie
        assert "SameSite=strict" in cookie
        assert "Max-Age=2592000" in cookie
        assert "Secure" not in cookie
        assert c.get("/api/config").status_code == 200
        csrf = c.get("/api/auth").json()["csrf"]
        assert csrf
        # Mutating API without CSRF rejected, with CSRF + same-origin allowed
        assert c.post("/api/auth/logout").status_code == 403
        assert (
            c.post(
                "/api/auth/logout",
                headers={"X-DH-CSRF": csrf, "Origin": "http://192.168.0.100:8000"},
            ).status_code
            == 204
        )
        assert c.get("/api/config").status_code == 401

        # Temporary login (remember=False) omits Max-Age
        res2 = c.post(
            "/api/auth/login",
            json={"password": pw, "remember": False},
            headers=login_hdr,
        )
        assert res2.status_code == 204
        assert "Max-Age" not in res2.headers["set-cookie"]

    # Outside allowed home subnet or public IP -> 403
    for bad_ip in ("192.168.99.5", "10.0.0.5", "8.8.8.8"):
        with TestClient(
            main.app, base_url="http://192.168.0.100:8000", client=(bad_ip, 50000)
        ) as c:
            assert c.get("/api/auth").status_code == 403

    # Untrusted Host header (DNS rebinding guard) -> 403
    with TestClient(
        main.app, base_url="http://evil.example:8000", client=("192.168.0.134", 50000)
    ) as c:
        assert c.get("/api/auth").status_code == 403

    # Misconfigured 0.0.0.0/0 subnet must NEVER open public access
    monkeypatch.setenv("DIFFUSIONHUB_LAN_SUBNETS", "0.0.0.0/0")
    with TestClient(
        main.app, base_url="http://192.168.0.100:8000", client=("8.8.8.8", 50000)
    ) as c:
        assert c.get("/api/auth").status_code == 403

    # Future HTTPS automatically restores Secure cookie attribute
    monkeypatch.setenv("DIFFUSIONHUB_LAN_SUBNETS", "192.168.0.0/24")
    with TestClient(
        main.app,
        base_url="https://192.168.0.100",
        client=("192.168.0.134", 54321),
    ) as c:
        res_tls = c.post(
            "/api/auth/login",
            json={"password": pw, "remember": True},
            headers={"X-DH-CSRF": "login", "Origin": "https://192.168.0.100"},
        )
        assert res_tls.status_code == 204
        assert "Secure" in res_tls.headers["set-cookie"]
        assert "HttpOnly" in res_tls.headers["set-cookie"]
        assert "SameSite=strict" in res_tls.headers["set-cookie"]
        assert "Max-Age=2592000" in res_tls.headers["set-cookie"]
