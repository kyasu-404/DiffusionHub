"""Unit and API tests for Stage 08 benchmarking and profiling (no GPU)."""

import csv
import io
import json
import math
import os
import subprocess
import sys
import time

import pytest
from PIL import Image

from tests.local import local_client

from . import benchmark, main
from .store import Store


def _write_png(path, size, color):
    Image.new("RGB", size, color).save(path, "PNG")


def test_psnr_and_ssim_known_images(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    c = tmp_path / "c.png"
    d = tmp_path / "d.png"
    _write_png(a, (64, 64), (100, 100, 100))
    _write_png(b, (64, 64), (100, 100, 100))
    _write_png(c, (64, 64), (110, 110, 110))
    _write_png(d, (32, 32), (100, 100, 100))

    same = benchmark.compute_image_metrics(a, b)
    assert same == {"ssim": 1.0, "psnr": None, "identical": True}

    shifted = benchmark.compute_image_metrics(a, c)
    expected_psnr = 10.0 * math.log10((255.0**2) / 100.0)
    assert shifted["identical"] is False
    assert abs(shifted["psnr"] - expected_psnr) < 1e-3
    assert 0.99 < shifted["ssim"] < 1.0

    mismatch = benchmark.compute_image_metrics(a, d)
    assert mismatch["ssim"] is None and mismatch["psnr"] is None
    assert mismatch["error"] == "size_mismatch"


def test_parse_sd_timings_complete_and_partial():
    full_log = """
ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon Graphics (RADV RENOIR) (radv)
[INFO] loading tensors completed, taking 12.50s
[INFO] get_learned_condition completed, taking 1.25s
[INFO] get_learned_condition completed, taking 0.75s
[INFO] sampling completed, taking 120.40s
[INFO] decode_first_stage completed, taking 8.10s
[INFO] save result image to out.png taking 42.0ms
"""
    parsed = benchmark.parse_sd_timings(full_log)
    assert parsed == {
        "load_ms": 12500.0,
        "text_ms": 2000.0,
        "sample_ms": 120400.0,
        "vae_ms": 8100.0,
        "save_ms": 42.0,
        "vulkan_device": "AMD Radeon Graphics",
    }

    partial = benchmark.parse_sd_timings("[INFO] sampling completed, taking 3.5s\n")
    assert partial["sample_ms"] == 3500.0
    assert partial["load_ms"] is None
    assert partial["text_ms"] is None
    assert partial["vae_ms"] is None
    assert partial["save_ms"] is None


def test_schedule_estimation_and_ab_compatibility():
    fast = benchmark.build_schedule(["clean_a", "patched_b"], fast=True)
    assert [(s["variant"], s["phase"], s["iteration"]) for s in fast] == [
        ("clean_a", "measured", 1),
        ("patched_b", "measured", 1),
    ]

    full = benchmark.build_schedule(["clean_a", "patched_b"], fast=False, repeats=3)
    assert len(full) == 10
    assert [(s["variant"], s["phase"]) for s in full[:4]] == [
        ("clean_a", "cold"),
        ("patched_b", "cold"),
        ("clean_a", "warmup"),
        ("patched_b", "warmup"),
    ]
    # Alternating A/B measured iterations
    assert [(s["variant"], s["iteration"]) for s in full[4:]] == [
        ("clean_a", 1),
        ("patched_b", 1),
        ("clean_a", 2),
        ("patched_b", 2),
        ("clean_a", 3),
        ("patched_b", 3),
    ]

    plan = benchmark.estimate_plan(
        "ab",
        "wai",
        benchmark.resolve_variants("ab", "wai"),
        fast=False,
        repeats=3,
        fixture=False,
    )
    assert plan["generations"] == 10
    assert plan["cold"] == 2 and plan["warmup"] == 2 and plan["measured"] == 6
    assert plan["estimated_seconds"] == 5700.0

    # Qwen must not accept SDXL-only TAESDXL sweep
    with pytest.raises(ValueError):
        benchmark.resolve_variants("sweep", "qwen", "vae_type")

    base = {
        "base_commit": "4c870cc",
        "model_hashes": {"unet": "abc"},
        "width": 1024,
        "height": 1024,
        "steps": 4,
        "cfg": 1.0,
        "seed": 42,
        "sampler": "euler",
        "scheduler": "simple",
        "prompt": "lake",
    }
    benchmark.check_ab_compatibility(base, dict(base))
    with pytest.raises(ValueError, match="revision"):
        benchmark.check_ab_compatibility(base, base | {"base_commit": "400a530"})
    with pytest.raises(ValueError, match="weights"):
        benchmark.check_ab_compatibility(base, base | {"model_hashes": {"unet": "xyz"}})
    with pytest.raises(ValueError, match="steps"):
        benchmark.check_ab_compatibility(base, base | {"steps": 8})


def test_summarize_runs_separates_cold_and_skips_missing():
    runs = [
        {
            "variant": "a",
            "phase": "cold",
            "status": "done",
            "total_ms": 5000.0,
            "load_ms": 3000.0,
            "text_ms": None,
            "sample_ms": 1500.0,
            "vae_ms": 500.0,
            "save_ms": None,
            "ram_peak": 4000.0,
            "gtt_peak": None,
            "swap_peak": 0.0,
            "temp_peak": 65.0,
            "ssim": 1.0,
            "psnr": None,
            "image_id": "img0",
            "image_sha256": "0" * 64,
        },
        {
            "variant": "a",
            "phase": "warmup",
            "status": "done",
            "total_ms": 99999.0,
            "sample_ms": 99999.0,
        },
        {
            "variant": "a",
            "phase": "measured",
            "status": "done",
            "total_ms": 1000.0,
            "load_ms": None,
            "text_ms": None,
            "sample_ms": 800.0,
            "vae_ms": 200.0,
            "save_ms": None,
            "ram_peak": 3000.0,
            "gtt_peak": 2000.0,
            "swap_peak": None,
            "temp_peak": 70.0,
            "ssim": 1.0,
            "psnr": None,
            "image_id": "img1",
        },
        {
            "variant": "a",
            "phase": "measured",
            "status": "done",
            "total_ms": 1200.0,
            "sample_ms": 900.0,
            "vae_ms": 300.0,
            "ram_peak": 3100.0,
            "gtt_peak": None,
            "temp_peak": 72.0,
            "ssim": 1.0,
            "psnr": None,
            "image_id": "img2",
        },
        {
            "variant": "a",
            "phase": "measured",
            "status": "done",
            "total_ms": 1100.0,
            "sample_ms": 850.0,
            "vae_ms": 250.0,
            "ram_peak": 3050.0,
            "gtt_peak": 2200.0,
            "temp_peak": 71.0,
            "ssim": 1.0,
            "psnr": None,
            "image_id": "img3",
        },
        {
            "variant": "b",
            "phase": "measured",
            "status": "done",
            "total_ms": 550.0,
            "sample_ms": 400.0,
            "vae_ms": 150.0,
            "ssim": 0.998,
            "psnr": 42.5,
            "image_id": "img4",
        },
    ]
    summary = benchmark.summarize_runs(runs, "a")
    va = summary["variants"]["a"]
    vb = summary["variants"]["b"]
    assert va["cold"]["total_ms"] == 5000.0
    assert va["measured"]["total_ms"] == {
        "median": 1100.0,
        "min": 1000.0,
        "max": 1200.0,
        "spread": 200.0,
        "stdev": 100.0,
        "count": 3,
    }
    assert va["measured"]["text_ms"] is None
    assert va["measured"]["swap_peak"] is None
    assert va["measured"]["gtt_peak"]["count"] == 2
    assert vb["speedup_vs_baseline"] == 2.0


def test_runner_overheat_cancel_missing_and_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    monkeypatch.setenv("DIFFUSIONHUB_KEY", "top-secret-key-value")
    store = Store(main.DATABASE)
    store.migrate()
    runner = benchmark.Runner(store)

    # 1. Missing metrics stay None in JSON and empty string in CSV
    req = benchmark.BenchRequest(
        series="ab",
        profile="wai",
        fast=False,
        repeats=3,
        fixture=True,
        confirm=True,
    )
    rec = runner.run_sync(
        req,
        fixture_faults={"delay_s": 0.0, "missing_metrics": ["text_ms", "gtt_peak"]},
    )
    assert rec["status"] == "done" and rec["fixture"] is True
    assert len(rec["runs"]) == 10
    assert all(r["text_ms"] is None and r["gtt_peak"] is None for r in rec["runs"])
    assert rec["summary"]["variants"]["clean_a"]["cold"] is not None
    assert rec["summary"]["variants"]["patched_b"]["measured"]["ssim"]["median"] < 1.0
    assert rec["summary"]["variants"]["patched_b"]["measured"]["psnr"]["median"] > 20.0

    csv_text = benchmark.format_csv(rec)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 10
    assert rows[0]["text_ms"] == "" and rows[0]["gtt_peak"] == ""
    assert "top-secret-key-value" not in csv_text
    assert "top-secret-key-value" not in benchmark.format_json(rec)

    # 2. Overheat abort stops series at configured threshold
    hot_req = benchmark.BenchRequest(
        series="ab",
        profile="janku",
        fast=False,
        repeats=3,
        max_temp_c=80.0,
        fixture=True,
        confirm=True,
    )
    hot_rec = runner.run_sync(
        hot_req, fixture_faults={"delay_s": 0.0, "overheat_on_order": 2}
    )
    assert hot_rec["status"] == "aborted" and hot_rec["error"] == "overheat"
    assert len(hot_rec["runs"]) == 3
    assert hot_rec["runs"][-1]["status"] == "overheat"
    assert hot_rec["runs"][-1]["temp_peak"] >= 80.0

    # 3. Cancellation stops cleanly and preserves completed runs
    slow_req = benchmark.BenchRequest(
        series="ab",
        profile="qwen",
        fast=False,
        repeats=3,
        fixture=True,
        confirm=True,
    )
    started = runner.start(slow_req, fixture_faults={"delay_s": 0.2})
    time.sleep(0.08)
    assert runner.cancel(started["id"]) is True
    runner._thread.join(timeout=5)
    cancelled = runner.get(started["id"])
    assert cancelled["status"] == "cancelled"
    assert len(cancelled["runs"]) < 10


def test_benchmark_api_and_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    with local_client(main.app) as client:
        # Plan returns generation count and duration estimate
        plan = client.post(
            "/api/benchmarks/plan",
            json={
                "series": "sweep",
                "profile": "wai",
                "sweep_param": "vae_tiling",
                "fixture": True,
                "fast": True,
            },
        )
        assert plan.status_code == 200
        assert plan.json()["generations"] == 2

        # Real run without confirm is rejected
        denied = client.post(
            "/api/benchmarks/run",
            json={
                "series": "existing",
                "profile": "wai",
                "fixture": False,
                "confirm": False,
            },
        )
        assert denied.status_code == 422

        # Fixture run completes and serves images + CSV/JSON exports
        res = client.post(
            "/api/benchmarks/run",
            json={"series": "ab", "profile": "wai", "fast": True, "fixture": True},
        )
        assert res.status_code == 202
        bid = res.json()["id"]
        for _ in range(100):
            detail = client.get(f"/api/benchmarks/{bid}").json()
            if detail["status"] != "running":
                break
            time.sleep(0.04)
        assert detail["status"] == "done" and detail["fixture"] is True
        img_id = detail["runs"][0]["image_id"]
        assert client.get(f"/api/benchmarks/{bid}/image/{img_id}").status_code == 200
        assert client.get(f"/api/benchmarks/{bid}/image/../bad").status_code == 404
        assert (
            "variant,phase"
            in client.get(f"/api/benchmarks/{bid}/export?format=csv").text
        )
        assert (
            client.get(f"/api/benchmarks/{bid}/export?format=json").json()["id"] == bid
        )

    # CLI refuses real run without --execute, passes with --fixture
    env = {**os.environ, "DIFFUSIONHUB_DATA": str(tmp_path)}
    refused = subprocess.run(
        [sys.executable, "-m", "backend.benchmark", "run", "--series", "existing"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.benchmark",
            "run",
            "--series",
            "ab",
            "--profile",
            "qwen",
            "--fast",
            "--fixture",
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0
    payload = json.loads(ok.stdout)
    assert payload["status"] == "done" and payload["fixture"] is True
