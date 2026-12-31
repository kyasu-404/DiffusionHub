"""Playwright browser regression tests for P2-11 (DMD2 restore), P2-14 (chart breakdown), and P3-02 (benchmark fetch race)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright

from backend import history
from backend.engine import Snapshot, landscape
from backend.profiles import Adapter, Settings
from backend.store import Store

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _chrome_path() -> str | None:
    return (
        os.getenv("PLAYWRIGHT_EXECUTABLE_PATH")
        or shutil.which("google-chrome-stable")
        or shutil.which("chromium")
        or None
    )


def test_browser_dmd2_restore_chart_breakdown_and_benchmark_race(tmp_path):
    static_dir = ROOT / "web" / "dist"
    assert (static_dir / "index.html").is_file(), "Build web/dist first"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "database.sqlite3"
    store = Store(db_path)
    store.migrate()

    # Seed a gallery record saved under legacy profile "wai_dmd2" (P2-11)
    dmd2_job = uuid4().hex
    dmd2_snap = Snapshot(
        mode="mock",
        model="WAI Illustrious v8 · DMD2",
        format="Experimental",
        lora="DEMO · 4-step",
        steps=4,
        profile="wai_dmd2",
        prompt="DMD2 neon pagoda in rain",
        seed=987654,
        palette=("8f4578", "f9be8e"),
        recipe="sdxl-checkpoint",
        components=(("vae", "DEMO · VAE"),),
        settings=Settings(
            width=1024,
            height=1024,
            steps=4,
            cfg=1.0,
            sampler="lcm",
            scheduler="discrete",
        ),
        loras=(Adapter(path="DEMO · 4-step", multiplier=1.0),),
    )
    store.image(dmd2_job).write_bytes(landscape(dmd2_snap))
    rec = history.prepare(store, dmd2_job, dmd2_snap, 420)
    with store.connect(write=True) as db:
        history.index(db, rec, linked=False)

    # Seed two benchmarks (A: partial timing, B: unknown timing) for P2-14 & P3-02
    bench_a = uuid4().hex
    bench_b = uuid4().hex
    with store.connect(write=True) as db:
        db.execute(
            """INSERT INTO benchmarks(id,created_at,series,status,fixture,fast,profile,title,config,metadata,summary)
            VALUES(?, '2026-01-01T00:00:00+00:00', 'existing', 'done', 1, 1, 'wai', 'BENCH-A-PARTIAL', '{}', '{}', ?)""",
            (
                bench_a,
                json.dumps(
                    {
                        "baseline": "partial_var",
                        "variants": {
                            "partial_var": {
                                "variant": "partial_var",
                                "completed_measured": 1,
                                "total_runs": 1,
                                "failed_runs": 0,
                                "cold": None,
                                "measured": {
                                    "total_ms": {
                                        "median": 10000,
                                        "min": 10000,
                                        "max": 10000,
                                        "spread": 0,
                                        "count": 1,
                                    },
                                    "load_ms": None,
                                    "text_ms": None,
                                    "sample_ms": {
                                        "median": 2000,
                                        "min": 2000,
                                        "max": 2000,
                                        "spread": 0,
                                        "count": 1,
                                    },
                                    "vae_ms": None,
                                    "save_ms": None,
                                },
                                "sample_image_id": None,
                                "speedup_vs_baseline": 1.0,
                            }
                        },
                    }
                ),
            ),
        )
        db.execute(
            """INSERT INTO benchmarks(id,created_at,series,status,fixture,fast,profile,title,config,metadata,summary)
            VALUES(?, '2026-01-02T00:00:00+00:00', 'existing', 'done', 1, 1, 'qwen', 'BENCH-B-UNKNOWN', '{}', '{}', ?)""",
            (
                bench_b,
                json.dumps(
                    {
                        "baseline": "unknown_var",
                        "variants": {
                            "unknown_var": {
                                "variant": "unknown_var",
                                "completed_measured": 1,
                                "total_runs": 1,
                                "failed_runs": 0,
                                "cold": None,
                                "measured": {
                                    "total_ms": {
                                        "median": 8000,
                                        "min": 8000,
                                        "max": 8000,
                                        "spread": 0,
                                        "count": 1,
                                    },
                                    "load_ms": None,
                                    "text_ms": None,
                                    "sample_ms": None,
                                    "vae_ms": None,
                                    "save_ms": None,
                                },
                                "sample_image_id": None,
                                "speedup_vs_baseline": 1.0,
                            }
                        },
                    }
                ),
            ),
        )

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "DIFFUSIONHUB_LAYOUT": "production",
        "DIFFUSIONHUB_DATA": str(data_dir),
        "DIFFUSIONHUB_DB": str(db_path),
        "DIFFUSIONHUB_MODE": "mock",
        "DIFFUSIONHUB_STATIC": str(static_dir),
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(80):
            try:
                with urllib.request.urlopen(base + "/api/config", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("Server did not start")

        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=_chrome_path())
            page = browser.new_page(viewport={"width": 1366, "height": 900})

            # 1. P2-11: Pre-populate an older conflicting draft under `wai`
            page.goto(base)
            expect(page.locator("#prompt")).to_be_visible(timeout=10000)
            page.evaluate(
                """() => {
                localStorage.setItem("dh.draft.1.mock.wai", JSON.stringify({
                    prompt: "OLD STALE WAI DRAFT",
                    count: 1,
                    seed: 111,
                    components: { vae: "DEMO · VAE" },
                    loras: [],
                    settings: { width: 1024, height: 1024, steps: 20, cfg: 5, sampler: "", scheduler: "", negative_prompt: "", clip_skip: null, flow_shift: null, vae_tiling: false }
                }));
            }"""
            )
            page.goto(base + "/#gallery")
            expect(page.locator(".tiles article")).to_have_count(1, timeout=10000)
            page.get_by_role("button", name="Восстановить параметры").click()
            expect(page.locator("#prompt")).to_have_value(
                "DMD2 neon pagoda in rain", timeout=10000
            )
            expect(page.locator("#seed")).to_have_value("987654")
            expect(page.locator("#steps")).to_have_value("4")
            expect(page.locator("#cfg")).to_have_value("1")

            # 2. P2-14 & P3-02: Delay BENCH-A detail response, click A then immediately click B
            def delay_a(route):
                time.sleep(0.6)
                route.continue_()

            page.route(f"**/api/benchmarks/{bench_a}", delay_a)
            page.goto(base + "/#performance")
            expect(page.locator(".benchHistory li")).to_have_count(2, timeout=10000)

            # Click BENCH-A (slow), immediately click BENCH-B (fast)
            page.locator(".benchHistory li", has_text="BENCH-A-PARTIAL").click()
            page.locator(".benchHistory li", has_text="BENCH-B-UNKNOWN").click()
            expect(page.locator(".perfResults h2").first).to_contain_text(
                "BENCH-B-UNKNOWN", timeout=5000
            )
            # Wait longer than A's delay and confirm B was NOT overwritten by late A!
            time.sleep(0.9)
            expect(page.locator(".perfResults h2").first).to_contain_text(
                "BENCH-B-UNKNOWN"
            )
            csv_href = page.locator(".perfResults a", has_text="CSV").get_attribute(
                "href"
            )
            assert csv_href == f"/api/benchmarks/{bench_b}/export?format=csv"
            # B has all unknown stages -> 0 .segSample and 100% .segOther!
            expect(page.locator(".perfChart .stageBar .segSample")).to_have_count(0)
            expect(page.locator(".perfChart .stageBar .segOther")).to_have_count(1)
            assert (
                page.locator(".perfChart .stageBar .segOther").evaluate(
                    "el => el.style.width"
                )
                == "100%"
            )

            # Now unroute delay and inspect A (partial: total=10s, sample=2s -> 20% sample, 80% other)
            page.unroute(f"**/api/benchmarks/{bench_a}", delay_a)
            page.locator(".benchHistory li", has_text="BENCH-A-PARTIAL").click()
            expect(page.locator(".perfResults h2").first).to_contain_text(
                "BENCH-A-PARTIAL", timeout=5000
            )
            assert (
                page.locator(".perfChart .stageBar .segSample").evaluate(
                    "el => el.style.width"
                )
                == "20%"
            )
            assert (
                page.locator(".perfChart .stageBar .segOther").evaluate(
                    "el => el.style.width"
                )
                == "80%"
            )
            expect(page.locator(".perfChart .chartNote")).to_be_visible()

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
