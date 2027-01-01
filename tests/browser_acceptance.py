"""Stage 09 end-to-end acceptance test: login -> queue -> close tab -> gallery -> restore -> repeat."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from backend.auth import set_password
from backend.store import Store

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_acceptance_login_queue_close_gallery_restore_repeat(tmp_path):
    static_dir = ROOT / "web" / "dist"
    assert (static_dir / "index.html").is_file(), "Run npm --prefix web run build first"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "database.sqlite3"
    store = Store(db_path)
    store.migrate()
    secret_pw = "correct-owner-pass-2026"
    set_password(store, secret_pw)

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
        # Wait for API + static SPA readiness on the single address
        import urllib.request

        for _ in range(80):
            try:
                with urllib.request.urlopen(base + "/api/auth", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("Server did not start")

        with sync_playwright() as p:
            exe = os.getenv("PLAYWRIGHT_EXECUTABLE_PATH") or None
            browser = p.chromium.launch(executable_path=exe)
            context = browser.new_context(viewport={"width": 1366, "height": 900})
            page = context.new_page()

            # 1. Login on same-origin static frontend
            page.goto(base)
            page.locator('input[name="password"]').fill(secret_pw)
            page.locator('input[name="remember"]').check()
            page.locator("button.generate").click()
            expect(page.locator("#prompt")).to_be_visible(timeout=10000)

            # 1b. Verify header engine status, decoder selector & highlighted presets
            expect(page.locator(".engineStatus")).to_be_visible()
            expect(page.locator("#decoder-mode")).to_have_value("auto")
            page.locator("#decoder-mode").select_option("tae")
            expect(page.locator("#decoder-mode")).to_have_value("tae")
            page.locator("#decoder-mode").select_option("vae")
            expect(page.locator("#decoder-mode")).to_have_value("vae")
            page.locator("#decoder-mode").select_option("auto")
            expect(page.locator(".presetBtn")).to_have_count(4)
            page.locator(".presetBtn").last.click()
            expect(page.locator(".presetBtn").last).to_have_attribute(
                "aria-pressed", "true"
            )
            expect(page.locator("#steps")).to_have_value("4")
            expect(page.locator("#decoder-mode")).to_have_value("tae")
            page.locator("#model").select_option("zimage")
            for idx, n in enumerate((8, 8, 6, 4)):
                page.locator(".presetBtn").nth(idx).click()
                expect(page.locator("#steps")).to_have_value(str(n))
                expect(page.locator(".presetBtn").nth(idx)).to_have_attribute(
                    "aria-pressed", "true"
                )
            page.locator("#model").select_option("qwen")
            page.locator(".presetBtn").nth(2).click()
            expect(page.locator(".presetBtn").nth(2)).to_have_attribute(
                "aria-pressed", "true"
            )
            page.locator("#decoder-mode").select_option("auto")

            # 2. Submit a job to queue and immediately close the tab
            page.locator("#prompt").fill("Acceptance pine forest at dusk")
            page.locator("#seed").fill("777123")
            page.locator("button.generate").click()
            expect(page.locator(".queue li")).to_have_count(1, timeout=10000)
            page.close()

            # 3. Open a fresh tab, verify job survived and completed
            page = context.new_page()
            page.goto(base)
            expect(page.locator(".queue li[data-status='done']")).to_have_count(
                1, timeout=20000
            )

            # 4. Open Gallery, restore parameters, and repeat with same seed
            page.goto(base + "/#gallery")
            expect(page.locator(".tiles article")).to_have_count(1, timeout=10000)
            page.get_by_role("button", name="Восстановить параметры").click()
            expect(page.locator("#prompt")).to_have_value(
                "Acceptance pine forest at dusk", timeout=10000
            )
            expect(page.locator("#seed")).to_have_value("777123")

            # Repeat directly from Gallery with same seed
            page.goto(base + "/#gallery")
            page.get_by_role("button", name="Повторить с тем же seed").click()
            expect(page.locator(".queue li[data-status='done']")).to_have_count(
                2, timeout=25000
            )

            # 5. Open Performance view and run a fast fixture benchmark
            page.goto(base + "/#performance")
            expect(page.locator("#bench-series")).to_be_visible(timeout=10000)
            page.locator(".perfActions button.generate").click()
            # Default simplified chart mode renders 2 visual bars
            expect(page.locator(".perfChart .chartRow")).to_have_count(2, timeout=15000)
            expect(page.locator(".fixtureBadge")).to_be_visible()
            expect(page.locator("#cmp-run-a")).to_be_visible(timeout=10000)
            # Switch to Detailed tables mode and verify full tables
            page.locator(".viewSwitch button").nth(1).click()
            expect(page.locator(".benchTable tbody tr")).to_have_count(2, timeout=10000)
            expect(page.locator(".compareTable tbody tr")).to_have_count(
                6, timeout=10000
            )

            # Performance must render the live catalog, including user recipes.
            def catalog(route):
                response = route.fetch()
                data = response.json()
                data["profiles"] = {
                    "recipe_wai-illustrious-v17": "WAI v17",
                    "recipe_custom": "My recipe",
                }
                data["sweeps"] = {
                    key: data["sweeps"]["wai"] for key in data["profiles"]
                }
                route.fulfill(response=response, json=data)

            def plan(route):
                if route.request.post_data_json["profile"] == "recipe_custom":
                    route.fulfill(status=422, json={"detail": "missingTae:taesdxl"})
                    return
                route.fulfill(
                    json={
                        "generations": 1,
                        "estimated_seconds": 5,
                        "cold": 0,
                        "warmup": 0,
                        "measured": 1,
                        "effective_variants": {
                            "existing": {
                                "execution_path": "sd-server",
                                "engine_build": "vega-current",
                                "binary": "/opt/vega-current/bin/sd-server",
                                "params_backend": "disk",
                                "components": {"model": "checkpoints/wai17"},
                                "decoder": "builtin_vae",
                                "loras": [],
                                "settings": {
                                    "width": 768,
                                    "height": 768,
                                    "steps": 8,
                                    "vae_tiling": True,
                                },
                            }
                        },
                    }
                )

            page.route("**/api/benchmarks", catalog)
            page.route("**/api/benchmarks/plan", plan)
            page.reload()
            expect(page.locator("#bench-profile option")).to_have_text(
                ["WAI v17", "My recipe"]
            )
            expect(page.get_by_text("builtin_vae", exact=False)).to_be_visible()
            expect(
                page.get_by_text("params-backend = disk", exact=False)
            ).to_be_visible()
            page.locator("#bench-profile").select_option("recipe_custom")
            expect(page.get_by_text("missingTae:taesdxl", exact=False)).to_be_visible()
            expect(page.locator(".perfActions button.generate")).to_be_disabled()
            expect(page.get_by_text("builtin_vae", exact=False)).to_have_count(0)
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
