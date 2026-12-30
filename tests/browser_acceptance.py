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

            # 1b. Verify Stage 11 decoder selector (Auto / Full VAE / Lightweight TAE) & presets
            expect(page.locator("#decoder-mode")).to_have_value("auto")
            page.locator("#decoder-mode").select_option("tae")
            expect(page.locator("#decoder-mode")).to_have_value("tae")
            page.locator("#decoder-mode").select_option("vae")
            expect(page.locator("#decoder-mode")).to_have_value("vae")
            page.locator("#decoder-mode").select_option("auto")
            expect(page.locator(".presetBtn")).to_have_count(3)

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
            expect(page.locator(".benchTable tbody tr")).to_have_count(2, timeout=15000)
            expect(page.locator(".fixtureBadge")).to_be_visible()
            expect(page.locator("#cmp-run-a")).to_be_visible(timeout=10000)
            expect(page.locator(".compareTable tbody tr")).to_have_count(
                6, timeout=10000
            )

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
