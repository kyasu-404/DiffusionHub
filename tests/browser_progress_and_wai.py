"""Browser E2E tests for dynamic SDXL (built-in VAE), unknown architecture, timing breakdown, and narrow-screen progress."""

from __future__ import annotations

import os
import shutil
import socket
import time
from threading import Thread

import uvicorn
from playwright.sync_api import expect, sync_playwright

from backend import main
from backend.test_external import submissions, until

pytest_plugins = ["backend.test_external"]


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


def test_dynamic_sdxl_builtin_vae_unknown_arch_and_timing_breakdown_ui(
    server, monkeypatch
):
    server.caps.update(
        samplers=["euler", "euler_a", "lcm"],
        schedulers=["discrete", "sgm_uniform"],
        loras=[
            {"path": "@484b2f2d/dmd2_sdxl_4step_lora_fp16.safetensors"},
            {"path": "sdxl_lightning_8step_lora.safetensors"},
        ],
    )
    server.recipes = [
        {
            "id": "wai-sdxl-flex",
            "name": "WAI Illustrious v8",
            "source": "user",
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
            "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 5},
            "effective_features": {"lora": True, "vae_tiling": True, "clip_skip": True},
        },
        {
            "id": "wai-illustrious-v17",
            "name": "WAI Illustrious v17.0",
            "source": "user",
            "size_multiple": 64,
            "slots": [
                {"id": "model", "required": True, "categories": ["checkpoints"]},
                {"id": "vae", "required": False, "categories": ["vae"]},
                {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
            ],
            "models": {
                "model": "@5d5a3604/checkpoints/WAI-Nsfw-Illustrious-17.safetensors",
            },
            "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 5},
            "effective_features": {"lora": True, "vae_tiling": True, "clip_skip": True},
        },
        {
            "id": "mystery-model",
            "name": "Unknown Custom Arch",
            "source": "user",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                },
            ],
            "models": {
                "diffusion_model": "diffusion_models/mystery_custom.safetensors",
            },
            "defaults": {"width": 512, "height": 512, "steps": 12, "cfg_scale": 4},
            "effective_features": {"lora": True},
        },
    ]
    server.files = [
        {"id": "diffusion_models/wai/unet.safetensors", "category": "diffusion_models"},
        {"id": "text_encoders/wai/clip_l.safetensors", "category": "text_encoders"},
        {"id": "text_encoders/wai/clip_g.safetensors", "category": "text_encoders"},
        {"id": "vae/wai/vae.safetensors", "category": "vae"},
        {
            "id": "@5d5a3604/checkpoints/WAI-Nsfw-Illustrious-17.safetensors",
            "category": "checkpoints",
        },
        {"id": "@5d5a3604/vae_approx/taesdxl.safetensors", "category": "vae_approx"},
        {
            "id": "diffusion_models/mystery_custom.safetensors",
            "category": "diffusion_models",
        },
    ]
    monkeypatch.setenv("DIFFUSIONHUB_PROFILES", "{}")
    monkeypatch.setenv("DIFFUSIONHUB_STATIC", str(main.ROOT.parent / "web" / "dist"))

    port = _free_port()
    config = uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(config)
    thread = Thread(target=srv.run, daemon=True)
    thread.start()
    try:
        until(lambda: srv.started)
        main.app.state.engine.interval = 0.05
        url = f"http://127.0.0.1:{port}"
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=_chrome_path())
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(url)
            expect(page.locator("#prompt")).to_be_visible(timeout=10000)

            # 1. Switch to dynamic WAI v17.0 checkpoint -> presets & DMD2/Lightning/TAESDXL must be available!
            page.locator("#model").select_option("recipe_wai-illustrious-v17")
            expect(page.locator(".presetRow")).to_be_visible()
            expect(page.locator(".presetBtn")).to_have_count(3)
            for idx in range(3):
                expect(page.locator(".presetBtn").nth(idx)).to_be_enabled()
            expect(page.locator("#decoder-mode")).to_contain_text("Встроенный VAE")

            # Click Balanced preset -> uses built-in VAE (no external vae override) + DMD2 4 steps
            page.locator(".presetBtn").nth(1).click()
            expect(page.locator("#steps")).to_have_value("4")
            expect(page.locator("#cfg")).to_have_value("1")

            # 2. Switch to unknown architecture -> MUST NOT show SDXL presets or apply DMD2!
            page.locator("#model").select_option("recipe_mystery-model")
            expect(page.locator(".presetRow")).to_have_count(0)

            # 3. Switch back to WAI v17.0, submit a job, check narrow-screen progress & timing breakdown!
            page.locator("#model").select_option("recipe_wai-illustrious-v17")
            page.locator(".presetBtn").nth(1).click()
            page.locator("#prompt").fill("Silver-haired knight portrait")
            server.phase = "sampling"
            page.locator("button.generate").click()
            expect(page.locator(".progress")).to_be_visible(timeout=8000)
            expect(page.locator(".progressHeader")).to_contain_text("Семплирование")
            expect(page.locator(".progressChip")).to_contain_text("Шаг 2 из 4")
            assert page.evaluate("document.body.scrollWidth") <= 390

            # Simulate nested preparing while sampling -> UI must stay on Семплирование with Step 2 of 4!
            server.phase = "preparing"
            time.sleep(0.2)
            expect(page.locator(".progressHeader")).to_contain_text("Семплирование")
            expect(page.locator(".progressChip")).to_contain_text("Шаг 2 из 4")

            # Complete job -> verify sent payload used ONLY model slot (built-in VAE, NO external vae!)
            server.phase = "completed"
            expect(page.locator(".resultbar")).to_be_visible(timeout=8000)
            sent = submissions(server)[-1]
            assert sent["model"]["recipe"] == "wai-illustrious-v17"
            assert sent["model"]["models"] == {
                "model": "@5d5a3604/checkpoints/WAI-Nsfw-Illustrious-17.safetensors"
            }
            assert "vae" not in sent["model"]["models"]

            # Expand timing breakdown on Generation page and check narrow width 390px
            toggle = page.locator(".timingToggle")
            expect(toggle).to_be_visible()
            toggle.click()
            expect(page.locator(".timingPanel")).to_be_visible()
            expect(page.locator(".timingPanel")).to_contain_text("Семплирование")
            expect(page.locator(".timingPanel")).to_contain_text("Ожидание в очереди")
            assert page.evaluate("document.body.scrollWidth") <= 390

            # Verify Gallery displays saved timings and allows repeat with v17 profile preserved
            page.locator('header nav.primaryNav a[href="#gallery"]').click()
            expect(page.locator(".tiles article")).to_have_count(1, timeout=8000)
            page.locator(".techDetails summary").click()
            expect(page.locator(".galleryTimings")).to_be_visible()
            expect(page.locator(".galleryTimings")).to_contain_text("Семплирование")

            browser.close()
    finally:
        srv.should_exit = True
        thread.join(timeout=10)
