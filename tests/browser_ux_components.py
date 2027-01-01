"""End-to-end Playwright browser tests for UX improvements & smart model component selection."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from threading import Thread

import uvicorn
from playwright.sync_api import expect, sync_playwright

from backend import main
from backend.test_external import submissions, until

pytest_plugins = ["backend.test_external"]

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


def test_ux_tabs_monitor_server_aspect_duration_sse_gallery_and_history(tmp_path):
    static_dir = ROOT / "web" / "dist"
    assert (static_dir / "index.html").is_file(), "Build web/dist first"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "database.sqlite3"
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
            page.add_init_script("""window.completions = 0;
              addEventListener("dh-toast", e => {
                if(e.detail.message.startsWith("Генерация завершена")) window.completions++;
              });
              if(!location.hash) window.EventSource = class extends EventSource {
                constructor(url){ super(url); window.stream = this; }
              };""")
            page.goto(base)
            expect(page.locator("#prompt")).to_be_visible(timeout=10000)

            # 1. Persistent 4-tab navigation + queue indicator visible on ALL pages
            nav_links = page.locator("header nav.primaryNav a.navLink")
            expect(nav_links).to_have_count(4)
            expect(nav_links.nth(0)).to_have_attribute("aria-current", "page")
            expect(page.locator("header .queueIndicator")).to_be_visible()

            # 2. Compact monitor bar (GPU, temp, RAM, Swap) + expandable details
            expect(page.locator(".monitorStatus")).to_contain_text("GPU")
            expect(page.locator(".monitorStatus")).to_contain_text("RAM")
            expect(page.locator(".monitorStatus")).to_contain_text("Swap")
            page.locator(".monitorStatus").click()
            expect(page.locator(".metricGridCompact > div")).to_have_count(4)
            details = page.locator(".monitorDetails")
            expect(details).to_be_visible()
            assert not details.evaluate("el => el.open")
            details.locator("summary").click()
            assert details.evaluate("el => el.open")
            page.locator(".monitorStatus").click()

            # 3. Server page (#server) shows engines, models availability, and free disk space
            page.locator('header nav.primaryNav a[href="#server"]').click()
            expect(page.locator(".serverPage")).to_be_visible(timeout=10000)
            expect(page.locator(".serverPage")).to_contain_text("Версии движков")
            expect(page.locator(".serverPage")).to_contain_text("Свободное место")
            expect(page.locator(".serverPage")).to_contain_text("Доступность моделей")
            expect(page.locator("header .queueIndicator")).to_be_visible()

            # Verify mobile 390px has zero horizontal overflow
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.body.scrollWidth") <= 390
            page.set_viewport_size({"width": 1366, "height": 900})

            # 4. Aspect ratios and size independent of quality on Generation page
            page.locator('header nav.primaryNav a[href="#generate"]').click()
            expect(page.locator(".aspectBtn")).to_have_count(7)
            page.locator(".aspectBtn", has_text="9:16").click()
            expect(page.locator("#height")).to_have_value("1344")
            page.locator(".baseChoice select").select_option("768")
            page.locator(".presetBtn:enabled").first.click()
            expect(page.locator("#width")).to_have_value("576")
            expect(page.locator("#height")).to_have_value("1024")
            page.locator(".baseChoice select").select_option("1024")
            page.locator(".aspectBtn", has_text="16:9").click()
            expect(page.locator("#width")).to_have_value("1344")
            expect(page.locator("#height")).to_have_value("768")
            expect(page.locator(".aspectBtn", has_text="16:9")).to_have_attribute(
                "aria-pressed", "true"
            )
            page.locator(".aspectBtn", has_text="2:3").click()
            expect(page.locator("#width")).to_have_value("832")

            # 5. Generate image & verify duration summary under result and in Queue
            page.locator("#prompt").fill("Alpine cabin under northern lights")
            page.locator("button.generate").click()
            expect(page.locator(".queue li[data-status='done']")).to_have_count(
                1, timeout=15000
            )
            expect(page.locator(".notices")).to_contain_text("Генерация завершена")
            page.evaluate("window.stream.dispatchEvent(new Event('error'))")
            page.wait_for_function("window.stream.readyState === EventSource.OPEN")
            expect(page.locator(".notices")).not_to_contain_text(
                "Генерация завершена", timeout=6500
            )
            assert page.evaluate("window.completions") == 1
            expect(page.locator(".resultMetaLine")).to_contain_text("832×")
            expect(page.locator(".resultMetaLine")).to_contain_text("с")
            expect(
                page.locator(".queue li[data-status='done'] .entry span")
            ).to_contain_text("Готово ·")
            job_id = page.locator(".queue li").first.get_attribute("data-job")

            # 6. Open Gallery, verify thumbnail size toggle, collapsible technical details,
            #    and SSE auto-refresh while staying on #gallery!
            page.locator('header nav.primaryNav a[href="#gallery"]').click()
            expect(page.locator(".tiles article")).to_have_count(1, timeout=10000)
            tech = page.locator(".techDetails")
            expect(tech).to_be_visible()
            assert not tech.evaluate("el => el.open")
            tech.locator("summary").click()
            assert tech.evaluate("el => el.open")

            btn_l = page.locator(".thumbSizeGroup").get_by_role(
                "button", name="L", exact=True
            )
            btn_l.click()
            expect(btn_l).to_have_attribute("aria-pressed", "true")
            assert (
                page.locator(".tiles").evaluate(
                    "el => el.style.getPropertyValue('--thumb-size')"
                )
                == "270px"
            )

            # Submit a second job via API while user stays on #gallery -> SSE must auto-refresh Gallery!
            submit_res = page.request.post(
                base + "/api/jobs",
                headers={"Idempotency-Key": "sse-gallery-test-1", "X-DH-CSRF": "local"},
                data={"prompt": "SSE auto refresh flower", "profile": "wai"},
            )
            assert submit_res.status == 202
            expect(page.locator(".tiles article")).to_have_count(2, timeout=15000)

            # 7. Trash first image in Gallery -> /api/jobs/{id}/image returns 404, Queue marks deleted
            page.locator(".tiles article").last.locator(".tile").click()
            page.get_by_title("В корзину").click()
            expect(page.locator(".tiles article")).to_have_count(1, timeout=10000)
            assert page.request.get(f"{base}/api/jobs/{job_id}/image").status == 404

            # Switch to Trash and permanently delete via Empty Trash
            page.get_by_label("Фильтр").select_option("trash")
            expect(page.locator(".tiles article")).to_have_count(1, timeout=10000)
            page.once("dialog", lambda d: d.accept())
            page.get_by_role("button", name="Очистить корзину").click()
            expect(page.locator(".tiles article")).to_have_count(0, timeout=10000)

            # 8. Clear generation history in Queue -> queue list empties while Gallery retains remaining image!
            page.locator('header nav.primaryNav a[href="#generate"]').click()
            expect(page.locator(".queue li")).to_have_count(1, timeout=10000)
            page.get_by_role("button", name="Очистить историю").click()
            expect(page.locator(".queue li")).to_have_count(0, timeout=10000)
            page.locator('header nav.primaryNav a[href="#gallery"]').click()
            expect(page.locator(".tiles article")).to_have_count(1, timeout=10000)

            # 9. Verify EN localization switch works cleanly across tabs
            page.locator(".langs button", has_text="EN").click()
            expect(
                page.locator('header nav.primaryNav a[href="#server"]')
            ).to_contain_text("Server")
            page.locator('header nav.primaryNav a[href="#server"]').click()
            expect(page.locator(".serverPage")).to_contain_text("Engine versions")
            expect(page.locator(".serverPage")).to_contain_text("Free disk space")
            expect(page.locator(".serverPage")).to_contain_text("Model availability")

            # Inject a long decoder phase with different browser/server clocks.
            page.set_viewport_size({"width": 375, "height": 844})
            page.add_init_script("""{
              const Real = window.EventSource;
              window.EventSource = class extends EventTarget {
                constructor(url) {
                  super();
                  if (url !== "/api/events") return new Real(url);
                  window.feed = this;
                  setTimeout(() => this.emit(), 20);
                }
                close() {}
                emit() {
                  const job = {id:"00000000000000000000000000000000", seed:42,
                    mode:"managed", model:"Qwen", prompt:"fixture", size:[1024,1024],
                    status:"running", progress:45, stage:"decoding", can_cancel:1,
                    startedAt:500, stageStartedAt:900, serverTime:1000, stageEndsAt:1013,
                    readyAt:1015, queueWaitSec:7};
                  this.onmessage({data:JSON.stringify({paused:false,jobs:[job]})});
                }
              };
            }""")
            page.goto(base + "/?eta=fixture#generate")
            for selector in (".progressStats", ".queue li"):
                expect(page.locator(selector)).to_contain_text("Stage remaining")
                expect(page.locator(selector)).to_contain_text("Until ready")
                expect(page.locator(selector)).to_contain_text("Queue wait")
            page.locator(".langs button", has_text="RU").click()
            expect(page.locator(".progressStats")).to_contain_text("До готовности")
            expect(page.locator(".queue li")).to_contain_text("До конца этапа")
            assert page.evaluate("document.body.scrollWidth") <= 375

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_smart_component_selection_ui_filtering_override_and_restore(
    server, monkeypatch
):
    """Browser check on external sd-server fixture with mixed Qwen + SDXL + mmproj files."""
    server.caps.update(
        samplers=["euler", "lcm"],
        schedulers=["discrete"],
        loras=[
            {"path": "chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors"},
            {"path": "@5d5a3604/dmd2_sdxl_4step_lora_fp16.safetensors"},
        ],
    )
    server.recipes = [
        {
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
                    "label": "Qwen 3 VL 8B Text Encoder",
                },
                {
                    "id": "llm_vision",
                    "required": False,
                    "categories": ["text_encoders", "clip_vision"],
                },
                {"id": "vae", "required": False, "categories": ["vae"]},
                {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
            ],
            "required_any": [["vae", "tae"]],
            "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg_scale": 1},
            "effective_features": {
                "lora": True,
                "vae_tiling": True,
                "flow_shift": True,
            },
        },
        {
            "id": "wai-sdxl-flex",
            "name": "WAI SDXL",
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
            "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 5},
            "effective_features": {"lora": True, "vae_tiling": True, "clip_skip": True},
        },
    ]
    server.files = [
        {
            "id": "diffusion_models/qwen-image-2.1-omni-v0.2-Q4_K_M.gguf",
            "category": "diffusion_models",
        },
        {
            "id": "diffusion_models/wai/unet.safetensors",
            "category": "diffusion_models",
        },
        {
            "id": "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "category": "text_encoders",
        },
        {
            "id": "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            "category": "text_encoders",
        },
        {
            "id": "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "category": "text_encoders",
        },
        {"id": "text_encoders/wai/clip_l.safetensors", "category": "text_encoders"},
        {"id": "text_encoders/wai/clip_g.safetensors", "category": "text_encoders"},
        {"id": "vae/qwen_image_2.1_vae_bf16.safetensors", "category": "vae"},
        {"id": "vae/wai/vae.safetensors", "category": "vae"},
        {"id": "@abc123/vae_approx/taeqi2_1.safetensors", "category": "vae_approx"},
        {"id": "@abc123/vae_approx/taesdxl.safetensors", "category": "vae_approx"},
    ]
    monkeypatch.setenv("DIFFUSIONHUB_PROFILES", "{}")
    monkeypatch.setenv("DIFFUSIONHUB_STATIC", "web/dist")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        api = uvicorn.Server(
            uvicorn.Config(main.app, log_level="warning", timeout_graceful_shutdown=3)
        )
        thread = Thread(target=api.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            until(lambda: api.started)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=_chrome_path())
                page = browser.new_page(viewport={"width": 1366, "height": 900})
                page.goto(url)
                expect(page.locator("#prompt")).to_be_visible(timeout=10000)

                # Select Qwen: auto-selects ALL compatible components without manual setup!
                page.locator("#model").select_option("qwen")
                page.locator("summary").first.click()
                expect(page.locator("#slot-llm")).to_have_value(
                    "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
                )
                expect(page.locator("#slot-llm_vision")).to_have_value(
                    "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
                )
                expect(page.locator("#slot-vae")).to_have_value(
                    "vae/qwen_image_2.1_vae_bf16.safetensors"
                )
                # By default, mmproj and Qwen3-4B are NOT offered in #slot-llm!
                llm_vals = page.locator("#slot-llm option").evaluate_all(
                    "els => els.map(e => e.value).filter(Boolean)"
                )
                assert llm_vals == ["text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf"]
                # Readable label has quantization and Recommended star, no raw category path
                llm_text = page.locator(
                    "#slot-llm option[value='text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf']"
                ).inner_text()
                assert "text_encoders/" not in llm_text
                assert "Q4_K_M" in llm_text
                assert "Рекомендуется" in llm_text

                # Enable "Show all components" -> warning banner appears, incompatible options revealed
                page.locator("#show-all-components").check()
                expect(page.locator(".incompatBanner").first).to_be_visible()
                page.locator("#slot-llm").select_option(
                    "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
                )
                expect(page.locator(".incompatBanner.danger")).to_contain_text("mmproj")

                # Persists per model across reload!
                page.reload()
                expect(page.locator("#slot-llm")).to_have_value(
                    "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf", timeout=10000
                )

                # Restore recommended cleanly restores compatible components and clears warning
                page.get_by_role("button", name="Восстановить рекомендуемые").click()
                expect(page.locator("#slot-llm")).to_have_value(
                    "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
                )
                expect(page.locator("#show-all-components")).not_to_be_checked()
                expect(page.locator(".incompatBanner")).to_have_count(0)

                # User can just type a prompt and generate immediately!
                page.locator("#prompt").fill("Cyberpunk street in rain")
                page.locator("button.generate").click()
                until(lambda: len(submissions(server)) == 1)
                body = submissions(server)[0]
                assert (
                    body["model"]["models"]["llm"]
                    == "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
                )
                assert (
                    body["model"]["models"]["llm_vision"]
                    == "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
                )
                assert (
                    body["lora"][0]["path"]
                    == "chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors"
                )

                browser.close()
        finally:
            api.should_exit = True
            thread.join(timeout=10)


def test_preset_honesty_and_dynamic_llm_vision_pair(server, monkeypatch):
    """P2-8 & P2-5 browser test: TAE-only disables Full VAE presets, Lightning-only label is honest."""
    server.caps.update(
        samplers=["euler", "euler_a", "lcm"],
        schedulers=["discrete", "sgm_uniform"],
        loras=[
            {"path": "sdxl_lightning_8step_lora.safetensors"},
        ],
    )
    server.recipes = [
        {
            "id": "wai-sdxl-flex",
            "name": "WAI SDXL",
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
            "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 5},
            "effective_features": {"lora": True, "vae_tiling": True, "clip_skip": True},
        },
    ]
    # Only TAE (NO Full VAE!) + ONLY Lightning LoRA (NO DMD2!)
    server.files = [
        {
            "id": "diffusion_models/wai/unet.safetensors",
            "category": "diffusion_models",
        },
        {"id": "text_encoders/wai/clip_l.safetensors", "category": "text_encoders"},
        {"id": "text_encoders/wai/clip_g.safetensors", "category": "text_encoders"},
        {"id": "@abc123/vae_approx/taesdxl.safetensors", "category": "vae_approx"},
    ]
    monkeypatch.setenv("DIFFUSIONHUB_PROFILES", "{}")
    monkeypatch.setenv("DIFFUSIONHUB_STATIC", "web/dist")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        api = uvicorn.Server(
            uvicorn.Config(main.app, log_level="warning", timeout_graceful_shutdown=3)
        )
        thread = Thread(target=api.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            until(lambda: api.started)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=_chrome_path())
                page = browser.new_page(viewport={"width": 1366, "height": 900})
                page.goto(url)
                expect(page.locator("#prompt")).to_be_visible(timeout=10000)

                # Quality & Balanced require Full VAE -> MUST be disabled when only TAE exists!
                quality_btn = page.locator(".presetBtn").nth(0)
                balanced_btn = page.locator(".presetBtn").nth(1)
                speed_btn = page.locator(".presetBtn").nth(2)
                expect(quality_btn).to_be_disabled()
                expect(balanced_btn).to_be_disabled()
                expect(quality_btn).to_contain_text("Требуется полноценный VAE")

                # Speed preset MUST honestly advertise Lightning 8 steps (NOT DMD2 4 steps!)
                expect(speed_btn).to_be_enabled()
                expect(speed_btn).to_contain_text("TAESDXL")
                expect(speed_btn).to_contain_text("Lightning")
                expect(speed_btn).to_contain_text("8 ш.")
                assert "DMD2" not in speed_btn.inner_text()

                speed_btn.click()
                expect(page.locator("#steps")).to_have_value("8")
                expect(speed_btn).to_have_attribute("aria-pressed", "true")

                browser.close()
        finally:
            api.should_exit = True
            thread.join(timeout=10)
