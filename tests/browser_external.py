"""Opt-in Chromium check against the local HTTP fixture and built frontend."""

import shutil
import socket
from threading import Thread

import uvicorn
from fastapi.staticfiles import StaticFiles
from playwright.sync_api import expect, sync_playwright

from backend import main
from backend.test_external import submissions, until

pytest_plugins = ["backend.test_external"]


def test_external_ui(server, monkeypatch):
    server.caps.update(samplers=["euler", "dpm++2m"], schedulers=["discrete", "karras"])
    server.recipes[0]["slots"].append(
        {"id": "vae", "required": False, "categories": ["vae"]}
    )
    server.recipes[0]["effective_features"] = {
        "clip_skip": True,
        "vae_tiling": True,
        "lora": True,
    }
    server.files.append({"id": "fixture-vae", "category": "vae"})
    server.features["cancel_generating"] = False
    monkeypatch.setattr(main.app.router, "routes", list(main.app.router.routes))
    main.app.mount("/", StaticFiles(directory="web/dist", html=True))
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
                browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
                page = browser.new_page(viewport={"width": 390, "height": 844})
                requests = []
                page.on("request", lambda req: requests.append(req.url))
                page.goto(url)
                expect(page.locator(".banner")).to_contain_text("поддержку отмены")
                expect(page.locator("form .profile")).to_have_count(1)
                page.set_default_timeout(5000)
                model = page.locator("#model")
                prompt = page.locator("#prompt")
                prompt.fill("Лес")
                page.locator("#negative").fill("туман")
                for name, value in {
                    "width": "832",
                    "height": "1152",
                    "cfg": "6.5",
                    "seed": "0",
                    "steps": "26",
                }.items():
                    page.locator("#" + name).fill(value)
                page.locator("#sampler").select_option("dpm++2m")
                page.locator("#scheduler").select_option("karras")
                page.locator("summary").first.click()
                page.locator("#slot-vae").select_option("fixture-vae")
                page.get_by_text("Добавить", exact=True).click()
                page.get_by_label("LoRA 1", exact=True).select_option(
                    "fast.safetensors"
                )
                page.get_by_label("Вес LoRA 1").fill("0.75")
                page.locator("summary").last.click()
                page.locator("#clip_skip").fill("2")
                page.locator("#tiling").check()
                model.select_option("janku")
                expect(prompt).to_have_value("")
                prompt.fill("Озеро")
                model.select_option("dmd2")
                expect(page.locator(".launch .warning")).to_contain_text("LoRA")
                expect(page.locator(".generate")).to_be_disabled()
                model.select_option("janku")
                expect(prompt).to_have_value("Озеро")
                model.select_option("wai")
                page.reload()
                expect(prompt).to_have_value("Лес")
                expect(page.locator("#seed")).to_have_value("0")
                loras = server.caps.pop("loras")
                with page.expect_response("**/api/jobs") as rejected:
                    page.get_by_text("Сгенерировать").click()
                assert rejected.value.status == 422 and not submissions(server)
                expect(page.locator(".launch .warning")).to_contain_text("LoRA")
                server.caps["loras"] = loras
                page.get_by_text("Сгенерировать").click()
                expect(page.locator(".canvas")).to_contain_text("Подготовка")
                expect(page.get_by_title("Отменить")).to_have_count(0)
                (body,) = submissions(server)
                assert [
                    body[k]
                    for k in (
                        "width",
                        "height",
                        "seed",
                        "prompt",
                        "negative_prompt",
                        "clip_skip",
                    )
                ] == [832, 1152, 0, "Лес", "туман", 2]
                assert body["model"]["models"]["vae"] == "fixture-vae"
                assert body["lora"] == [
                    {
                        "multiplier": 0.75,
                        "path": "fast.safetensors",
                        "is_high_noise": False,
                    }
                ]
                assert body["sample_params"] == {
                    "sample_steps": 26,
                    "sample_method": "dpm++2m",
                    "scheduler": "karras",
                    "guidance": {"txt_cfg": 6.5},
                }
                assert body["vae_tiling_params"]["enabled"]
                server.phase = "sampling"
                expect(page.locator(".canvas")).to_contain_text("50%")
                server.phase = "completed"
                expect(page.locator("img")).to_have_count(1)
                assert "DEMO" not in page.locator("body").inner_text()
                assert (
                    page.locator("a[download]")
                    .get_attribute("download")
                    .startswith("image-")
                )
                server.caps["loras"] = []
                server.files.clear()
                page.goto(url + "/#gallery")
                page.reload()
                expect(page.locator(".info")).to_contain_text("fast.safetensors")
                page.get_by_text("Сопоставить файлы").click()
                expect(page.locator(".launch .warning")).to_contain_text("LoRA")
                expect(page.locator(".generate")).to_be_disabled()
                assert len(submissions(server)) == 1
                server.errors["capabilities"] = 401
                page.reload()
                expect(page.locator(".banner")).to_contain_text("401")
                expect(page.locator("form .profile")).to_have_count(0)
                assert all(request.startswith(url + "/") for request in requests)
                browser.close()
        finally:
            api.should_exit = True
            thread.join(timeout=10)
