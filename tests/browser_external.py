"""Opt-in Chromium check against the local HTTP fixture and built frontend."""

import shutil
import socket
from threading import Thread

import uvicorn
from fastapi.staticfiles import StaticFiles
from playwright.sync_api import expect, sync_playwright

from backend import main
from backend.test_external import until

pytest_plugins = ["backend.test_external"]


def test_external_ui(server, monkeypatch):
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
                page = browser.new_page(viewport={"width": 375, "height": 844})
                requests = []
                page.on("request", lambda req: requests.append(req.url))
                page.goto(url)
                expect(page.locator(".banner")).to_contain_text("поддержку отмены")
                expect(page.locator("form .profile")).to_have_count(1)
                page.locator("textarea").fill("Лес")
                page.get_by_text("Сгенерировать").click()
                expect(page.locator(".canvas")).to_contain_text("Подготовка")
                expect(page.get_by_title("Отменить")).to_have_count(0)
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
                server.errors["capabilities"] = 401
                page.reload()
                expect(page.locator(".banner")).to_contain_text("401")
                expect(page.locator("form .profile")).to_have_count(0)
                assert all(request.startswith(url + "/") for request in requests)
                browser.close()
        finally:
            api.should_exit = True
            thread.join(timeout=10)
