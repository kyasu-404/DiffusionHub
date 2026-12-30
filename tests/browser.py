"""Run from repository root after building the web app."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:15173"


def client(browser, width):
    page = browser.new_page(viewport={"width": width, "height": 844})
    page.goto(URL)
    page.locator("form").get_by_text("Janku v5").wait_for()
    expect(page.get_by_text("Пауза", exact=True)).to_be_enabled()
    assert page.evaluate("document.body.scrollWidth") <= width
    return page


def exercise(browser, restart):
    first = client(browser, 1366)
    assert first.request.get(URL + "/api/queue").json()["jobs"] == [], (
        "Use an empty test directory"
    )
    second = client(browser, 375)
    first.locator("textarea").fill("Синий лес")
    first.get_by_text("Janku v5").click()
    first.locator("select").select_option("3")
    first.get_by_text("Сгенерировать").dblclick()
    for page in [first, second]:
        expect(page.locator("[data-job]")).to_have_count(3)
        page.wait_for_selector('progress:not([value="0"])', timeout=6000)
    first.close()
    second.get_by_text("Пауза", exact=True).click()
    expect(second.locator('[data-status="done"]')).to_have_count(1, timeout=6000)
    waiting = second.locator('[data-status="queued"]')
    expect(waiting).to_have_count(2)
    last = waiting.last.get_attribute("data-job")
    waiting.last.get_by_title("Выше").click()
    expect(waiting.first).to_have_attribute("data-job", last)
    second.get_by_text("Продолжить", exact=True).click()
    expect(second.locator('[data-status="running"]')).to_have_count(1)
    second.close()
    # No tabs or event streams remain while both jobs finish.
    time.sleep(8)
    mobile = client(browser, 375)
    expect(mobile.locator('[data-status="done"]')).to_have_count(3)
    assert (
        len(
            set(
                mobile.locator("[data-job]").evaluate_all(
                    "(els)=>els.map(e=>e.dataset.job)"
                )
            )
        )
        == 3
    )
    assert mobile.evaluate("document.body.scrollWidth") <= 375
    # Break an established SSE stream, then reconnect without a page reload.
    restart(mobile)
    expect(mobile.get_by_text("Пауза", exact=True)).to_be_enabled(timeout=10000)
    expect(mobile.locator('[data-status="done"]')).to_have_count(3)
    mobile.locator("textarea").fill("Закат")
    mobile.get_by_text("Сгенерировать").click()
    mobile.wait_for_selector('progress:not([value="0"])')
    assert mobile.locator("progress").bounding_box()["y"] < 844
    mobile.get_by_title("Отменить").click()
    expect(mobile.locator('[data-status="cancelled"]')).to_have_count(1)
    mobile.locator('[data-status="cancelled"]').get_by_title("Повторить").click()
    expect(mobile.locator('[data-status="running"]')).to_have_count(1)
    mobile.reload()
    expect(mobile.locator('[data-status="done"]')).to_have_count(4, timeout=7000)
    expect(mobile.locator("img")).to_have_count(1)
    mobile.get_by_text("EN", exact=True).click()
    with mobile.expect_download() as event:
        mobile.get_by_text("Download PNG").click()
    assert event.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print(
        "Two clients, double click, pause, reorder, all tabs closed, cancel, retry, reload, PNG OK"
    )


def wait_for(url, process):
    for _ in range(80):
        if process.poll() is not None:
            raise RuntimeError("Test server exited")
        try:
            with urlopen(url, timeout=1):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("Server startup timed out")


with tempfile.TemporaryDirectory() as root:
    api = "http://127.0.0.1:18000"
    env = {
        **os.environ,
        "DIFFUSIONHUB_TEST_API": api,
        "DIFFUSIONHUB_DATA": root,
        "DIFFUSIONHUB_MODE": "mock",
    }
    servers = []
    try:
        for args, url in [
            (
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.main:app",
                    "--port",
                    "18000",
                    "--log-level",
                    "warning",
                ],
                api,
            ),
            (["web/node_modules/.bin/vite", "preview", "web", "--port", "15173"], URL),
        ]:
            servers.append(subprocess.Popen(args, env=env))
            wait_for(url + "/api/config", servers[-1])
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which("chromium"))

            def restart(page):
                args = servers[0].args
                servers[0].kill()
                servers[0].wait(timeout=5)
                expect(
                    page.get_by_text("Восстанавливаем соединение с очередью…")
                ).to_be_visible(timeout=10000)
                servers[0] = subprocess.Popen(args, env=env)
                wait_for(api + "/api/config", servers[0])
                if page.locator(".banner button").is_visible():
                    page.locator(".banner button").click()

            exercise(browser, restart)
            browser.close()
    finally:
        for process in reversed(servers):
            process.terminate()
            process.wait(timeout=10)
