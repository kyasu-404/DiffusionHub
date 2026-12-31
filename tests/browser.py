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
    page.locator("#model").wait_for()
    expect(page.get_by_text("Пауза", exact=True)).to_be_enabled()
    assert page.evaluate("document.body.scrollWidth") <= width
    return page


def layout(browser):
    from pathlib import Path

    output = os.getenv("DIFFUSIONHUB_SCREENSHOTS")
    if output:
        Path(output).mkdir(parents=True, exist_ok=True)
    for width, height, scale in [(1366, 768, 1), (390, 844, 1), (2048, 1152, 1.25)]:
        page = browser.new_page(
            viewport={"width": width, "height": height}, device_scale_factor=scale
        )
        page.goto(URL)
        page.locator("#model").wait_for()
        page.evaluate("document.fonts.ready")
        if scale > 1:
            page.get_by_title("Светлая тема").click()
            expect(page.locator("html")).to_have_attribute("data-theme", "light")
        page.locator("#model").focus()
        page.keyboard.press("Tab")
        assert page.evaluate('document.activeElement.matches(":focus-visible")')
        page.locator("#prompt").fill(
            "Тихое озеро в горах, сосновый лес и тёплый свет на закате"
        )
        page.locator("#seed").fill("483702")
        page.locator("#width").fill("1344")
        page.locator("#height").fill("768")
        page.locator("#negative").fill("размытие, шум")
        if width == 1366:
            page.locator("#prompt").press("Control+Enter")
            expect(page.locator(".resultbar")).to_contain_text("483702", timeout=8000)
        expect(page.locator(".canvas img")).to_be_visible(timeout=7000)
        page.locator(".canvas img").evaluate("img=>img.decode()")
        assert page.locator(".canvas img").evaluate(
            "img=>img.naturalWidth===1344 && img.naturalHeight===768"
        )
        page.evaluate("window.scrollTo(0,0)")
        assert page.evaluate("document.body.scrollWidth") <= width
        expect(page.locator(".generate")).to_be_in_viewport(ratio=1)
        if output:
            page.screenshot(path=f"{output}/{width}.png")
            if width == 390:
                page.screenshot(path=f"{output}/390-full.png", full_page=True)
        if height >= 768:
            page.locator("summary").last.evaluate(
                "el => el.scrollIntoView({block: 'center'})"
            )
            expect(page.locator("summary").last).to_be_in_viewport(ratio=1)
            assert page.locator("summary").last.evaluate(
                "el=>el.getBoundingClientRect().bottom<=document.querySelector('.launch').getBoundingClientRect().top+1"
            )
            page.evaluate("window.scrollTo(0, 0)")
        page.locator("summary").first.click()
        page.locator("summary").last.click()
        assert page.evaluate("document.body.scrollWidth") <= width
        page.get_by_text("Сбросить", exact=True).click()
        expect(page.locator("#width")).to_have_value("1024")
        expect(page.locator("#seed")).to_have_value("")
        expect(page.locator("#prompt")).not_to_have_value("")
        page.close()
        print("layout OK", width, height, scale)


def exercise(browser, restart):
    first = client(browser, 1366)
    assert first.request.get(URL + "/api/queue").json()["jobs"] == [], (
        "Use an empty test directory"
    )
    second = client(browser, 375)
    first.locator("#model").select_option("janku")
    first.locator("#prompt").fill("Синий лес")
    first.locator("#count").select_option("3")
    first.get_by_text("Сгенерировать").dblclick()
    for page in [first, second]:
        expect(page.locator("[data-job]")).to_have_count(3)
        page.wait_for_selector(
            '[role="progressbar"][aria-valuenow]:not([aria-valuenow="0"])',
            timeout=6000,
        )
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
    mobile.locator("#prompt").fill("Закат")
    mobile.get_by_text("Сгенерировать").click()
    mobile.wait_for_selector(
        '[role="progressbar"][aria-valuenow]:not([aria-valuenow="0"])',
        timeout=6000,
    )
    assert mobile.locator('[role="progressbar"]').bounding_box()["y"] < 844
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
            browser = pw.chromium.launch(
                executable_path=(
                    os.getenv("PLAYWRIGHT_EXECUTABLE_PATH")
                    or shutil.which("chromium")
                    or shutil.which("google-chrome-stable")
                )
            )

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
            layout(browser)
            browser.close()
    finally:
        for process in reversed(servers):
            process.terminate()
            process.wait(timeout=10)
