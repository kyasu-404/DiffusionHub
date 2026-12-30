"""With ./dev running, execute uv run --locked python tests/browser.py."""

import shutil

from playwright.sync_api import sync_playwright


def exercise(page, width):
    page.goto("http://127.0.0.1:5173")
    page.get_by_text("Janku v5").wait_for()
    assert page.evaluate("document.body.scrollWidth") <= width
    page.locator("textarea").fill("Синий лес")
    page.get_by_text("Janku v5").click()
    page.get_by_text("Сгенерировать").click()
    page.wait_for_selector('progress:not([value="0"])', timeout=6000)
    if width < 850:
        assert page.locator("progress").bounding_box()["y"] < 844
    page.locator("img").wait_for(timeout=7000)
    page.get_by_text("EN", exact=True).click()
    with page.expect_download() as event:
        page.get_by_text("Download PNG").click()
    download = event.value
    assert download.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print(width, download.suggested_filename, "OK")


with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    for width in [1366, 375]:
        page = browser.new_page(viewport={"width": width, "height": 844})
        exercise(page, width)
        page.close()
    browser.close()
