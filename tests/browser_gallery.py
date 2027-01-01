"""Opt-in gallery checks on a private temporary data directory."""

import os
import re
import shutil
import socket
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from uuid import uuid4

import uvicorn
from playwright.sync_api import expect, sync_playwright

from backend import history, main
from backend.engine import Snapshot, landscape
from backend.profiles import Settings
from backend.store import Store
from backend.test_external import until


def populate(store):
    records = []
    for i in range(12):
        key = uuid4().hex
        snapshot = Snapshot.model_validate_json(
            main.snapshot("Северное сияние " + str(i), "wai" if i % 2 else "janku", i)
        ).model_copy(
            update={
                "size": (512, 384),
                "steps": 20,
                "settings": Settings(width=512, height=384, steps=20, cfg=5),
            }
        )
        store.image(key).write_bytes(landscape(snapshot))
        records.append(history.prepare(store, key, snapshot, 152))
    with store.connect(write=True) as db:
        for i in range(1000):
            r = records[i % 12]
            if i >= 12:
                new = r.model_copy(
                    update={"id": uuid4().hex, "prompt": "Горы " + str(i)}
                )
                store.image(new.id).hardlink_to(store.image(r.id))
                r = new
            history.index(db, r, False)


@contextmanager
def serve():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(main.app, log_level="warning", timeout_graceful_shutdown=2)
        )
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            until(lambda: server.started)
            yield url
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def test_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    monkeypatch.setenv("DIFFUSIONHUB_STATIC", "web/dist")
    store = Store(main.DATABASE)
    store.migrate()
    populate(store)
    with sync_playwright() as pw:
        exe = (
            os.getenv("PLAYWRIGHT_EXECUTABLE_PATH")
            or shutil.which("chromium")
            or shutil.which("google-chrome-stable")
        )
        browser = pw.chromium.launch(executable_path=exe)
        desktop = browser.new_page(viewport={"width": 1366, "height": 800})
        desktop.set_default_timeout(6500)
        requests = []
        desktop.on("request", lambda req: requests.append(req.url))
        with serve() as url:
            desktop.goto(url + "/#gallery")
            tiles = desktop.locator(".tile")
            expect(tiles).to_have_count(24)
            expect(desktop.locator(".pages")).to_contain_text("1 / 42")
            tiles.first.locator("img").evaluate("img=>img.decode()")
            assert not any(u.endswith(("/png", "/image")) for u in requests)
            assert 0 < len(list(store.thumbs.iterdir())) <= 24
            desktop.get_by_title("Вперёд").click()
            expect(desktop.locator(".pages")).to_contain_text("2 / 42")
            desktop.locator("input[type=search]").fill("Северное")
            expect(tiles).to_have_count(12)
            desktop.locator(".enlarge").first.click()
            expect(desktop.locator(".pswp")).to_be_visible()
            desktop.keyboard.press("ArrowRight")
            expect(desktop.locator(".pswp__counter")).to_have_text("2 / 12")
            desktop.locator(".pswp__button--arrow--prev").click()
            expect(desktop.locator(".pswp__counter")).to_have_text("1 / 12")
            desktop.locator(".pswp__button--zoom").click()
            expect(desktop.locator(".pswp")).to_have_class(
                re.compile(r".*pswp--zoomed-in.*")
            )
            desktop.keyboard.press("Escape")
            expect(desktop.locator(".pswp")).to_have_count(0)
            desktop.locator(".panelConfig summary").click()
            desktop.get_by_label("Технические сведения", exact=True).uncheck()
            expect(desktop.locator(".techDetails")).to_have_count(0)
            desktop.get_by_label("Компактный вид").check()
            desktop.locator(".panelConfig input[type=range]").fill("420")
            desktop.locator(".panelConfig summary").click()
            desktop.locator(".markImage").first.check()
            desktop.locator(".markImage").nth(1).check()
            with desktop.expect_download() as downloaded:
                desktop.get_by_text("ZIP", exact=True).click()
            from zipfile import ZipFile

            with ZipFile(downloaded.value.path()) as archive:
                assert len(archive.namelist()) == 2
            desktop.locator(".batchTools").get_by_text("В корзину").click()
            expect(tiles).to_have_count(10)
            desktop.locator(".notices").get_by_text("Отменить").click()
            expect(tiles).to_have_count(12)
            for i in range(2):
                desktop.locator(".choosePair").nth(i).click()
            slider = desktop.get_by_role("slider")
            slider.press("ArrowRight")
            expect(slider).to_have_value("51")
            desktop.locator(".comparison button").click()
            desktop.locator(".heart").first.click()
            expect(desktop.locator(".heart").first).to_have_attribute(
                "aria-pressed", "true"
            )
            desktop.locator("#collectionName").fill("Лето")
            desktop.locator("#collectionName").press("Enter")
            expect(
                desktop.locator(".galleryButtons").get_by_text("Лето")
            ).to_be_visible()
            desktop.get_by_title("В корзину").click()
            expect(tiles).to_have_count(11)
            desktop.get_by_label("Фильтр").select_option("trash")
            expect(tiles).to_have_count(1)
            desktop.get_by_title("Вернуть из корзины").click()
            expect(tiles).to_have_count(0)
            desktop.get_by_label("Фильтр").select_option("all")
            expect(tiles).to_have_count(12)
            for width in [1366, 390]:
                desktop.set_viewport_size({"width": width, "height": 844})
                desktop.evaluate("window.scrollTo(0,0)")
                if output := os.environ.get("DIFFUSIONHUB_SCREENSHOTS"):
                    desktop.screenshot(path=str(Path(output) / f"gallery-{width}.png"))
                assert desktop.evaluate("document.body.scrollWidth") <= width
            tiles.first.click()
            desktop.get_by_text("Восстановить параметры").click()
            expect(desktop.locator("#width")).to_have_value("512")
            expect(desktop.locator("#seed")).to_have_value("11")
            assert not desktop.request.get(url + "/api/queue").json()["jobs"]
            desktop.locator('a.navLink[href="#gallery"]').click()
            desktop.locator("input[type=search]").fill("Северное")
            expect(tiles).to_have_count(12)
            with desktop.expect_response("**/api/jobs") as sent:
                desktop.get_by_text("Повторить с тем же seed").click()
            assert sent.value.status == 202
            job = desktop.locator("[data-job]").first.get_attribute("data-job")
            expect(desktop.locator(".canvas img")).to_be_visible(timeout=9000)
            expect(desktop.locator(".resultTools")).to_contain_text("Новая вариация")
            desktop.locator(".resultTools").get_by_text("Копировать seed").click()
            expect(desktop.locator(".notices")).to_contain_text("Seed скопирован")
            desktop.locator(".resultTools").get_by_text("Увеличить").click()
            expect(desktop.locator("dialog")).to_be_visible()
            desktop.keyboard.press("Escape")
            before = desktop.request.get(url + "/api/jobs/" + job + "/image").body()
            desktop.close()
        browser.close()
        second = pw.chromium.launch(executable_path=exe)
        with serve() as url:
            page = second.new_page()
            page.goto(url + "/#gallery")
            expect(page.locator(".library h2").first).to_contain_text("1001")
            assert page.request.get(url + f"/api/gallery/{job}/png").body() == before
            expect(page.locator(".tile").first).to_contain_text("Seed 11")
            with page.expect_response("**/api/jobs") as sent:
                page.get_by_text("Новый seed").click()
            assert sent.value.request.post_data_json["seed"] is None
            page.close()
        second.close()
