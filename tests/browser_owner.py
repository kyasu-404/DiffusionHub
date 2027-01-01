"""Opt-in loopback TLS test. Pass an nginx binary, no system service is touched."""

import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def exercise(root, url, password):
    with sync_playwright() as pw:

        def open_device(device, width=1366):
            ctx = pw.chromium.launch_persistent_context(
                str(root / device),
                executable_path=os.getenv("PLAYWRIGHT_EXECUTABLE_PATH")
                or shutil.which("chromium")
                or shutil.which("google-chrome-stable"),
                ignore_https_errors=True,
                viewport={"width": width, "height": 844},
            )
            ctx.set_default_timeout(8500)
            page = ctx.pages[0]
            page.goto(url)
            return page

        def login(page, remember):
            page.locator("input[type=password]").fill(password)
            if remember:
                page.locator("input[name=remember]").check()
            page.get_by_text("Войти", exact=True).click()
            expect(page.locator("#model")).to_be_visible()
            cookie = next(
                c for c in page.context.cookies() if c["name"] == "dh_session"
            )
            assert (
                cookie["httpOnly"]
                and cookie["secure"]
                and cookie["sameSite"] == "Strict"
            )
            assert (cookie["expires"] > 0) == remember

        first = open_device("owner")
        login(first, True)
        first.locator("#prompt").fill("Лес")
        first.locator(".generate").click()
        job = first.locator("[data-job]").first.get_attribute("data-job")
        expect(first.locator(".canvas img")).to_be_visible(timeout=12000)
        first.context.close()
        first = open_device("owner")
        expect(first.locator(".canvas img")).to_be_visible()
        assert (
            first.request.get(url + "/api/jobs/" + job).json()["peaks"]["available"] > 0
        )
        first.locator(".monitorStatus").click()
        expect(first.locator(".metricsPanel")).to_contain_text("Нет данных")
        expect(first.locator(".metricsPanel")).to_contain_text("Минимум")
        if output := os.environ.get("DIFFUSIONHUB_SCREENSHOTS"):
            first.screenshot(path=str(Path(output) / "monitor.png"))
        first.locator(".monitorStatus").click()
        second = open_device("phone", 390)
        for route in [
            "/api/config",
            "/api/events",
            "/api/queue",
            "/api/jobs/" + job,
            "/api/jobs/" + job + "/image",
            "/api/monitor",
            *[
                "/api/gallery/" + job + "/" + kind
                for kind in ("thumb", "png", "json", "clean")
            ],
        ]:
            assert second.request.get(url + route).status == 401, route
        login(second, False)
        second.close()
        second.context.close()
        second = open_device("phone", 390)
        expect(second.locator("input[type=password]")).to_be_visible()
        login(second, False)
        second.reload()
        expect(second.locator("#model")).to_be_visible()
        peer = second.context.new_page()
        peer.goto(url)
        expect(peer.locator("#model")).to_be_visible()
        peer.close()
        second.locator(".monitorStatus").click()
        expect(second.locator(".metricsPanel")).to_be_visible()
        assert second.evaluate("document.body.scrollWidth") <= 390
        if output := os.environ.get("DIFFUSIONHUB_SCREENSHOTS"):
            second.screenshot(path=str(Path(output) / "monitor-mobile.png"))
        second.locator(".monitorStatus").click()
        second.evaluate("""() => {window.revoked=false;const s=new EventSource('/api/events');
          s.addEventListener('revoked',()=>{window.revoked=true;s.close()});
          s.onmessage=()=>window.streaming=true}""")
        second.wait_for_function("window.streaming")
        first.locator(".account>button").click()
        # Closing a session-only browser clears its cookie, leaving the server
        # record alive. Revoke the device holding the active SSE connection.
        url_sessions = url + "/api/auth/sessions"
        phone = next(
            s["id"] for s in second.request.get(url_sessions).json() if s["current"]
        )
        sessions = first.request.get(url_sessions).json()
        row = next(i for i, s in enumerate(sessions) if s["id"] == phone)
        first.locator(".sessionList .device").nth(row).get_by_text(
            "Отозвать", exact=True
        ).click()
        second.wait_for_function("window.revoked")
        expect(second.locator("input[type=password]")).to_be_visible()
        assert second.request.get(url + "/api/gallery/" + job + "/thumb").status == 401
        first.get_by_text("Выйти", exact=True).click()
        expect(first.locator("input[type=password]")).to_be_visible()
        assert first.request.get(url + "/api/config").status == 401
        first.context.close()
        second.close()
        second.context.close()
        print(
            "TLS, cookies, browser restart, private media, monitoring, SSE revocation, logout OK"
        )


def run(root, nginx):
    api, https = port(), port()
    source = (
        Path("deploy/nginx-lan.conf")
        .read_text()
        .replace("192.168.1.50:443", "127.0.0.1:" + https)
        .replace("192.168.1.0/24", "127.0.0.1")
        .replace("127.0.0.1:8000", "127.0.0.1:" + api)
        .replace("/srv/diffusionhub/web/dist", str(Path("web/dist").resolve()))
        .replace("/etc/nginx/tls", str(root))
    )
    (root / "nginx.conf").write_text(
        """pid nginx.pid;
    error_log stderr warn;
    events {}
    http {
      access_log off;
      types {text/html html; text/css css; application/javascript js; font/woff2 woff2;}
      client_body_temp_path body;
      proxy_temp_path proxy;
      fastcgi_temp_path fastcgi;
      scgi_temp_path scgi;
      uwsgi_temp_path uwsgi;
    """
        + source
        + "}"
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-subj",
            "/CN=localhost",
            "-days",
            "1",
            "-keyout",
            "diffusionhub.key",
            "-out",
            "diffusionhub.crt",
        ],
        cwd=root,
        check=True,
        stderr=subprocess.DEVNULL,
    )
    args = [nginx, "-p", str(root), "-c", str(root / "nginx.conf"), "-e", "stderr"]
    subprocess.run([*args, "-t"], check=True)
    env = {
        **os.environ,
        "DIFFUSIONHUB_DATA": str(root / "data"),
        "DIFFUSIONHUB_MODE": "mock",
    }
    password = secrets.token_urlsafe(24)
    subprocess.run(
        [sys.executable, "-m", "backend.password"],
        input=(password + "\n") * 2,
        text=True,
        capture_output=True,
        start_new_session=True,
        check=True,
        env=env,
    )
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--port",
            api,
            "--no-access-log",
            "--timeout-graceful-shutdown",
            "2",
        ],
        env=env,
    )
    proxy = subprocess.Popen([*args, "-g", "daemon off;"])
    try:
        for _ in range(60):
            try:
                with urlopen("http://127.0.0.1:" + api + "/api/auth", timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        exercise(root, "https://127.0.0.1:" + https, password)
    finally:
        for proc in (proxy, server):
            proc.terminate()
            proc.wait(timeout=8)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), sys.argv[1])
