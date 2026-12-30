import time

import pytest
from fastapi.testclient import TestClient

from tests.local import local_client

from . import auth, main
from .store import Store

PW = "temporary test password"
LOGIN = {"X-DH-CSRF": "login"}


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    store = Store(main.DATABASE)
    store.migrate()
    return store


def lan():
    return TestClient(
        main.app, base_url="https://hub.home.arpa", client=("192.168.3.8", 12345)
    )


def test_setup(store):
    with lan() as c:
        for path in ("/api/auth", "/api/config", "/api/monitor", "/api/events"):
            assert c.get(path).status_code == 403
        assert (
            c.post("/api/auth/login", json={"password": PW}, headers=LOGIN).status_code
            == 403
        )
    with local_client(main.app) as c:
        assert c.get("/api/config").is_success
        assert (
            c.get("/api/config", headers={"X-Forwarded-For": "192.168.0.2"}).status_code
            == 403
        )
        assert c.get("/api/config", headers={"Host": "site.invalid"}).status_code == 403
        assert (
            c.post("/api/jobs", headers={"Origin": "http://site.invalid"}).status_code
            == 403
        )
        auth.set_password(store, PW)
        assert c.get("/api/config").status_code == 401
    with TestClient(
        main.app, base_url="http://hub.home.arpa", client=("192.168.0.2", 80)
    ) as c:
        assert (
            c.post("/api/auth/login", headers=LOGIN, json={"password": PW}).status_code
            == 403
        )


def test_sessions(store):
    auth.set_password(store, PW)
    with lan() as c:
        for path in (
            "/api/jobs",
            "/api/jobs/123",
            "/api/jobs/123/image",
            "/api/events",
            "/api/auth/sessions",
            "/api/queue",
            "/api/config",
            "/api/gallery",
            "/api/monitor",
            *[
                "/api/gallery/123/" + suffix
                for suffix in ("thumb", "png", "clean", "json")
            ],
        ):
            assert c.get(path).status_code == 401
        assert c.post("/api/jobs").status_code == 401
        assert c.patch("/api/gallery/123").status_code == 401
        assert c.post("/api/auth/login", json={"password": PW}).status_code == 403
        result = c.post(
            "/api/auth/login", json={"password": PW, "remember": True}, headers=LOGIN
        )
        cookie = result.headers["set-cookie"]
        assert all(
            x in cookie
            for x in ["HttpOnly", "SameSite=strict", "Secure", "Max-Age=2592000"]
        )
        token = c.cookies[auth.COOKIE]
        with store.connect() as db:
            assert (
                db.execute("SELECT password_hash FROM owner")
                .fetchone()[0]
                .startswith("$argon2id$")
            )
            assert db.execute("SELECT digest FROM sessions").fetchone()[
                0
            ] == auth.digest(token)
        assert token not in c.get("/api/auth/sessions").text
        assert c.get("/api/config").is_success
    with lan() as c:
        c.cookies.set(auth.COOKIE, token)
        assert c.get("/api/config").is_success
        csrf = {"X-DH-CSRF": c.get("/api/auth").json()["csrf"]}
        assert c.post("/api/auth/logout").status_code == 403
        assert (
            c.post(
                "/api/auth/logout", headers=csrf | {"Origin": "https://evil.invalid"}
            ).status_code
            == 403
        )
        assert c.post("/api/auth/logout", headers=csrf).is_success
        assert (
            c.get(
                "/api/config", headers={"cookie": auth.COOKIE + "=" + token}
            ).status_code
            == 401
        )
        r = c.post("/api/auth/login", json={"password": PW}, headers=LOGIN)
        assert "Max-Age" not in r.headers["set-cookie"]
        with store.connect(write=True) as db:
            db.execute("UPDATE sessions SET expires=?", (time.time() - 1,))
        assert c.get("/api/queue").status_code == 401
        c.post("/api/auth/login", json={"password": PW}, headers=LOGIN)
        auth.set_password(store, PW + "2")
        assert c.get("/api/monitor").status_code == 401


def test_attempt_limit(store, caplog):
    auth.set_password(store, PW)
    with lan() as c:
        for i in range(6):
            r = c.post("/api/auth/login", json={"password": PW + "1"}, headers=LOGIN)
            assert r.status_code == (401 if i < 5 else 429)
            assert PW not in r.text and PW not in caplog.text
