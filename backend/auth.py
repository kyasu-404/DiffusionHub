"""One owner. Only opaque, random session credentials leave the server."""

import hashlib
import ipaddress
import json
import os
import secrets
import time
from threading import BoundedSemaphore

from argon2 import PasswordHasher, Type
from argon2.exceptions import VerificationError
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

router = APIRouter(prefix="/api/auth")
hasher = PasswordHasher(type=Type.ID, time_cost=3, memory_cost=65536, parallelism=2)
COOKIE = "dh_session"
WINDOW = 300
password_slots = BoundedSemaphore(2)


def set_password(store, password):
    if not 12 <= len(password) <= 1024:
        raise ValueError("Password must contain 12–1024 characters")
    encoded = hasher.hash(password)
    with store.connect(write=True) as db:
        db.execute("INSERT OR REPLACE INTO owner VALUES(1,?)", (encoded,))
        db.execute("DELETE FROM sessions")
        db.execute("DELETE FROM login_attempts")


def loopback(host):
    try:
        addr = ipaddress.ip_address(host)
        return (getattr(addr, "ipv4_mapped", None) or addr).is_loopback
    except ValueError:
        return False


def _lan_http_enabled() -> bool:
    return os.getenv("DIFFUSIONHUB_LAN_HTTP", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _private_addr(host: str | None):
    if not host:
        return None
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return None
    addr = getattr(addr, "ipv4_mapped", None) or addr
    if (
        addr.is_global
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_reserved
        or addr.is_link_local
        or not (addr.is_private or addr.is_loopback)
    ):
        return None
    return addr


def _lan_networks():
    raw = os.getenv("DIFFUSIONHUB_LAN_SUBNETS", "").strip()
    if not raw:
        return (
            ipaddress.ip_network("10.0.0.0/8"),
            ipaddress.ip_network("172.16.0.0/12"),
            ipaddress.ip_network("192.168.0.0/16"),
            ipaddress.ip_network("fc00::/7"),
        )
    nets = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            net = ipaddress.ip_network(item, strict=False)
        except ValueError:
            continue
        if (
            net.prefixlen == 0
            or net.is_global
            or net.is_multicast
            or net.is_unspecified
            or net.is_link_local
            or not net.is_private
        ):
            continue
        nets.append(net)
    return tuple(nets)


def _lan_host_ok(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost" or _private_addr(host) is not None:
        return True
    lowered = host.lower().rstrip(".")
    return "." not in lowered or lowered.endswith((".local", ".lan", ".home.arpa"))


def lan_http_allowed(client: str, host: str | None, headers) -> bool:
    if not _lan_http_enabled():
        return False
    if any(
        key in headers
        for key in (
            "forwarded",
            "x-forwarded-for",
            "x-real-ip",
            "x-forwarded-host",
            "x-forwarded-proto",
        )
    ):
        return False
    addr = _private_addr(client)
    if addr is None or not _lan_host_ok(host):
        return False
    if addr.is_loopback:
        return True
    nets = _lan_networks()
    return any(addr.version == net.version and addr in net for net in nets)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def identity(store, token):
    with store.connect() as db:
        if not db.execute("SELECT 1 FROM owner").fetchone():
            return False, None
        row = db.execute(
            "SELECT id,csrf,remembered FROM sessions WHERE digest=? AND expires>?",
            (digest(token), time.time()),
        ).fetchone()
        return True, row


def valid(request):
    configured, row = identity(request.app.state.store, request.cookies.get(COOKIE, ""))
    return configured == request.state.configured and (
        not configured or row is not None
    )


class Access:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        req = Request(scope)
        path = scope["path"]
        if not path.startswith("/api"):
            return await self.app(scope, receive, send)
        client = req.client.host if req.client else ""
        configured, row = await run_in_threadpool(
            identity, req.app.state.store, req.cookies.get(COOKIE, "")
        )
        try:
            host = req.url.hostname
        except ValueError:
            return await Response(status_code=400)(scope, receive, send)
        local = (
            loopback(client)
            and (host == "localhost" or loopback(host))
            and not any(
                key in req.headers
                for key in (
                    "forwarded",
                    "x-forwarded-for",
                    "x-real-ip",
                    "x-forwarded-host",
                )
            )
        )
        secure = req.url.scheme == "https"
        lan_ok = lan_http_allowed(client, host, req.headers)
        req.state.configured = configured
        req.state.session = row
        reason = None
        if not local and (not configured or not (secure or lan_ok)):
            reason = 403
        elif configured and not row and path not in ("/api/auth", "/api/auth/login"):
            reason = 401
        elif req.method not in ("GET", "HEAD"):
            origin = req.headers.get("origin")
            expected = f"{req.url.scheme}://{req.headers.get('host', '')}"
            csrf = (
                "login"
                if path == "/api/auth/login"
                else row["csrf"]
                if row
                else "local"
            )
            if (
                (origin and origin != expected)
                or req.headers.get("sec-fetch-site", "same-origin") != "same-origin"
                or not secrets.compare_digest(
                    req.headers.get("x-dh-csrf", "").encode(), csrf.encode()
                )
            ):
                reason = 403

        async def private(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "private, no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Cross-Origin-Resource-Policy"] = "same-origin"
            await send(message)

        if reason:
            return await Response(status_code=reason)(scope, receive, private)
        return await self.app(scope, receive, private)


@router.get("")
def status(request: Request):
    session = request.state.session
    return {
        "configured": request.state.configured,
        "authenticated": bool(session),
        "temporary": session["id"] if session and not session["remembered"] else None,
        "csrf": session["csrf"] if session else None,
    }


def device(agent):
    os_name = next(
        (
            x
            for x in ("Android", "iPhone", "iPad", "Windows", "Macintosh", "Linux")
            if x in agent
        ),
        "PC",
    )
    browser = next(
        (x for x in ("Edg", "Firefox", "Chrome", "Safari") if x + "/" in agent),
        "Browser",
    )
    return os_name + " · " + browser


def verify(store, ip, password, remember, agent):
    now = int(time.time())
    with store.connect(write=True) as db:
        db.execute("DELETE FROM login_attempts WHERE attempted<=?", (now - WINDOW,))
        total, local = db.execute(
            "SELECT count(*),sum(ip=?) FROM login_attempts", (ip,)
        ).fetchone()
        if total >= 20 or (local or 0) >= 5:
            raise HTTPException(429, headers={"Retry-After": str(WINDOW)})
        encoded = db.execute("SELECT password_hash FROM owner").fetchone()[0]
        db.execute("INSERT INTO login_attempts VALUES(?,?)", (ip, now))
    try:
        with password_slots:
            hasher.verify(encoded, password)
    except VerificationError:
        raise HTTPException(401) from None
    token = secrets.token_urlsafe(32)
    age = (30 * 24 if remember else 12) * 3600
    with store.connect(write=True) as db:
        if db.execute("SELECT password_hash FROM owner").fetchone()[0] != encoded:
            raise HTTPException(401)
        db.execute("DELETE FROM login_attempts WHERE ip=?", (ip,))
        db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
        db.execute(
            "INSERT INTO sessions VALUES(?,?,?,?,?,?,?)",
            (
                secrets.token_hex(16),
                digest(token),
                secrets.token_urlsafe(32),
                now,
                now + age,
                remember,
                device(agent),
            ),
        )
    return token, age


@router.post("/login")
async def login(request: Request):
    if not request.state.configured:
        raise HTTPException(403)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 8192:
            raise HTTPException(413)
        body.extend(chunk)

    try:
        data = json.loads(body)
        password = data["password"]
        remember = data.get("remember", False)
        if (
            not isinstance(password, str)
            or len(password) > 1024
            or type(remember) is not bool
        ):
            raise ValueError()
        password.encode()
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(400) from None
    token, age = await run_in_threadpool(
        verify,
        request.app.state.store,
        request.client.host,
        password,
        remember,
        request.headers.get("user-agent", ""),
    )
    response = Response(status_code=204)
    response.set_cookie(
        COOKIE,
        token,
        max_age=age if remember else None,
        path="/api",
        secure=request.url.scheme == "https",
        httponly=True,
        samesite="strict",
    )
    return response


@router.get("/sessions")
def sessions(request: Request):
    if not request.state.session:
        raise HTTPException(403)
    with request.app.state.store.connect() as db:
        return [
            {**dict(row), "current": row["id"] == request.state.session["id"]}
            for row in db.execute(
                "SELECT id,created,expires,remembered,device FROM sessions WHERE expires>? ORDER BY created DESC",
                (time.time(),),
            )
        ]


@router.delete("/sessions/{key}")
def revoke(request: Request, key: str):
    if not request.state.session:
        raise HTTPException(403)
    with request.app.state.store.connect(write=True) as db:
        db.execute("DELETE FROM sessions WHERE id=?", (key,))
    response = Response(status_code=204)
    if key == request.state.session["id"]:
        response.delete_cookie(
            COOKIE,
            path="/api",
            secure=request.url.scheme == "https",
            httponly=True,
            samesite="strict",
        )
    return response


@router.post("/logout")
def logout(request: Request):
    if not request.state.session:
        raise HTTPException(403)
    return revoke(request, request.state.session["id"])
