"""Bounded native sd-server transport. Never follow server-provided URLs."""

import asyncio
import base64
import json
import re
from io import BytesIO
from urllib.parse import urlsplit

import httpx2
from PIL import Image

MAX_REPLY = 24 * 1024 * 1024
MAX_CATALOG = 4 * 1024 * 1024


class EngineError(Exception):
    def __init__(self, code, *, uncertain=False):
        super().__init__(code)
        self.code = code
        self.uncertain = uncertain


def require(condition):
    if not condition:
        raise EngineError("incompatible")


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value)


def png(result):
    try:
        require(
            result["output_format"] == "png"
            and len(result["images"]) == 1
            and result["images"][0]["index"] == 0
        )
        raw = base64.b64decode(result["images"][0]["b64_json"], validate=True)
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if image.width * image.height > 4096**2 or image.is_animated:
                raise ValueError
            image.verify()
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            image.load()
        return raw
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
        EngineError,
    ):
        raise EngineError("invalidImage") from None


class Client:
    def __init__(self, url, key="", timeout=8):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or parsed.port == 0
            or any(c.isspace() for c in url)
            or not key.isascii()
            or any(ord(c) < 32 for c in key)
        ):
            raise ValueError("Invalid sd-server settings")
        try:
            self.base = str(httpx2.URL(url.rstrip("/") + "/sdcpp/v1/"))
        except httpx2.InvalidURL:
            raise ValueError("Invalid sd-server URL") from None
        self.timeout = timeout
        self.headers = {"Accept-Encoding": "identity"}
        if key:
            self.headers["Authorization"] = "Bearer " + key

    async def _request(self, path, method="GET", body=None):
        submitting = path in ("img_gen", "dgl/jobs")
        limit = MAX_REPLY if path.startswith("jobs/") else MAX_CATALOG
        try:
            async with (
                asyncio.timeout(self.timeout),
                httpx2.AsyncClient(
                    trust_env=False, follow_redirects=False, timeout=self.timeout
                ) as client,
                client.stream(
                    method, self.base + path, headers=self.headers, json=body
                ) as response,
            ):
                status = response.status_code
                if status != (202 if submitting else 200):
                    code = {
                        400: "selection",
                        401: "auth",
                        403: "auth",
                        404: "missingApi",
                        410: "lostJob",
                        429: "saturated",
                        503: "unavailableEngine",
                    }.get(status, "incompatible")
                    if status == 404 and path.startswith("jobs/"):
                        code = "lostJob"
                    if status == 409 and path.endswith("/cancel"):
                        # The queue changed while the server tried to cancel. Re-read state.
                        return {}
                    raise EngineError(
                        code,
                        uncertain=submitting
                        and status not in (400, 401, 403, 404, 429, 503),
                    )
                require(
                    response.headers.get("content-encoding", "identity") == "identity"
                )
                data = bytearray()
                async for part in response.aiter_raw():
                    if len(data) + len(part) > limit:
                        raise EngineError("oversized")
                    data.extend(part)
            obj = json.loads(data)
            require(isinstance(obj, dict))
            return obj
        except (httpx2.HTTPError, TimeoutError):
            raise EngineError("network", uncertain=submitting) from None
        except (ValueError, RecursionError):
            raise EngineError("incompatible", uncertain=submitting) from None

    def capabilities(self):
        return asyncio.run(self._request("capabilities"))

    def recipes(self):
        return asyncio.run(self._request("recipes"))

    def model_files(self):
        return asyncio.run(self._request("model-files"))

    def status(self):
        return asyncio.run(self._request("models/status"))

    def refresh(self):
        result = asyncio.run(self._request("models/refresh", "POST"))
        require(isinstance(result.get("errors"), list))
        return result

    def submit(self, body, *, dgl=False):
        try:
            response = asyncio.run(
                self._request("dgl/jobs" if dgl else "img_gen", "POST", body)
            )
            require(
                valid_id(response.get("id"))
                and response.get("kind") == ("dgl" if dgl else "img_gen")
                and type(response.get("created")) is int
            )
            return response["id"], response["created"]
        except EngineError as exc:
            if exc.code in ("incompatible", "oversized"):
                exc.uncertain = True
            raise

    def job(self, job):
        require(valid_id(job))
        return asyncio.run(self._request("jobs/" + job))

    def cancel(self, job):
        require(valid_id(job))
        return asyncio.run(self._request("jobs/" + job + "/cancel", "POST"))
