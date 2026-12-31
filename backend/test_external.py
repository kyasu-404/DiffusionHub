"""Loopback HTTP contract tests. No model or real inference is used."""

import base64
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from types import SimpleNamespace

import pytest
from PIL import Image

from tests.local import local_client

from . import main, sdcpp
from .test_api import post, wait

PREFIX = "/sdcpp/v1/"
PROFILE = {
    "recipe": "sdxl-checkpoint",
    "models": {"model": "checkpoints/wai.safetensors"},
    "steps": 20,
}
JOB = {"id": "job_01HTXYZABC", "kind": "img_gen", "created": 1775401200000}
PARAMS = {"prompt": "lake", "profile": "wai"}


@pytest.fixture
def server(tmp_path, monkeypatch):
    image = BytesIO()
    Image.new("RGB", (1024, 1024), "navy").save(image, "PNG")
    features = {"cancel_queued": True, "cancel_generating": True, "lora": True}
    caps = {
        "generation_model_selection": True,
        "supported_modes": ["img_gen"],
        "features_by_mode": {"img_gen": features},
        "output_formats_by_mode": {"img_gen": ["png", "jpeg"]},
        "loras": [{"path": "fast.safetensors"}],
    }
    selection = {
        "id": "sdxl-checkpoint",
        "slots": [{"id": "model", "required": True, "categories": ["checkpoints"]}],
    }
    result = {
        "output_format": "png",
        "images": [
            {"index": 0, "b64_json": base64.b64encode(image.getvalue()).decode()}
        ],
    }
    state = SimpleNamespace(
        requests=[],
        caps=caps,
        features=features,
        recipes=[selection],
        files=[{"id": PROFILE["models"]["model"], "category": "checkpoints"}],
        result=result,
        image=image.getvalue(),
        errors={},
        phase="preparing",
        drop=False,
        secret="fixture-private",
        cancel=False,
        delay=0,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.removeprefix(PREFIX)
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else None
            state.requests.append((self.command, path, body))
            if self.headers.get("Authorization") != "Bearer " + state.secret:
                self.reply(401, {"error": state.secret})
            elif path in state.errors:
                self.reply(state.errors[path], {"error": state.url + state.secret})
            elif path == "capabilities":
                time.sleep(state.delay)
                self.reply(200, caps)
            elif path == "recipes":
                self.reply(200, {"recipes": state.recipes, "errors": []})
            elif path == "model-files":
                self.reply(200, {"files": state.files, "errors": []})
            elif path == "models/status":
                self.reply(
                    200,
                    {
                        "state": getattr(state, "runtime", "configured"),
                        "revision": 1,
                        "recipe": "old",
                        "models": {},
                    },
                )
            elif path == "models/refresh" and self.command == "POST":
                self.reply(200, {"errors": []})
            elif path == "img_gen" and self.command == "POST":
                if state.drop:
                    self.close_connection = True
                    return
                self.reply(
                    202,
                    JOB
                    | {
                        "status": "queued",
                        "poll_url": "https://invalid.invalid/ignore",
                    },
                )
            elif path == "jobs/" + JOB["id"] + "/cancel" and self.command == "POST":
                state.cancel = True
                self.reply(
                    200, JOB | {"status": "generating", "cancel_requested": True}
                )
            elif path == "jobs/" + JOB["id"]:
                status = (
                    state.phase
                    if state.phase in ("completed", "failed", "cancelled", "queued")
                    else "generating"
                )
                self.reply(
                    200,
                    JOB
                    | {
                        "status": status,
                        "progress": {"stage": state.phase, "completed": 2, "total": 4},
                        "result": state.result if status == "completed" else None,
                        "error": {"code": "generation_failed", "message": state.secret}
                        if status == "failed"
                        else None,
                    },
                )
            else:
                self.reply(404, {})

        do_POST = do_GET

        def reply(self, status, data):
            try:
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except BrokenPipeError:
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        state.url = f"http://127.0.0.1:{http.server_port}"
        thread = Thread(target=http.serve_forever, args=(0.02,))
        thread.start()
        monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
        monkeypatch.setattr(main, "MODE", "external")
        monkeypatch.setenv("DIFFUSIONHUB_URL", state.url)
        monkeypatch.setenv("DIFFUSIONHUB_KEY", state.secret)
        monkeypatch.setenv("DIFFUSIONHUB_PROFILES", json.dumps({"wai": PROFILE}))
        try:
            yield state
        finally:
            http.shutdown()
            thread.join()


@pytest.fixture
def api(server):
    with local_client(main.app) as c:
        main.app.state.engine.interval = 0.04
        yield c


def until(predicate):
    for _ in range(160):
        if predicate():
            return
        time.sleep(0.025)
    pytest.fail("No expected transition")


def submissions(server):
    return [
        body
        for method, path, body in server.requests
        if method == "POST" and path == "img_gen"
    ]


def test_discovery_execution_and_reconnect(server, monkeypatch):
    monkeypatch.setenv(
        "DIFFUSIONHUB_PROFILES",
        json.dumps({"wai": PROFILE | {"lora": "fast.safetensors", "multiplier": 0.8}}),
    )
    with local_client(main.app) as c:
        engine = main.app.state.engine
        engine.interval = 0.04
        assert engine.client.refresh() == {"errors": []}
        config = c.get("/api/config")
        assert config.json()["available"] and config.json()["cancel"]
        job = post(c, "same", **PARAMS).json()["id"]
        url = "/api/jobs/" + job
        until(lambda: c.get(url).json()["stage"] == "preparing")
        row = c.get(url).json()
        assert row["engine_id"] == JOB["id"] and row["progress"] == -1
        assert (
            row["remote_created"] == JOB["created"]
            and row["deadline"] > time.time() + 3000
        )
        assert submissions(server) == [
            {
                "model": {"recipe": PROFILE["recipe"], "models": PROFILE["models"]},
                "width": 1024,
                "height": 1024,
                "batch_count": 1,
                "output_format": "png",
                "prompt": "lake",
                "seed": row["seed"],
                "preview": "none",
                "embed_image_metadata": False,
                "lora": [
                    {
                        "path": "fast.safetensors",
                        "multiplier": 0.8,
                        "is_high_noise": False,
                    }
                ],
                "sample_params": {"sample_steps": 20},
            }
        ]
        server.phase = "sampling"
        until(lambda: c.get(url).json()["progress"] == 50)
        for response in (config, c.get(url), c.get("/api/queue")):
            assert (
                server.secret not in response.text and server.url not in response.text
            )
    server.phase = "completed"
    with local_client(main.app) as c:
        wait(c, job, "done")
        assert post(c, "same", **PARAMS).json()["id"] == job
        assert len(submissions(server)) == 1
        assert c.get(url + "/image").content == server.image
        assert len(list(main.app.state.store.images.glob("*.png"))) == 1
        assert c.get("/api/sdcpp/v1/capabilities").status_code == 404


def test_cancel_is_not_confirmation(server, api):
    job = post(api, **PARAMS).json()["id"]
    until(lambda: submissions(server))
    post(api, action="cancel", id=job)
    until(lambda: server.cancel)
    wait(api, job, "cancelling")
    server.phase = "cancelled"
    wait(api, job, "cancelled")
    assert len([r for r in server.requests if r[1].endswith("/cancel")]) == 1


@pytest.mark.parametrize(
    ("status", "error"),
    [(401, "auth"), (404, "missingApi"), (503, "unavailableEngine")],
)
def test_probe_errors(server, api, status, error):
    server.errors["capabilities"] = status
    response = api.get("/api/config")
    assert not response.json()["available"] and response.json()["problem"] == error
    assert server.url not in response.text and server.secret not in response.text
    assert not submissions(server)


def test_features_and_catalog(server, api):
    server.features["cancel_generating"] = False
    assert not api.get("/api/config").json()["cancel"]
    server.files.clear()
    assert api.get("/api/config").json()["profiles"] == []
    server.caps["generation_model_selection"] = False
    assert api.get("/api/config").json()["problem"] == "incompatible"
    job = post(api, **PARAMS).json()["id"]
    assert wait(api, job, "failed")["error"] == "incompatible"
    assert not submissions(server)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("drop", "network"),
        (404, "lostJob"),
        (410, "lostJob"),
        ("timeout", "jobTimeout"),
        ("oversize", "oversized"),
    ],
)
def test_unknown_pauses_without_resubmit(server, api, monkeypatch, fault, error):
    if fault == "drop":
        server.drop = True
    elif fault == "timeout":
        main.app.state.engine.duration = 0.001
    elif fault == "oversize":
        monkeypatch.setattr(sdcpp, "MAX_REPLY", 50)
    else:
        server.errors["jobs/" + JOB["id"]] = fault
    first, second = post(api, "key", **PARAMS, count=2).json()["ids"]
    assert wait(api, first, "review")["error"] == error
    assert api.get("/api/queue").json()["paused"]
    assert post(api, "key", **PARAMS, count=2).json()["id"] == first
    wait(api, second, "queued")
    assert len(submissions(server)) == 1


@pytest.mark.parametrize("phase", ["failed", "completed"])
def test_failed_or_invalid_png(server, api, phase):
    server.result["images"][0]["b64_json"] = "bm90IGEgcG5n"
    server.phase = phase
    job = post(api, **PARAMS).json()["id"]
    row = wait(api, job, "failed")
    assert row["error"] == ("engine" if phase == "failed" else "invalidImage")
    assert server.secret not in json.dumps(row)
    assert not list(main.app.state.store.images.iterdir())


def test_short_timeout_and_path_validation(server):
    server.delay = 0.4
    client = sdcpp.Client(server.url, server.secret, timeout=0.1)
    with pytest.raises(sdcpp.EngineError, match="network"):
        client.capabilities()
    with pytest.raises(sdcpp.EngineError, match="incompatible"):
        client.job("../other")
    assert not submissions(server)


def test_changed_target_cannot_receive_recovered_id(server, monkeypatch):
    with local_client(main.app) as c:
        job = post(c, **PARAMS).json()["id"]
        until(lambda: c.get("/api/jobs/" + job).json()["stage"] == "preparing")
    before = len(server.requests)
    monkeypatch.setenv("DIFFUSIONHUB_URL", server.url.replace("127.0.0.1", "localhost"))
    with local_client(main.app) as c:
        assert wait(c, job, "review")["error"] == "targetChanged"
        assert len(server.requests) == before


def test_qwen_explicit_selection_on_empty_server(server, monkeypatch):
    models = {
        "diffusion_model": "diffusion_models/a.gguf",
        "vae": "vae/ae.sft",
        "llm": "text_encoders/b.gguf",
    }
    server.recipes.append(
        {
            "id": "qwen-image-21",
            "slots": [{"id": k, "required": k != "vae"} for k in models],
            "required_any": [["vae", "tae"]],
        }
    )
    server.files.extend({"id": v, "category": v.split("/")[0]} for v in models.values())
    server.caps.update(
        supported_modes=[],
        features={"cancel_generating": True, "cancel_queued": True},
        features_by_mode={},
    )
    server.runtime = "empty"
    selection = {
        "recipe": "qwen-image-21",
        "models": models,
        "steps": 4,
        "lora": "fast.safetensors",
    }
    monkeypatch.setenv("DIFFUSIONHUB_PROFILES", json.dumps({"qwen": selection}))
    with local_client(main.app) as c:
        server.caps["loras"] = []
        assert c.get("/api/config").json()["problem"] == "missingLora"
        server.caps["loras"] = [{"path": "fast.safetensors"}]
        server.phase = "completed"
        assert c.get("/api/config").json()["available"]
        job = post(c, profile="qwen", prompt="a lake").json()["id"]
        wait(c, job, "done")
        body = submissions(server)[0]
        assert (
            body["model"]["models"] == models
            and body["sample_params"]["sample_steps"] == 4
        )
        assert body["lora"][0]["path"] == "fast.safetensors"


def test_catalog_submission_without_preset(server, monkeypatch):
    monkeypatch.delenv("DIFFUSIONHUB_PROFILES")
    server.recipes[0].update(
        disabled_features=["negative_prompt", "clip_skip"], size_multiple=64
    )
    server.caps.update(samplers=["euler"], limits={"max_generation_pixels": 1024**2})
    with local_client(main.app) as c:
        config = c.get("/api/config").json()
        item = next(p for p in config["templates"] if p["id"] == "wai")
        assert (
            item["initial"]["components"] == PROFILE["models"] and not item["negative"]
        )
        options = item["initial"]["settings"]
        params = PARAMS | {"settings": options, "components": PROFILE["models"]}
        for patch in (
            {"sampler": "absent"},
            {"width": 800},
            {"height": 1152},
            {"negative_prompt": "x"},
            {"clip_skip": 2},
        ):
            assert (
                post(c, **(params | {"settings": options | patch})).status_code == 422
            )
        for patch in (
            {"profile": "dmd2"},
            {"components": {"model": "/tmp/local"}},
            {"components": {"vae": PROFILE["models"]["model"]}},
        ):
            assert post(c, **(params | patch)).status_code == 422
        post(c, action="pause")
        job = post(c, "valid", **params).json()["id"]
        server.files.clear()
        assert post(c, "valid", **params).json()["id"] == job
        post(c, action="resume")
        assert wait(c, job, "failed")["error"] == "selection"
        assert not submissions(server)


def test_qwen_gguf_and_projector(server, api):
    server.recipes.extend(
        [
            {
                "id": "qwen-image-21-turbo",
                "slots": [],
                "defaults": {"steps": 8, "cfg_scale": 9},
            },
            {
                "id": "qwen-image-21",
                "slots": [
                    {
                        "id": k,
                        "required": k in ("diffusion_model", "llm"),
                        "categories": [k],
                    }
                    for k in ["diffusion_model", "llm", "llm_vision", "vae", "tae"]
                ],
                "required_any": [["vae", "tae"]],
                "defaults": {"steps": 20, "cfg_scale": 1},
            },
        ]
    )
    components = {
        "diffusion_model": "base.gguf",
        "llm": "text.gguf",
        "llm_vision": "projector",
        "vae": "decoder",
    }
    server.files.extend({"id": v, "category": k} for k, v in components.items())
    server.files.append({"id": "other", "category": "diffusion_model"})
    item = next(
        p for p in api.get("/api/config").json()["templates"] if p["id"] == "qwen"
    )
    options = item["initial"]["settings"]
    assert (
        options["steps"] == 4 and options["cfg"] == 1 and not item["initial"]["loras"]
    )
    params = {
        "profile": "qwen",
        "prompt": "test",
        "settings": options,
        "loras": [{"path": "fast.safetensors", "multiplier": 1}],
    }
    for bad in (
        components | {"diffusion_model": "other"},
        {k: v for k, v in components.items() if k != "llm_vision"},
        {k: v for k, v in components.items() if k != "vae"},
    ):
        assert post(api, components=bad, **params).status_code == 422
    server.phase = "completed"
    job = post(api, components=components, **params).json()["id"]
    wait(api, job, "done")
    assert submissions(server)[0]["model"] == {
        "models": components,
        "recipe": "qwen-image-21",
    }


def test_key_never_returned_or_logged(server, api, caplog):
    import logging

    caplog.set_level(logging.DEBUG)
    responses = [api.get("/api/config")]
    server.phase = "failed"
    key = post(api, **PARAMS).json()["id"]
    wait(api, key, "failed")
    server.errors["capabilities"] = 401
    for route in [
        "/api/config",
        "/api/queue",
        "/api/jobs/" + key,
        "/api/gallery",
        "/api/monitor",
    ]:
        responses.append(api.get(route))
    assert all(server.secret not in r.text for r in responses)
    assert server.secret not in caplog.text
