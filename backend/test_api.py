from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from . import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "test.db")
    monkeypatch.setattr(main, "MODE", "mock")
    with TestClient(main.app) as session:
        yield session


def test_generation(client):
    params = {"profile": "qwen", "prompt": "Звёзды"}
    assert client.post("/api/jobs", json={**params, "prompt": " "}).status_code == 422
    assert (
        client.post("/api/jobs", json={**params, "profile": "other"}).status_code == 422
    )
    response = client.post("/api/jobs", json=params)
    assert response.status_code == 202
    path = "/api/jobs/" + response.json()["id"]
    job = client.get(path).json()
    assert job["status"] == "done" and job["progress"] == 100
    assert job["seed"] >= 0 and job["prompt"] == params["prompt"]
    with TestClient(main.app) as reopened:
        result = reopened.get(path + "/image")
        assert result.headers["content-type"] == "image/png"
        image = Image.open(BytesIO(result.content))
        assert image.size == (1024, 1024) and image.format == "PNG"
        image.verify()


@pytest.mark.parametrize("mode", ["external", "managed", "invalid"])
def test_unavailable(client, monkeypatch, mode):
    monkeypatch.setattr(main, "MODE", mode)
    assert client.get("/api/config").json()["available"] is False
    response = client.post("/api/jobs", json={"profile": "wai", "prompt": "sky"})
    assert response.status_code == 503
    assert mode in response.json()["detail"]
