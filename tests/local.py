from fastapi.testclient import TestClient


def local_client(app):
    return TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 12345),
        headers={"X-DH-CSRF": "local"},
    )
