"""Read-only smoke test of a separate local binary with no models."""

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx2

from backend.external import External
from backend.sdcpp import Client, EngineError


def smoke(binary, root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    (root / "key").write_text(key)
    (root / "models").mkdir()
    env = {**os.environ, "LD_LIBRARY_PATH": str(binary.parent)}
    args = [
        str(binary),
        "--listen-ip",
        "127.0.0.1",
        "--listen-port",
        str(port),
        "--model-dir",
        "models",
        "--no-media-view",
        "--api-key-file",
        "key",
    ]
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(args, cwd=root, env=env) as process:
        try:
            client = Client(url, key)
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError("sd-server exited")
                try:
                    caps = client.capabilities()
                    break
                except EngineError as exc:
                    if exc.code != "network":
                        raise
                    time.sleep(0.1)
            else:
                raise TimeoutError
            print(
                "modes",
                caps["supported_modes"],
                "selection",
                caps["generation_model_selection"],
            )
            print(
                "formats", caps["output_formats_by_mode"], "features", caps["features"]
            )
            print("discovery", External(client, {}).discover({}))
            print("recipes", len(client.recipes()["recipes"]))
            assert (
                client.status()["state"] == "empty"
                and not client.model_files()["files"]
            )
            with httpx2.Client(trust_env=False, timeout=5) as raw:
                assert raw.get(url + "/sdcpp/v1/capabilities").status_code == 401
                assert (
                    raw.get(
                        url + "/sdcpp/v1/jobs/job_absent",
                        headers={"Authorization": "Bearer " + key},
                    ).status_code
                    == 404
                )
            for call, code in [
                (Client(url).capabilities, "auth"),
                (lambda: client.job("job_absent"), "lostJob"),
            ]:
                try:
                    call()
                except EngineError as exc:
                    assert exc.code == code
                else:
                    raise AssertionError(code)
            print("empty catalog, no model, auth and missing job OK")
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(sys.argv[1]).resolve(), Path(directory))
