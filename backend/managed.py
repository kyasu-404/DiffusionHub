"""Managed local sd-server subprocess lifecycle with verified builds and bounded restarts.

Uses argv lists without shell=True, trusted build directories, SHA256SUMS
verification when present, ephemeral 0600 API key files, readiness checks,
graceful shutdown, and bounded crash recovery. Never runs in external mode.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import socket
import subprocess
import time
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread, current_thread

from pydantic import TypeAdapter

from .engine import PROFILES
from .external import External, Selection
from .sdcpp import Client, EngineError

log = logging.getLogger(__name__)

TILES_DIGEST = "afebd956ed3e1e936eb67cee5202310a131f887e442c7f5f1a1145f3fcca2a68"


def verified_tiles(engine):
    return (
        getattr(engine, "build_name", None) == "vega-tiles"
        and getattr(engine, "build_digest", None) == TILES_DIGEST
        and engine.backend == "vulkan0"
    )


BUILD_NAME = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
MAX_RESTARTS = 3
RESTART_WINDOW = 300.0
BACKOFFS = (2.0, 5.0, 10.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _verify_sums(build_dir: Path, binary: Path) -> None:
    sums_file = build_dir / "SHA256SUMS"
    if not sums_file.is_file():
        return
    expected = None
    rel_candidates = {
        binary.relative_to(build_dir).as_posix(),
        binary.name,
        "build/bin/" + binary.name,
        "bin/" + binary.name,
    }
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].lower(), parts[1].lstrip("*").strip()
        if name in rel_candidates or Path(name).name == binary.name:
            expected = digest
            break
    if expected is None:
        raise ValueError("Binary missing from SHA256SUMS")
    actual = _sha256(binary)
    if not secrets.compare_digest(actual, expected):
        raise ValueError("Engine binary SHA256 mismatch")


def resolve_engine_binary(engines_dir: Path, build_name: str) -> tuple[Path, Path]:
    """Resolve and validate a trusted sd-server binary inside engines_dir."""
    if not BUILD_NAME.fullmatch(build_name) or build_name in (".", ".."):
        raise ValueError("Invalid engine build name")
    root = engines_dir.resolve()
    if not root.is_dir():
        raise ValueError("Engines directory missing")
    build_dir = (root / build_name).resolve()
    if not build_dir.is_relative_to(root) or not build_dir.is_dir():
        raise ValueError("Engine build directory missing")
    for rel in (Path("bin") / "sd-server", Path("sd-server")):
        cand = build_dir / rel
        if cand.is_symlink():
            raise ValueError("Untrusted symlink engine binary")
        if cand.is_file():
            resolved = cand.resolve()
            if not resolved.is_relative_to(build_dir):
                raise ValueError("Engine binary escapes build directory")
            if not os.access(resolved, os.X_OK):
                raise ValueError("Engine binary not executable")
            _verify_sums(build_dir, resolved)
            return build_dir, resolved
    raise ValueError("sd-server binary not found in build directory")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_secret_file(path: Path, secret: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (secret + "\n").encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)


class Managed(External):
    """App-managed local sd-server process running strictly on loopback."""

    mode = "managed"

    def __init__(
        self,
        *,
        engines_dir: Path,
        build_name: str,
        models_dir: Path,
        data_dir: Path,
        profiles: dict[str, Selection],
        extra_models_dirs: list[Path] | None = None,
        port: int = 8370,
        threads: int = 6,
        backend: str = "vulkan0",
        residency: str = "disk",
        max_ram: int = 8,
        max_vram: int = 5,
        max_pixels: int = 4915200,
        vae_tiling: bool = True,
        disable_f16: bool = False,
        ready_timeout: float = 30.0,
        extra_args: list[str] | None = None,
    ):
        self.build_dir, self.binary = resolve_engine_binary(engines_dir, build_name)
        self.build_name = build_name
        self.build_digest = _sha256(self.binary)
        self.models_dir = models_dir.resolve()
        if not self.models_dir.is_dir():
            raise ValueError("Models directory missing")
        self.extra_models_dirs: list[Path] = []
        for extra in extra_models_dirs or ():
            resolved = Path(extra).resolve()
            if not resolved.is_dir():
                raise ValueError(f"Extra models directory missing: {extra}")
            if resolved != self.models_dir and resolved not in self.extra_models_dirs:
                self.extra_models_dirs.append(resolved)
        self.data_dir = data_dir.resolve()
        self.port = port if port > 0 else _pick_free_port()
        self.threads = max(1, int(threads))
        self.backend = backend
        self.residency = residency
        self.max_ram = max(1, int(max_ram))
        self.max_vram = max(1, int(max_vram))
        self.max_pixels = max(256 * 256, int(max_pixels))
        self.vae_tiling = bool(vae_tiling)
        self.disable_f16 = bool(disable_f16)
        self.ready_timeout = float(ready_timeout)
        self.extra_args = list(extra_args or [])

        self._key = secrets.token_urlsafe(32)
        self._key_file = self.data_dir / f".managed-key-{os.getpid()}"
        self._log_file = self.data_dir / "managed-sd-server.log"
        self._out_dir = self.data_dir / "managed-output"
        self._dgl_dir = self.data_dir / "managed-dgl"
        self._proc: subprocess.Popen | None = None
        self._ready: bool = False
        self._log_fp = None
        self._lock = Lock()
        self._stop = Event()
        self._restarts: deque[float] = deque()
        self._supervisor: Thread | None = None
        self.failed_reason: str | None = None

        url = f"http://127.0.0.1:{self.port}"
        super().__init__(Client(url, self._key), profiles)

    @classmethod
    def from_env(cls, data_dir: Path | None = None):
        root = Path(__file__).resolve().parent.parent
        data = data_dir or Path(os.getenv("DIFFUSIONHUB_DATA", root / "data"))
        engines = Path(os.environ["DIFFUSIONHUB_ENGINES_DIR"])
        build_name = os.getenv("DIFFUSIONHUB_ENGINE", "vanilla")
        models = Path(os.environ["DIFFUSIONHUB_MODELS_DIR"])
        extra_dirs: list[Path] = []
        raw_extra = os.getenv("DIFFUSIONHUB_EXTRA_MODELS_DIRS", "").strip()
        if raw_extra:
            for item in re.split(r"[:,]", raw_extra):
                part = item.strip()
                if part:
                    cand = Path(part)
                    if cand.is_dir():
                        extra_dirs.append(cand)
        profiles = TypeAdapter(dict[str, Selection]).validate_json(
            os.getenv("DIFFUSIONHUB_PROFILES", "{}")
        )
        if not profiles.keys() <= PROFILES.keys():
            raise ValueError("Invalid profile selection")
        return cls(
            engines_dir=engines,
            build_name=build_name,
            models_dir=models,
            extra_models_dirs=extra_dirs,
            data_dir=data,
            profiles=profiles,
            port=int(os.getenv("DIFFUSIONHUB_MANAGED_PORT", "8370")),
            threads=int(os.getenv("DIFFUSIONHUB_THREADS", "6")),
            backend=os.getenv("DIFFUSIONHUB_SD_BACKEND", "vulkan0"),
            residency=os.getenv("DIFFUSIONHUB_SD_RESIDENCY", "disk"),
            max_ram=int(os.getenv("DIFFUSIONHUB_MAX_RAM", "8")),
            max_vram=int(os.getenv("DIFFUSIONHUB_MAX_VRAM", "5")),
            max_pixels=int(os.getenv("DIFFUSIONHUB_MAX_PIXELS", "4915200")),
            vae_tiling=os.getenv("DIFFUSIONHUB_VAE_TILING", "1") != "0",
            disable_f16=os.getenv("DIFFUSIONHUB_DISABLE_F16", "0") == "1",
            ready_timeout=float(os.getenv("DIFFUSIONHUB_MANAGED_TIMEOUT", "30")),
        )

    def _build_argv(self) -> list[str]:
        argv = [
            str(self.binary),
            "--listen-ip",
            "127.0.0.1",
            "--listen-port",
            str(self.port),
            "--api-key-file",
            str(self._key_file),
            "--model-dir",
            str(self.models_dir),
        ]
        for extra in self.extra_models_dirs:
            argv.extend(["--model-dir", str(extra)])
        argv.extend(
            [
                "--dgl-dir",
                str(self._dgl_dir),
                "--output-dir",
                str(self._out_dir),
                "--autodl",
                "off",
                "--no-media-view",
                "--max-pending-jobs",
                "2",
                "--max-generation-pixels",
                str(self.max_pixels),
                "--completed-ttl-seconds",
                "600",
                "--threads",
                str(self.threads),
                "--max-ram",
                str(self.max_ram),
                "--backend",
                self.backend,
                "--params-backend",
                self.residency,
                "--max-vram",
                str(self.max_vram),
            ]
        )
        if self.vae_tiling:
            argv.append("--vae-tiling")
        argv.extend(self.extra_args)
        return argv

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # These switches are presence-based, including when set to "0".
        for key in ("DH_LAB_LARGE_Q", "DH_LAB_Z3840", "DH_LAB_TRACE_Q"):
            env.pop(key, None)
        if verified_tiles(self):
            env.update(DH_LAB_LARGE_Q="1", DH_LAB_Z3840="1")
        env.pop("SD_VK_TILE", None)
        env.pop("SD_VK_F16_ACT", None)
        env.pop("DIFFUSIONHUB_KEY", None)
        env.pop("GGML_VK_DISABLE_F16", None)
        env.setdefault("GGML_VK_DISABLE_COOPMAT2", "1")
        if self.disable_f16:
            env["GGML_VK_DISABLE_F16"] = "1"
        radeon = Path("/usr/share/vulkan/icd.d/radeon_icd.json")
        if radeon.is_file() and "VK_DRIVER_FILES" not in env:
            env["VK_DRIVER_FILES"] = str(radeon)
        lib_dir = str(self.binary.parent)
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir
        return env

    def _spawn(self) -> subprocess.Popen:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._dgl_dir.mkdir(parents=True, exist_ok=True)
        _write_secret_file(self._key_file, self._key)
        self._close_log()
        self._log_fp = self._log_file.open("a", encoding="utf-8", errors="replace")
        argv = self._build_argv()
        self._ready = False
        proc = subprocess.Popen(
            argv,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            cwd=str(self.data_dir),
            env=self._build_env(),
            shell=False,
        )
        self._proc = proc
        return proc

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except OSError:
                pass
        except OSError:
            pass

    def _close_log(self) -> None:
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except OSError:
                pass
            self._log_fp = None

    def _wait_ready(self, proc: subprocess.Popen | None = None) -> bool:
        deadline = time.monotonic() + self.ready_timeout
        target = proc if proc is not None else self._proc
        while time.monotonic() < deadline and not self._stop.is_set():
            if target is None or target.poll() is not None:
                return False
            try:
                self.client.capabilities()
                return target.poll() is None and not self._stop.is_set()
            except EngineError as exc:
                if exc.code == "auth":
                    return False
                self._stop.wait(0.25)
        return False

    def start(self) -> None:
        with self._lock:
            self._stop.clear()
            self.failed_reason = None
            self._ready = False
            proc = self._spawn()
        ready = self._wait_ready(proc)
        if ready:
            with self._lock:
                if (
                    not self._stop.is_set()
                    and self._proc is proc
                    and proc.poll() is None
                ):
                    self._ready = True
                else:
                    ready = False
        if not ready:
            self.stop()
            raise RuntimeError("managedStartFailed")
        self._supervisor = Thread(
            target=self._supervise, name="diffusion-managed-supervisor", daemon=True
        )
        self._supervisor.start()

    def _supervise(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                proc = self._proc
                if proc is not None and proc.poll() is None and self._ready:
                    need_restart = False
                    code = None
                    attempt = 0
                else:
                    self._ready = False
                    need_restart = True
                    code = proc.returncode if proc is not None else None
                    now = time.monotonic()
                    while self._restarts and now - self._restarts[0] > RESTART_WINDOW:
                        self._restarts.popleft()
                    if len(self._restarts) >= MAX_RESTARTS:
                        log.error(
                            "Managed sd-server exited/unready (%s) and exceeded %d restarts in %ds",
                            code,
                            MAX_RESTARTS,
                            int(RESTART_WINDOW),
                        )
                        self.failed_reason = "managedCrashed"
                        return
                    attempt = len(self._restarts)
                    self._restarts.append(now)
            if not need_restart:
                self._stop.wait(1.0)
                continue
            backoff = BACKOFFS[min(attempt, len(BACKOFFS) - 1)]
            log.warning(
                "Managed sd-server exited/unready (%s); restarting in %.1fs (%d/%d)",
                code,
                backoff,
                attempt + 1,
                MAX_RESTARTS,
            )
            if self._stop.wait(backoff):
                return
            with self._lock:
                if self._stop.is_set():
                    return
                try:
                    spawned = self._spawn()
                except OSError:
                    self.failed_reason = "managedCrashed"
                    return
            ready = self._wait_ready(spawned)
            kill_after: subprocess.Popen | None = None
            with self._lock:
                if self._stop.is_set():
                    if self._proc is spawned:
                        self._proc = None
                    self._ready = False
                    kill_after = spawned
                elif ready and self._proc is spawned and spawned.poll() is None:
                    self._ready = True
                else:
                    self._ready = False
                    if self._proc is spawned:
                        self._proc = None
                    kill_after = spawned
            if kill_after is not None:
                if not self._stop.is_set():
                    log.warning(
                        "Managed sd-server failed readiness check after restart; terminating process"
                    )
                self._terminate_proc(kill_after)
                if self._stop.is_set():
                    return

    @property
    def pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    def healthy(self) -> bool:
        with self._lock:
            return (
                self.failed_reason is None
                and self._ready
                and self._proc is not None
                and self._proc.poll() is None
            )

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._ready = False
            proc = self._proc
            self._proc = None
        self._terminate_proc(proc)
        sup = self._supervisor
        if sup is not None and sup.is_alive() and sup is not current_thread():
            sup.join(timeout=5)
        self._supervisor = None
        with self._lock:
            leftover = self._proc
            self._proc = None
            self._ready = False
        self._terminate_proc(leftover)
        self._close_log()
        try:
            self._key_file.unlink(missing_ok=True)
        except OSError:
            pass

    def catalog(self, profiles):
        if self.failed_reason:
            raise EngineError(self.failed_reason)
        if not self.healthy():
            raise EngineError("unavailableEngine")
        return super().catalog(profiles)

    def execute(self, run):
        if self.failed_reason:
            raise EngineError(self.failed_reason, uncertain=run.recovering)
        if not self.healthy():
            raise EngineError("unavailableEngine", uncertain=run.recovering)
        from . import latents

        if not (run.request.keep_latent or run.request.decode_from):
            return super().execute(run)
        latents.check(self, run.request)
        if not run.recovering:
            latents.cleanup(
                self.data_dir, 2 * 1024**2 if run.request.keep_latent else 0
            )
        data = super().execute(run)
        if data and run.request.keep_latent:
            try:
                latents.publish(self, run.request, run.job_id)
            except (OSError, ValueError, TypeError, SyntaxError, KeyError):
                # The image remains useful when the optional cache cannot be committed.
                log.warning("Could not cache latent for %s", run.job_id)
        return data
