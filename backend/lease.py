"""Shared in-process and cross-process exclusive GPU execution lease with durable block state."""

from __future__ import annotations

import fcntl
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4


class ExecutionLease:
    """Guarantees at most one GPU execution (worker, server benchmark, or CLI) at a time.

    Uncertain remote execution blocks are persisted to a companion JSON file next to the
    lock file so separate processes, CLI benchmarks, and restarted servers all observe it.
    """

    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self.block_path = lock_path.with_suffix(".block.json")
        self._lock = Lock()
        self._holder: str | None = None
        self._file = None

    def _read_block_locked(self) -> dict[str, Any] | None:
        if not self.block_path.exists():
            return None
        try:
            data = json.loads(self.block_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("reason"), str):
                return data
            return {"reason": "stopUnconfirmed"}
        except (OSError, ValueError):
            # Fail closed when a block marker exists on disk but cannot be parsed.
            return {"reason": "stopUnconfirmed"}

    def holder(self) -> str | None:
        with self._lock:
            return self._holder

    def blocked_info(self) -> dict[str, Any] | None:
        with self._lock:
            info = self._read_block_locked()
            return dict(info) if info is not None else None

    def blocked_reason(self) -> str | None:
        with self._lock:
            info = self._read_block_locked()
            return info["reason"] if info is not None else None

    def block(
        self,
        reason: str,
        *,
        job_id: str | None = None,
        engine_id: str | None = None,
        target: str | None = None,
    ) -> None:
        payload = {
            "reason": reason,
            "job_id": job_id,
            "engine_id": engine_id,
            "target": target,
            "created_at": datetime.now(UTC).isoformat(),
        }
        raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        with self._lock:
            self.block_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.block_path.with_suffix(f".{uuid4().hex}.tmp")
            try:
                with tmp.open("wb") as f:
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.block_path)
                if hasattr(os, "O_DIRECTORY"):
                    dfd = os.open(self.block_path.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(dfd)
                    finally:
                        os.close(dfd)
            finally:
                tmp.unlink(missing_ok=True)

    def clear_block(self) -> None:
        with self._lock:
            try:
                self.block_path.unlink(missing_ok=True)
                if hasattr(os, "O_DIRECTORY") and self.block_path.parent.is_dir():
                    dfd = os.open(self.block_path.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(dfd)
                    finally:
                        os.close(dfd)
            except OSError:
                pass

    def try_acquire(self, owner: str, *, timeout: float = 0.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                if self._read_block_locked() is not None:
                    return False
                if self._holder is None:
                    self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                    fp = self.lock_path.open("a+")
                    try:
                        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        fp.close()
                    except OSError:
                        fp.close()
                        raise
                    else:
                        self._file = fp
                        self._holder = owner
                        return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def release(self, owner: str) -> None:
        with self._lock:
            if self._holder != owner:
                return
            fp = self._file
            self._file = None
            self._holder = None
            if fp is not None:
                try:
                    fcntl.flock(fp, fcntl.LOCK_UN)
                finally:
                    fp.close()

    def is_busy(self) -> bool:
        with self._lock:
            if self._read_block_locked() is not None or self._holder is not None:
                return True
            if not self.lock_path.exists():
                return False
            fp = self.lock_path.open("a+")
            try:
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fp, fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                return True
            finally:
                fp.close()
