"""Shared in-process and cross-process exclusive GPU execution lease."""

from __future__ import annotations

import fcntl
import time
from pathlib import Path
from threading import Lock


class ExecutionLease:
    """Guarantees at most one GPU execution (worker, server benchmark, or CLI) at a time."""

    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self._lock = Lock()
        self._holder: str | None = None
        self._file = None
        self._blocked_reason: str | None = None

    def holder(self) -> str | None:
        with self._lock:
            return self._holder

    def blocked_reason(self) -> str | None:
        with self._lock:
            return self._blocked_reason

    def block(self, reason: str) -> None:
        with self._lock:
            self._blocked_reason = reason

    def clear_block(self) -> None:
        with self._lock:
            self._blocked_reason = None

    def try_acquire(self, owner: str, *, timeout: float = 0.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                if self._blocked_reason is not None:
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
            if self._blocked_reason is not None or self._holder is not None:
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
