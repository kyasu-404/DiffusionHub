"""Run offline with DIFFUSIONHUB_DATA pointing to the restored directory."""

import fcntl

from .history import restore
from .main import DATABASE
from .store import Store

if __name__ == "__main__":
    with DATABASE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = Store(DATABASE)
        store.migrate()
        print(restore(store))
