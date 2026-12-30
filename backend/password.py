"""Set or reset the owner password locally. Never accept passwords via argv."""

import os
from getpass import getpass

from .auth import set_password
from .main import DATABASE
from .store import Store

if __name__ == "__main__":
    os.umask(0o077)
    password = getpass("Новый пароль (от 12 символов): ")
    if password != getpass("Повторите пароль: "):
        raise SystemExit("Пароли не совпадают.")
    DATABASE.parent.mkdir(exist_ok=True, parents=True)
    store = Store(DATABASE)
    store.migrate()
    try:
        set_password(store, password)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print("Пароль сохранён. Все прежние сессии отозваны.")
