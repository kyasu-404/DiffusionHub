"""Offline gallery restore CLI with explicit layout/DB resolution and diagnostics."""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path

from .history import restore
from .store import Store

ROOT = Path(__file__).resolve().parent


def _has_pngs(folder: Path) -> bool:
    return folder.is_dir() and any(folder.glob("*.png"))


def resolve_restore_db(
    data_dir: Path,
    *,
    db_path: Path | None = None,
    layout: str = "auto",
) -> tuple[Path, str]:
    """Resolve the SQLite DB path without silently missing production `outputs/`."""
    if db_path is not None:
        resolved = Path(db_path)
        mode = "production" if resolved.name == "database.sqlite3" else "explicit"
        return resolved, mode
    if layout == "production":
        return data_dir / "database.sqlite3", "production"
    if layout == "dev":
        return data_dir / "hub.sqlite3", "dev"
    if layout != "auto":
        raise ValueError(f"Unsupported layout: {layout}")

    prod_db = data_dir / "database.sqlite3"
    dev_db = data_dir / "hub.sqlite3"
    if prod_db.exists():
        return prod_db, "production"
    if dev_db.exists():
        return dev_db, "dev"

    # Neither DB exists yet (e.g. rebuilding after losing database.sqlite3).
    outputs_dir = data_dir / "outputs"
    hub_images_dir = data_dir / "hub-images"
    has_outputs = _has_pngs(outputs_dir)
    has_hub = _has_pngs(hub_images_dir)
    if has_outputs and has_hub:
        raise ValueError(
            f"Both {outputs_dir} and {hub_images_dir} contain PNG files; "
            "specify --layout production|dev or --db explicitly."
        )
    if has_outputs or (outputs_dir.is_dir() and not hub_images_dir.is_dir()):
        return prod_db, "production"
    return dev_db, "dev"


def main(argv: list[str] | None = None) -> int:
    default_data = Path(os.getenv("DIFFUSIONHUB_DATA", ROOT.parent / "data"))
    env_db = os.getenv("DIFFUSIONHUB_DB")
    env_layout = os.getenv("DIFFUSIONHUB_LAYOUT", "auto").strip().lower() or "auto"
    if env_layout not in ("auto", "production", "dev"):
        env_layout = "auto"

    parser = argparse.ArgumentParser(
        prog="python -m backend.restore",
        description="Rebuild DiffusionHub gallery index from PNG + sidecar JSON files.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=default_data,
        help="Data directory containing database and outputs/ or hub-images/.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(env_db) if env_db else None,
        help="Explicit SQLite database path (overrides --layout).",
    )
    parser.add_argument(
        "--layout",
        choices=("auto", "production", "dev"),
        default=env_layout,
        help="Storage layout: production (database.sqlite3 + outputs/) or dev (hub.sqlite3 + hub-images/).",
    )
    args = parser.parse_args(argv)

    try:
        db_path, resolved_layout = resolve_restore_db(
            args.data, db_path=args.db, layout=args.layout
        )
    except ValueError as exc:
        print(f"[diffusionhub-restore] ERROR: {exc}", file=sys.stderr)
        return 2

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = Store(db_path)
        existed_before = store.images.is_dir()
        png_count = len(list(store.images.glob("*.png"))) if existed_before else 0
        print(
            f"[diffusionhub-restore] layout={resolved_layout} db={db_path} images={store.images} ({png_count} PNG file(s))",
            file=sys.stderr,
        )
        store.migrate()
        counts = restore(store)
        if counts["imported"] == 0:
            sibling = (
                db_path.parent / "hub-images"
                if store.images.name == "outputs"
                else db_path.parent / "outputs"
            )
            if _has_pngs(sibling):
                print(
                    f"[diffusionhub-restore] WARNING: Imported 0 images from {store.images}, "
                    f"but PNG files were found in {sibling}. Re-run with --layout "
                    f"{'dev' if sibling.name == 'hub-images' else 'production'} or --db.",
                    file=sys.stderr,
                )
            elif png_count == 0:
                print(
                    f"[diffusionhub-restore] WARNING: Imported 0 images — no PNG files found in {store.images}.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[diffusionhub-restore] NOTE: Imported 0 new images from {store.images} "
                    f"(duplicate={counts['duplicate']}, invalid={counts['invalid']}, demo={counts['demo']}).",
                    file=sys.stderr,
                )
        print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
