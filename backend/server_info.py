"""Server status endpoint payload: engine builds/versions, model availability, and storage."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .external import External
from .managed import BUILD_NAME, _verify_sums
from .profiles import demo_templates
from .sdcpp import EngineError

_VERSION_CACHE: dict[tuple[str, int, int], str | None] = {}
_CHECKSUM_CACHE: dict[tuple[str, int, int, int], bool | None] = {}


def _probe_binary_version(binary: Path) -> str | None:
    try:
        st = binary.stat()
        key = (str(binary), st.st_mtime_ns, st.st_size)
        if key in _VERSION_CACHE:
            return _VERSION_CACHE[key]
        res = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        raw = (res.stdout or res.stderr or "").strip().splitlines()
        line = raw[0].strip() if raw else ""
        # Normalize noisy "version unknown, commit 400a530" to concise readable text
        m_commit = re.search(r"commit\s+([0-9a-f]{7,12})", line, re.IGNORECASE)
        if "version unknown" in line.lower() and m_commit:
            parsed = f"stable-diffusion.cpp ({m_commit.group(1)})"
        else:
            parsed = line[:120] if line else None
        _VERSION_CACHE[key] = parsed
        return parsed
    except (OSError, subprocess.SubprocessError):
        return None


def _check_build_checksum(build_dir: Path, binary: Path) -> bool | None:
    sums_file = build_dir / "SHA256SUMS"
    if not sums_file.is_file():
        return None
    try:
        bst = binary.stat()
        sst = sums_file.stat()
        key = (str(binary), bst.st_mtime_ns, bst.st_size, sst.st_mtime_ns)
        if key in _CHECKSUM_CACHE:
            return _CHECKSUM_CACHE[key]
        _verify_sums(build_dir, binary)
        _CHECKSUM_CACHE[key] = True
        return True
    except (OSError, ValueError):
        return False


def _dir_bytes(folder: Path) -> int:
    total = 0
    try:
        if not folder.is_dir():
            return 0
        for entry in folder.iterdir():
            if entry.is_file() and not entry.is_symlink():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _list_engines(mode: str, engine: Any) -> list[dict[str, Any]]:
    if mode == "mock":
        return [
            {
                "name": "mock",
                "active": True,
                "hasServer": True,
                "hasCli": False,
                "checksumOk": None,
                "version": "DiffusionHub mock 1",
            }
        ]
    if mode == "external":
        ver = os.getenv("DIFFUSIONHUB_ENGINE_VERSION") or None
        return [
            {
                "name": "external",
                "active": engine is not None,
                "hasServer": True,
                "hasCli": False,
                "checksumOk": None,
                "version": ver,
            }
        ]
    engines_root_env = os.getenv("DIFFUSIONHUB_ENGINES_DIR")
    active_build = getattr(engine, "build_name", None) or os.getenv(
        "DIFFUSIONHUB_ENGINE", "vanilla"
    )
    if not engines_root_env:
        return []
    root = Path(engines_root_env)
    if not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not BUILD_NAME.fullmatch(child.name):
            continue
        srv = child / "bin" / "sd-server"
        if not srv.is_file():
            srv = child / "sd-server"
        cli = child / "bin" / "sd-cli"
        if not cli.is_file():
            cli = child / "sd-cli"
        has_server = srv.is_file() and not srv.is_symlink() and os.access(srv, os.X_OK)
        has_cli = cli.is_file() and not cli.is_symlink() and os.access(cli, os.X_OK)
        probe_bin = srv if has_server else (cli if has_cli else None)
        version = _probe_binary_version(probe_bin) if probe_bin else None
        checksum = (
            _check_build_checksum(child, probe_bin) if probe_bin is not None else None
        )
        items.append(
            {
                "name": child.name,
                "active": child.name == active_build,
                "hasServer": has_server,
                "hasCli": has_cli,
                "checksumOk": checksum,
                "version": version,
            }
        )
    return items


def _read_release() -> str | None:
    candidates = [
        Path("/opt/diffusionhub/current"),
        Path(__file__).resolve().parent.parent / "current",
    ]
    for path in candidates:
        try:
            if path.is_file():
                val = path.read_text(encoding="utf-8").strip()
                if val:
                    return val[:64]
        except OSError:
            continue
    return None


def collect_server_info(
    store,
    engine: Any,
    mode: str,
    problem: str | None,
    profiles_map: dict,
) -> dict[str, Any]:
    """Build safe server diagnostics payload (engines, models availability, disk space)."""
    hidden_variants = {"wai_dmd2", "janku_dmd2", "dmd2"}
    templates: list[dict[str, Any]] = []
    catalog_problem = problem
    if isinstance(engine, External):
        try:
            _cancel, tpl_map, _errors = engine.catalog(engine.profiles)
            templates = list(tpl_map.values())
        except EngineError as exc:
            catalog_problem = exc.code or catalog_problem or "network"
    elif engine is not None:
        templates = demo_templates(profiles_map)

    visible_tpls = [t for t in templates if t["id"] not in hidden_variants]
    if not visible_tpls:
        visible_tpls = templates

    models_summary = []
    for tpl in visible_tpls:
        slots = tpl.get("slots", [])
        rec_comps = (tpl.get("recommended") or tpl.get("initial") or {}).get(
            "components", {}
        )
        missing_slots = []
        size_sum = 0
        has_size = False
        for slot in slots:
            sid = slot["id"]
            chosen = rec_comps.get(sid)
            if (slot.get("required") and not slot.get("choices")) or (
                sid == "llm_vision"
                and str(rec_comps.get("llm") or "").lower().endswith(".gguf")
                and not slot.get("choices")
            ):
                missing_slots.append(sid)
            if chosen:
                opt = next(
                    (o for o in slot.get("options", []) if o.get("id") == chosen),
                    None,
                )
                if opt and isinstance(opt.get("sizeBytes"), int):
                    size_sum += opt["sizeBytes"]
                    has_size = True
        for group in tpl.get("requiredAny", []):
            if not any(
                next((s["choices"] for s in slots if s["id"] == sid), [])
                for sid in group
            ):
                missing_slots.append("/".join(group))
        if tpl.get("needsLora") and not tpl.get("loras"):
            missing_slots.append("lora")
        accels = {
            k: v for k, v in (tpl.get("accelerators") or {}).items() if v is not None
        }
        models_summary.append(
            {
                "id": tpl["id"],
                "name": tpl["name"],
                "architecture": tpl.get("architecture", "unknown"),
                "recipe": tpl.get("recipe"),
                "available": len(missing_slots) == 0,
                "missingSlots": missing_slots,
                "hasTae": bool((tpl.get("decoder") or {}).get("tae")),
                "accelerators": sorted(accels.keys()),
                "sizeBytes": size_sum if has_size else None,
            }
        )

    data_root = store.path.parent
    data_usage = shutil.disk_usage(data_root)
    with store.connect() as db:
        gallery_count = db.execute(
            "SELECT count(*) FROM gallery WHERE trash=0"
        ).fetchone()[0]
        trash_count = db.execute(
            "SELECT count(*) FROM gallery WHERE trash=1"
        ).fetchone()[0]
        jobs_active = db.execute(
            "SELECT count(*) FROM jobs WHERE status IN ('queued','running','cancelling')"
        ).fetchone()[0]

    models_storage = None
    models_dir_env = os.getenv("DIFFUSIONHUB_MODELS_DIR")
    if models_dir_env and Path(models_dir_env).is_dir():
        mdir = Path(models_dir_env)
        try:
            m_usage = shutil.disk_usage(mdir)
            same_fs = os.stat(data_root).st_dev == os.stat(mdir).st_dev
            models_storage = {
                "freeBytes": m_usage.free,
                "totalBytes": m_usage.total,
                "usedBytes": m_usage.used,
                "sameFilesystem": same_fs,
            }
        except OSError:
            pass

    healthy_fn = getattr(engine, "healthy", None)
    engine_healthy = (
        bool(healthy_fn())
        if callable(healthy_fn)
        else (engine is not None and catalog_problem is None)
    )
    active_engine = getattr(engine, "build_name", None) or (
        os.getenv("DIFFUSIONHUB_ENGINE_VERSION")
        if mode == "external"
        else ("mock" if mode == "mock" else None)
    )

    return {
        "mode": mode if mode in ("mock", "external", "managed") else "unknown",
        "release": _read_release(),
        "activeEngine": active_engine,
        "engineHealthy": engine_healthy,
        "problem": catalog_problem,
        "vaeTilingLocked": bool(
            mode == "managed" and getattr(engine, "vae_tiling", False)
        ),
        "fp16Enabled": (
            not bool(getattr(engine, "disable_f16", False))
            if mode == "managed"
            else None
        ),
        "activeJobs": jobs_active,
        "engines": _list_engines(mode, engine),
        "models": models_summary,
        "storage": {
            "data": {
                "freeBytes": data_usage.free,
                "totalBytes": data_usage.total,
                "usedBytes": data_usage.used,
                "outputsBytes": _dir_bytes(store.images),
                "thumbsBytes": _dir_bytes(store.thumbs),
                "galleryCount": gallery_count,
                "trashCount": trash_count,
            },
            "models": models_storage,
        },
    }
