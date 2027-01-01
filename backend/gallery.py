"""Paginated history, organization and on-demand media."""

import hashlib
import json
import logging
import time
from io import BytesIO
from tempfile import TemporaryFile
from threading import BoundedSemaphore
from typing import Literal
from zipfile import ZipFile

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import latents
from .history import ID, PNG_LIMIT, atomic, clean_png, read
from .sdcpp import EngineError

log = logging.getLogger(__name__)
thumbnail_slots = BoundedSemaphore(2)
router = APIRouter(prefix="/api/gallery")


def lookup(db, key):
    if not ID.fullmatch(key):
        raise HTTPException(404)
    row = db.execute("SELECT * FROM gallery WHERE id=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404)
    return row


def _has_redaction(meta: dict) -> bool:
    marker = "[redacted]"
    if marker in str(meta.get("prompt") or ""):
        return True
    req = meta.get("requested")
    if isinstance(req, dict) and marker in str(req.get("negative_prompt") or ""):
        return True
    comps = meta.get("components")
    if isinstance(comps, dict) and any(marker in str(v) for v in comps.values()):
        return True
    loras = meta.get("loras")
    return bool(
        isinstance(loras, list)
        and any(
            isinstance(x, dict) and marker in str(x.get("path") or "") for x in loras
        )
    )


def _hydrate_local(meta: dict, raw_snapshot: str | None) -> dict:
    """Use immutable jobs.snapshot for authenticated local views while keeping exports scrubbed."""
    if not raw_snapshot:
        return {
            **meta,
            "imported": True,
            "incomplete": meta.get("requested") is None or _has_redaction(meta),
        }
    snap = json.loads(raw_snapshot)
    snap.pop("target", None)
    hydrated = dict(meta)
    if "prompt" in snap:
        hydrated["prompt"] = snap["prompt"]
    if "seed" in snap:
        hydrated["seed"] = snap["seed"]
    if snap.get("recipe") is not None:
        hydrated["recipe"] = snap["recipe"]
    if snap.get("components"):
        hydrated["components"] = dict(snap["components"])
    if snap.get("loras"):
        hydrated["loras"] = list(snap["loras"])
    elif snap.get("lora"):
        hydrated["loras"] = [
            {"path": snap["lora"], "multiplier": snap.get("multiplier", 1.0)}
        ]
    if snap.get("settings") is not None:
        hydrated["requested"] = snap["settings"]
    hydrated["imported"] = False
    hydrated["incomplete"] = False
    return hydrated


def latent_expiry(data, key):
    try:
        tensor, meta, _ = latents.paths_for(data, key)
        if (
            tensor.is_symlink()
            or meta.is_symlink()
            or not tensor.is_file()
            or not meta.is_file()
            or meta.stat().st_size > 8192
        ):
            return None
        info = json.loads(meta.read_bytes())
        expires = min(float(info["expires"]), tensor.stat().st_mtime + latents.TTL)
        if info["job"] == key and expires > time.time():
            return expires
    except (EngineError, OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return None


@router.get("")
def page(
    request: Request,
    mode: Literal["external", "managed", "mock"] = "external",
    sort: Literal["date", "bytes", "duration"] = "date",
    ascending: bool = False,
    series: bool = False,
    slides: bool = False,
    image: str | None = None,
    q: str = Query("", max_length=200),
    profile: str = "",
    favorite: bool = False,
    trash: bool = False,
    collection: int | None = None,
    page: int = Query(1, ge=1, le=1000000),
    limit: int = Query(24, ge=1, le=60),
):
    where = "g.mode=? AND g.trash=?"
    args = [mode, trash]
    if image:
        where += " AND g.id=?"
        args.append(image)
    if q.strip():
        where += " AND instr(g.search,?)>0"
        args.append(q.strip().casefold())
    if profile:
        where += " AND g.profile=?"
        args.append(profile)
    if favorite:
        where += " AND g.favorite=1"
    if collection is not None:
        where += " AND g.id IN (SELECT image_id FROM memberships WHERE collection_id=?)"
        args.append(collection)
    with request.app.state.store.connect() as db:
        total = db.execute(
            "SELECT count(*) FROM gallery g WHERE " + where, args
        ).fetchone()[0]
        metric = {
            "date": "g.created",
            "bytes": "json_extract(g.metadata,'$.bytes')",
            "duration": "json_extract(g.metadata,'$.duration_ms')",
        }[sort]
        direction = " ASC" if ascending else " DESC"
        batch = "coalesce(j.enqueued_at,g.id)"
        order = metric + direction + " NULLS LAST,g.id DESC"
        if series:
            aggregate = "min" if ascending else "max"
            order = (
                f"{aggregate}({metric}) OVER (PARTITION BY {batch}){direction} NULLS LAST,{batch} DESC,"
                + order
            )
        if slides:
            rows = db.execute(
                """SELECT g.id,json_extract(g.metadata,'$.confirmed.width') AS width,
                json_extract(g.metadata,'$.confirmed.height') AS height
                FROM gallery g LEFT JOIN jobs j ON j.id=g.job_id WHERE """
                + where
                + " ORDER BY "
                + order,
                args,
            )
            return [dict(row) for row in rows]
        rows = db.execute(
            """SELECT g.id,g.job_id,g.favorite,g.metadata,j.snapshot,j.enqueued_at
            FROM gallery g LEFT JOIN jobs j ON j.id=g.job_id WHERE """
            + where
            + " ORDER BY "
            + order
            + " LIMIT ? OFFSET ?",
            [*args, limit, (page - 1) * limit],
        )
        items = []
        for row in rows:
            meta = _hydrate_local(
                json.loads(row["metadata"]),
                row["snapshot"] if row["job_id"] else None,
            )
            if series:
                meta["series"] = str(row["enqueued_at"] or row["id"])
            source = meta.get("decode_from") or row["id"]
            if meta.get("decode_from"):
                meta["source_available"] = bool(
                    db.execute(
                        "SELECT 1 FROM gallery WHERE id=? AND trash=0", (source,)
                    ).fetchone()
                )
            if source and (meta.get("keep_latent") or meta.get("source_available")):
                meta["expires"] = latent_expiry(
                    request.app.state.store.path.parent, source
                )
            ids = [
                v[0]
                for v in db.execute(
                    "SELECT collection_id FROM memberships WHERE image_id=?",
                    (row["id"],),
                )
            ]
            items.append(dict(**meta, favorite=bool(row["favorite"]), collections=ids))
        groups = [
            dict(r) for r in db.execute("SELECT * FROM collections ORDER BY name")
        ]
    return {
        "server_time": time.time(),
        "items": items,
        "total": total,
        "collections": groups,
    }


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    favorite: bool | None = None
    trash: bool | None = None
    collection: str | None = Field(default=None, min_length=1, max_length=64)
    remove: int | None = None


@router.patch("/{key}")
def edit(request: Request, key: str, change: Edit):
    with request.app.state.store.connect(write=True) as db:
        lookup(db, key)
        db.execute(
            """UPDATE gallery SET favorite=coalesce(?,favorite), trash=coalesce(?,trash) WHERE id=?""",
            (change.favorite, change.trash, key),
        )
        if change.collection:
            db.execute(
                "INSERT OR IGNORE INTO collections(name) VALUES(?)",
                (change.collection,),
            )
            db.execute(
                "INSERT OR IGNORE INTO memberships SELECT ?,id FROM collections WHERE name=?",
                (key, change.collection),
            )
        if change.remove is not None:
            db.execute(
                "DELETE FROM memberships WHERE image_id=? AND collection_id=?",
                (key, change.remove),
            )
        if change.trash is not None:
            db.execute(
                "UPDATE queue SET revision=revision+1, gallery_revision=gallery_revision+1"
            )
        else:
            db.execute("UPDATE queue SET gallery_revision=gallery_revision+1")
    return Response(status_code=204)


def _purge_items(store, db, keys: list[str]) -> list[str]:
    if not keys:
        return []
    has_legacy = (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='legacy_jobs'"
        ).fetchone()
        is not None
    )
    purged: list[str] = []
    for key in keys:
        row = db.execute(
            "SELECT id, job_id, digest, trash FROM gallery WHERE id=?", (key,)
        ).fetchone()
        if not row or not row["trash"]:
            continue
        job_id = row["job_id"]
        db.execute(
            """INSERT OR REPLACE INTO gallery_purges(id, digest, completed, last_error)
            VALUES(?, ?, 0, NULL)""",
            (key, row["digest"]),
        )
        db.execute("DELETE FROM memberships WHERE image_id=?", (key,))
        db.execute("DELETE FROM gallery WHERE id=?", (key,))
        if has_legacy:
            db.execute("DELETE FROM legacy_jobs WHERE id=?", (key,))
        if job_id:
            jrow = db.execute(
                "SELECT status FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if jrow and jrow["status"] not in ("queued", "running", "cancelling"):
                db.execute("DELETE FROM job_peaks WHERE job_id=?", (job_id,))
                db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
                if has_legacy:
                    db.execute("DELETE FROM legacy_jobs WHERE id=?", (job_id,))
        purged.append(key)
    if purged:
        db.execute(
            "UPDATE queue SET revision=revision+1, gallery_revision=gallery_revision+1"
        )
    return purged


def _unlink_single(store, key: str) -> str | None:
    """Delete media/sidecar/thumbnail files for key. Return error string if any file remains."""
    if not ID.fullmatch(key):
        return "Invalid ID"
    from .latents import paths_for
    from .sdcpp import EngineError

    errors: list[str] = []
    try:
        tensors = paths_for(store.path.parent, key)
    except EngineError:
        errors.append("unsafe latent directory")
        tensors = ()
    for path in (
        *tensors,
        store.image(key),
        store.image(key).with_suffix(".json"),
        store.thumbs / (key + ".webp"),
    ):
        try:
            if path.is_symlink():
                errors.append(f"symlink:{path.name}")
                continue
            if path.exists():
                path.unlink()
            if path.exists():
                errors.append(f"remains:{path.name}")
        except OSError as exc:
            errors.append(f"{path.name}:{exc}")
    return "; ".join(errors) if errors else None


def reconcile_purges(
    store, keys: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Retry file deletion for pending tombstones. Returns (completed_ids, pending_ids)."""
    with store.connect() as db:
        has_table = (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gallery_purges'"
            ).fetchone()
            is not None
        )
        if not has_table:
            return [], []
        if keys is not None:
            targets = list(keys)
        else:
            targets = [
                r["id"]
                for r in db.execute(
                    "SELECT id FROM gallery_purges WHERE completed=0"
                ).fetchall()
            ]
    completed: list[str] = []
    pending: list[str] = []
    for key in targets:
        err = _unlink_single(store, key)
        if err is None:
            completed.append(key)
        else:
            log.warning("Deferred gallery purge for %s: %s", key, err)
            pending.append(key)
        with store.connect(write=True) as db:
            db.execute(
                "UPDATE gallery_purges SET completed=?, last_error=? WHERE id=?",
                (1 if err is None else 0, err, key),
            )
    return completed, pending


@router.delete("/trash")
def empty_trash(
    request: Request,
    mode: Literal["external", "managed", "mock"] | None = None,
):
    store = request.app.state.store
    with store.connect(write=True) as db:
        if mode is not None:
            rows = db.execute(
                "SELECT id FROM gallery WHERE trash=1 AND mode=?", (mode,)
            ).fetchall()
        else:
            rows = db.execute("SELECT id FROM gallery WHERE trash=1").fetchall()
        keys = [r["id"] for r in rows]
        purged = _purge_items(store, db, keys)
    completed, pending = reconcile_purges(store, purged)
    if pending:
        return JSONResponse(
            status_code=503,
            content={
                "detail": "purgeIncomplete",
                "deleted": len(completed),
                "pending": len(pending),
            },
        )
    return {"deleted": len(completed), "pending": 0}


@router.delete("/{key}")
def delete_item(request: Request, key: str):
    store = request.app.state.store
    with store.connect(write=True) as db:
        row = lookup(db, key)
        if not row["trash"]:
            raise HTTPException(409, "notInTrash")
        purged = _purge_items(store, db, [key])
    _completed, pending = reconcile_purges(store, purged)
    if pending:
        raise HTTPException(503, "purgeIncomplete")
    return Response(status_code=204)


def original(store, key, *, allow_unindexed=False):
    if not ID.fullmatch(key):
        raise HTTPException(404)
    with store.connect() as db:
        has_purges = (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gallery_purges'"
            ).fetchone()
            is not None
        )
        if (
            has_purges
            and db.execute("SELECT 1 FROM gallery_purges WHERE id=?", (key,)).fetchone()
        ):
            raise HTTPException(404)
        row = db.execute("SELECT digest FROM gallery WHERE id=?", (key,)).fetchone()
        if not row and not allow_unindexed:
            raise HTTPException(404)
    try:
        data = read(store.image(key), PNG_LIMIT)
        if row and hashlib.sha256(data).hexdigest() != row["digest"]:
            raise ValueError()
        return data
    except (ValueError, OSError) as exc:
        raise HTTPException(404) from exc


class Selection(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=100)


@router.post("/move")
def move(request: Request, selection: Selection, trash: bool):
    with request.app.state.store.connect(write=True) as db:
        for key in selection.ids:
            if bool(lookup(db, key)["trash"]) == trash:
                raise HTTPException(409)
            db.execute("UPDATE gallery SET trash=? WHERE id=?", (trash, key))
        db.execute(
            "UPDATE queue SET revision=revision+1, gallery_revision=gallery_revision+1"
        )
    return Response(status_code=204)


@router.post("/archive")
def archive(request: Request, selection: Selection):
    stream = TemporaryFile()  # noqa: SIM115 - closed by the streaming iterator
    try:
        with ZipFile(stream, "w") as archive:
            for key in dict.fromkeys(selection.ids):
                archive.writestr(key + ".png", original(request.app.state.store, key))
                if stream.tell() > 512 * 1024 * 1024:
                    raise HTTPException(413)
        stream.seek(0)
    except BaseException:
        stream.close()
        raise

    def chunks():
        with stream:
            while chunk := stream.read(1024 * 1024):
                yield chunk

    return StreamingResponse(chunks(), media_type="application/zip")


@router.get("/{key}/{kind}")
def media(request: Request, key: str, kind: Literal["png", "clean", "thumb", "json"]):
    store = request.app.state.store
    with store.connect() as db:
        row = lookup(db, key)
    if kind == "json":
        return Response(
            row["metadata"],
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{key}.json"'},
        )
    if kind == "thumb":
        path = store.thumbs / (key + ".webp")
        try:
            if path.exists():
                data = read(path, 2**20)
            else:
                with (
                    thumbnail_slots,
                    Image.open(BytesIO(original(store, key)), formats=["PNG"]) as im,
                ):
                    im.thumbnail((448, 448), Image.Resampling.LANCZOS)
                    buf = BytesIO()
                    im.save(
                        buf,
                        format="WEBP",
                        quality=84,
                        exif=b"",
                        icc_profile=b"",
                        xmp=b"",
                    )
                    data = buf.getvalue()
                atomic(path, data)
            return Response(
                data,
                media_type="image/webp",
                headers={"Cache-Control": "private, max-age=86400"},
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(404) from exc
    data = original(store, key)
    if kind == "clean":
        data = clean_png(data)
    return Response(data, media_type="image/png")
