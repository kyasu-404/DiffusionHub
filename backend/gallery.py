"""Paginated history, organization and on-demand media."""

import hashlib
import json
from io import BytesIO
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .history import ID, PNG_LIMIT, atomic, clean_png, read

thumbnail_slots = BoundedSemaphore(2)
router = APIRouter(prefix="/api/gallery")


def lookup(db, key):
    if not ID.fullmatch(key):
        raise HTTPException(404)
    row = db.execute("SELECT * FROM gallery WHERE id=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404)
    return row


@router.get("")
def page(
    request: Request,
    mode: Literal["external", "managed", "mock"] = "external",
    q: str = Query("", max_length=200),
    profile: str = "",
    favorite: bool = False,
    trash: bool = False,
    collection: int | None = None,
    page: int = Query(1, ge=1, le=1000000),
    limit: int = Query(24, ge=1, le=60),
):
    where = "mode=? AND trash=?"
    args = [mode, trash]
    if q.strip():
        where += " AND instr(search,?)>0"
        args.append(q.strip().casefold())
    if profile:
        where += " AND profile=?"
        args.append(profile)
    if favorite:
        where += " AND favorite=1"
    if collection is not None:
        where += " AND id IN (SELECT image_id FROM memberships WHERE collection_id=?)"
        args.append(collection)
    with request.app.state.store.connect() as db:
        total = db.execute(
            "SELECT count(*) FROM gallery WHERE " + where, args
        ).fetchone()[0]
        rows = db.execute(
            """SELECT id,favorite,metadata FROM gallery WHERE """
            + where
            + " ORDER BY created DESC,id DESC LIMIT ? OFFSET ?",
            [*args, limit, (page - 1) * limit],
        )
        items = []
        for row in rows:
            meta = json.loads(row["metadata"])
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
    return {"items": items, "total": total, "collections": groups}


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
    return Response(status_code=204)


def original(store, key, *, allow_unindexed=False):
    if not ID.fullmatch(key):
        raise HTTPException(404)
    with store.connect() as db:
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
