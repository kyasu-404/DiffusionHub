"""Portable, allow-listed generation records. No engine URLs or raw DGL."""

import hashlib
import logging
import os
import re
from datetime import UTC, datetime
from io import BytesIO
from typing import Literal
from uuid import uuid4

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .engine import PROFILES, Snapshot
from .profiles import Adapter, Settings

log = logging.getLogger(__name__)
ID = re.compile("[a-f0-9]{32}")
PNG_LIMIT = 32 * 1024**2


def read(path, limit):
    if path.parent.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File too large")
    return data


def atomic(path, data):
    if path.parent.is_symlink():
        raise ValueError("Invalid directory")
    temp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        if hasattr(os, "O_DIRECTORY"):
            dir_fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        temp.unlink(missing_ok=True)


def inspect_png(data):
    with Image.open(BytesIO(data), formats=["PNG"]) as im:
        if im.width * im.height > 4096**2 or im.is_animated:
            raise ValueError("Invalid PNG")
        im.verify()
    with Image.open(BytesIO(data), formats=["PNG"]) as im:
        im.load()
        return im.size


def clean_png(data, *, keep_color=False):
    """Keep the original compressed pixels, palette and transparency."""
    out = bytearray(data[:8])
    pos = 8
    while pos + 12 <= len(data):
        end = pos + 12 + int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        if kind in (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND") or (
            keep_color
            and kind in (b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT", b"cICP")
        ):
            out.extend(data[pos:end])
        if kind == b"IEND" and end <= len(data):
            return bytes(out)
        pos = end
    raise ValueError("Incomplete PNG")


def safe(value):
    secret = os.getenv("DIFFUSIONHUB_KEY")
    if secret and (len(secret) >= 6 or value == secret):
        value = value.replace(secret, "[redacted]")
    # Catalog IDs can contain relative subdirectories. Never export local paths.
    value = re.sub(
        r"(?i)\b(?:https?://|bearer\s+|(?:api[_-]?key|token|password)\s*[:=]\s*)\S+",
        "[redacted]",
        value,
    )
    return re.sub(
        r"(?<![\w.-])(?:[A-Za-z]:[\\/]|[\\/]\S|\.\.[\\/])[^\n]*",
        "[redacted]",
        value,
    )


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Actual(Fields):
    width: int
    height: int
    seed: int | None = Field(default=None, ge=0, lt=2**32)
    steps: int | None = None
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None


class Timings(Fields):
    source: Literal["engine", "polled", "mock"] = "polled"
    queue_wait_ms: int | None = None
    execution_ms: int | None = None
    total_ms: int | None = None
    engine_queue_ms: int | None = None
    preparing_ms: int | None = None
    loading_ms: int | None = None
    prompt_ms: int | None = None
    sampling_ms: int | None = None
    decoding_ms: int | None = None
    saving_ms: int | None = None
    unmeasured_ms: int | None = None
    nested_loading_ms: int | None = None
    nested_preparing_ms: int | None = None
    steps_completed: int | None = None
    steps_total: int | None = None
    passes: int | None = None
    step_avg_ms: float | None = None


class Record(Fields):
    keep_latent: bool = Field(default=False, exclude_if=lambda value: not value)
    decode_from: str | None = Field(
        default=None, pattern="^[a-f0-9]{32}$", exclude_if=lambda value: value is None
    )
    schema_version: Literal[1] = 1
    id: str = Field(pattern="^[a-f0-9]{32}$")
    mode: Literal["mock", "external", "managed"]
    created: datetime
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    model: str
    model_version: str | None
    engine_version: str | None
    duration_ms: int | None
    engine_ms: int | None = None
    timings: Timings | None = None
    bytes: int
    profile: str
    prompt: str
    seed: int = Field(ge=0, lt=2**32)
    recipe: str | None
    components: dict[str, str]
    loras: list[Adapter]
    requested: Settings | None
    size: tuple[int, int]
    steps: int | None
    confirmed: Actual


def observations(reply):
    result = {}
    progress = reply.get("progress")
    elapsed = progress.get("elapsed_ms") if isinstance(progress, dict) else None
    if all(type(reply.get(k)) is int for k in ("started", "completed")):
        elapsed = reply["completed"] - reply["started"]
    if type(elapsed) is int and elapsed >= 0:
        result["engine_ms"] = elapsed
    source = reply["result"]["images"][0].get("generation_info")
    # Only unique literal bindings from standard single-pass generated programs.
    if isinstance(source, str) and len(source) < 256000:
        for name, key in (
            ("seed", "seed"),
            ("steps", "steps"),
            ("sample_steps", "steps"),
            ("cfg_scale", "cfg"),
            ("method", "sampler"),
            ("sample_method", "sampler"),
            ("scheduler", "scheduler"),
        ):
            matches = re.findall(r"(?m)^[ \t]*" + name + r"[ \t]*=[ \t]*(.*)$", source)
            if len(matches) != 1:
                continue
            literal = matches[0].strip()
            if (
                key in ("seed", "steps")
                and re.fullmatch(r"[0-9]{1,10}", literal)
                and int(literal) < 2**32
            ):
                result[key] = int(literal)
            elif key == "cfg" and re.fullmatch(r"\d{1,4}(?:\.\d+)?", literal):
                result[key] = float(literal)
            elif key in ("sampler", "scheduler") and re.fullmatch(
                r'"[a-zA-Z0-9_.+-]{1,64}"', literal
            ):
                result[key] = literal[1:-1]
    return result


def portable(record):
    def scrub(x):
        if isinstance(x, str):
            return safe(x)
        if isinstance(x, list):
            return [scrub(v) for v in x]
        if isinstance(x, dict):
            return {k: scrub(v) for k, v in x.items()}
        return x

    if any(not re.fullmatch(r"[a-zA-Z0-9_]+", k) for k in record.components):
        raise ValueError("Invalid slot")
    data = record.model_dump(mode="json")
    # Keep structural fields and integrity digests intact, only redact user/engine text.
    for key in (
        "model",
        "model_version",
        "recipe",
        "engine_version",
        "prompt",
        "components",
        "loras",
        "requested",
        "confirmed",
    ):
        data[key] = scrub(data[key])
    return Record.model_validate(data)


def prepare(store, job, snap, duration=None, observed=None):
    if not ID.fullmatch(job):
        raise ValueError("Invalid ID")
    path = store.image(job)
    data = read(path, PNG_LIMIT)
    width, height = inspect_png(data)
    observed = dict(observed or {})
    engine_ms = observed.pop("engine_ms", None)
    raw_timings = observed.pop("timings", None)
    timings_obj = None
    if isinstance(raw_timings, Timings):
        timings_obj = raw_timings
    elif isinstance(raw_timings, dict):
        try:
            timings_obj = Timings.model_validate(raw_timings)
        except ValueError:
            timings_obj = None
    if snap.mode == "mock":
        observed["seed"] = snap.seed
    adapters = list(snap.loras)
    if not adapters and snap.lora:
        adapters = [Adapter(path=snap.lora, multiplier=snap.multiplier)]
    version = {
        "qwen": "2.1",
        "wai": "v8",
        "janku": "v5",
        "zimage": "v2-Q8_0",
        "recipe_wai-illustrious-v17": "v17.0",
    }.get(snap.profile)
    if version is None and snap.recipe == "wai-illustrious-v17":
        version = "v17.0"
    engine = (
        "DiffusionHub mock 1"
        if snap.mode == "mock"
        else os.getenv("DIFFUSIONHUB_ENGINE_VERSION")
        or (
            f"managed:{os.getenv('DIFFUSIONHUB_ENGINE', 'vanilla')}"
            if snap.mode == "managed"
            else None
        )
    )
    record = portable(
        Record(
            id=job,
            keep_latent=snap.keep_latent,
            decode_from=snap.decode_from,
            mode=snap.mode,
            created=datetime.fromtimestamp(path.stat().st_mtime, UTC),
            sha256=hashlib.sha256(data).hexdigest(),
            model=snap.model,
            model_version=version,
            engine_version=engine,
            duration_ms=duration,
            engine_ms=engine_ms,
            timings=timings_obj,
            bytes=len(data),
            profile=snap.profile,
            prompt=snap.prompt,
            seed=snap.seed,
            recipe=snap.recipe,
            components=dict(snap.components),
            loras=adapters,
            requested=snap.settings,
            size=snap.size,
            steps=snap.steps,
            confirmed=Actual(width=width, height=height, **observed),
        )
    )
    sidecar = path.with_suffix(".json")
    if duration is None and sidecar.exists():
        try:
            old = Record.model_validate_json(read(sidecar, 256 * 1024))
            if (
                old.id == job
                and old.sha256 == record.sha256
                and old.mode == record.mode
                and old.seed == record.seed
                and portable(old) == old
            ):
                return old
        except (ValueError, OSError):
            pass
    atomic(sidecar, record.model_dump_json(indent=2).encode())
    return record


def index(db, r, linked=True, *, local_snap=None):
    prompt_text = local_snap.prompt if (linked and local_snap is not None) else r.prompt
    neg_text = (
        local_snap.settings.negative_prompt
        if (linked and local_snap is not None and local_snap.settings)
        else (r.requested.negative_prompt if r.requested else "")
    )
    search = " ".join(
        [
            prompt_text,
            neg_text,
            str(r.seed),
            str(r.confirmed.seed or 0) if r.confirmed.seed is not None else "",
            r.model,
            *r.components.values(),
            *[l.path for l in r.loras],
        ]
    ).casefold()
    inserted = db.execute(
        """INSERT INTO gallery(id,job_id,mode,created,profile,search,digest,metadata)
    VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
        (
            r.id,
            r.id if linked else None,
            r.mode,
            r.created.isoformat(),
            r.profile,
            search,
            r.sha256,
            r.model_dump_json(),
        ),
    ).rowcount
    if inserted:
        db.execute("UPDATE queue SET gallery_revision=gallery_revision+1")
    return inserted


def backfill(store):
    with store.connect() as db:
        has_legacy = (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='legacy_jobs'"
            ).fetchone()
            is not None
        )
        has_purges = (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gallery_purges'"
            ).fetchone()
            is not None
        )
        purge_clause = (
            " AND NOT EXISTS (SELECT 1 FROM gallery_purges p WHERE p.id=j.id)"
            if has_purges
            else ""
        )
        # Fetch only metadata and legacy BLOB byte length; never pull all BLOBs into RAM at once.
        if has_legacy:
            rows = db.execute(
                f"""SELECT j.id, j.snapshot, length(l.png) AS legacy_size
                FROM jobs j
                LEFT JOIN gallery g ON j.id=g.id
                LEFT JOIN legacy_jobs l ON j.id=l.id
                WHERE j.status='done' AND g.id IS NULL{purge_clause}"""
            ).fetchall()
        else:
            rows = db.execute(
                f"""SELECT j.id, j.snapshot, NULL AS legacy_size
                FROM jobs j
                LEFT JOIN gallery g ON j.id=g.id
                WHERE j.status='done' AND g.id IS NULL{purge_clause}"""
            ).fetchall()
    for row in rows:
        try:
            job_id = row["id"]
            if not ID.fullmatch(job_id):
                continue
            img_path = store.image(job_id)
            legacy_size = row["legacy_size"]
            if not img_path.exists() and legacy_size:
                if legacy_size > PNG_LIMIT:
                    raise ValueError("Legacy PNG exceeds size limit")
                with store.connect() as db:
                    blob_row = db.execute(
                        "SELECT png FROM legacy_jobs WHERE id=?", (job_id,)
                    ).fetchone()
                if blob_row and blob_row["png"]:
                    blob = bytes(blob_row["png"])
                    if len(blob) > PNG_LIMIT:
                        raise ValueError("Legacy PNG exceeds size limit")
                    inspect_png(blob)
                    atomic(img_path, blob)
            snap = Snapshot.model_validate_json(row["snapshot"])
            record = prepare(store, job_id, snap)
            with store.connect(write=True) as db:
                index(db, record, local_snap=snap)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            log.warning("Cannot index old image %s", row["id"])


def restore(store):
    from .gallery import reconcile_purges

    reconcile_purges(store)
    counts = {"imported": 0, "duplicate": 0, "invalid": 0, "demo": 0}
    for path in sorted(store.images.glob("*.png")):
        try:
            if not ID.fullmatch(path.stem):
                raise ValueError()
            r = Record.model_validate_json(read(path.with_suffix(".json"), 256 * 1024))
            with store.connect() as db:
                has_purges = (
                    db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gallery_purges'"
                    ).fetchone()
                    is not None
                )
                if (
                    has_purges
                    and db.execute(
                        "SELECT 1 FROM gallery_purges WHERE id=? OR digest=?",
                        (path.stem, r.sha256),
                    ).fetchone()
                ):
                    counts["purged"] = counts.get("purged", 0) + 1
                    continue
            if r.mode == "mock":
                counts["demo"] += 1
                continue
            if (
                r.id != path.stem
                or (
                    r.profile not in PROFILES
                    and not r.profile.startswith(("recipe_", "model_"))
                )
                or portable(r) != r
                or (r.engine_version or "").startswith("DiffusionHub mock")
                or any(l.path.startswith("DEMO ·") for l in r.loras)
                or not r.created.tzinfo
            ):
                raise ValueError()
            data = read(path, PNG_LIMIT)
            if (
                len(data) != r.bytes
                or hashlib.sha256(data).hexdigest() != r.sha256
                or inspect_png(data) != (r.confirmed.width, r.confirmed.height)
            ):
                raise ValueError()
            with store.connect(write=True) as db:
                has_purges = (
                    db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gallery_purges'"
                    ).fetchone()
                    is not None
                )
                if (
                    has_purges
                    and db.execute(
                        "SELECT 1 FROM gallery_purges WHERE id=? OR digest=?",
                        (r.id, r.sha256),
                    ).fetchone()
                ):
                    counts["purged"] = counts.get("purged", 0) + 1
                    continue
                if (
                    db.execute(
                        "SELECT 1 FROM gallery WHERE id=? OR digest=?", (r.id, r.sha256)
                    ).fetchone()
                    or db.execute("SELECT 1 FROM jobs WHERE id=?", (r.id,)).fetchone()
                ):
                    counts["duplicate"] += 1
                else:
                    index(db, r, False)
                    counts["imported"] += 1
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            counts["invalid"] += 1
    return counts
