"""Private, bounded cache for a small allow-list of tested managed graphs."""

import ast
import hashlib
import json
import math
import os
import re
import time

from .history import ID, atomic
from .managed import verified_tiles
from .sdcpp import EngineError

BUILD = "fb6627d0d7803392c180de4b325d23adae82b42299706d892bf021a039957ecb"
TTL = 86400
CAP = 64 * 1024**2
QWEN = "qwen-image-21"
V8 = "wai-sdxl-flex"
V17 = "wai-illustrious-v17"
SD_TAE = "vae_approx/taesdxl.safetensors"
DMD = "dmd2_sdxl_4step_lora_fp16.safetensors"
SPECS = {
    QWEN: {
        "models": {
            "diffusion_model": "diffusion_models/qwen-image-2.1-omni-v0.2-Q4_K_M.gguf",
            "llm": "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "llm_vision": "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            "tae": "vae_approx/taeqi2_1.safetensors",
        },
        "lora": "chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors",
        "full": "vae/qwen_image_2.1_vae_bf16.safetensors",
        "sampler": "euler",
        "scheduler": "simple",
        "sizes": [768, 1024],
    },
    V8: {
        "models": {
            "diffusion_model": "diffusion_models/wai/unet.safetensors",
            "clip_l": "text_encoders/wai/clip_l.safetensors",
            "clip_g": "text_encoders/wai/clip_g.safetensors",
            "tae": SD_TAE,
        },
        "lora": DMD,
        "full": "vae/wai/vae.safetensors",
        "sampler": "lcm",
        "scheduler": "discrete",
        "sizes": [1024],
    },
    V17: {
        "models": {
            "model": "checkpoints/WAI-Nsfw-Illustrious-17.safetensors",
            "tae": SD_TAE,
        },
        "lora": DMD,
        "full": None,
        "sampler": "lcm",
        "scheduler": "discrete",
        "sizes": [1024],
    },
}


def enabled(engine):
    return (
        getattr(engine, "mode", None) == "managed"
        and (getattr(engine, "build_digest", None) == BUILD or verified_tiles(engine))
        and engine.backend == "vulkan0"
        and engine.residency == "disk"
        and engine.vae_tiling
        and not engine.disable_f16
        and not engine.extra_args
    )


def files(engine, recipe):
    spec = SPECS.get(recipe)
    if not spec or not enabled(engine):
        raise EngineError("latentUnsupported")
    names = {
        **spec["models"],
        "adapter": "loras/" + spec["lora"],
        "full": spec["full"] or spec["models"]["model"],
    }
    paths = {}
    for slot, name in names.items():
        matches = [
            d / name
            for d in (engine.models_dir, *engine.extra_models_dirs)
            if (d / name).is_file() and (d / name).resolve().is_relative_to(d)
        ]
        if len(matches) != 1:
            raise EngineError("latentUnsupported")
        paths[slot] = matches[0]
    return paths


def capabilities(engine):
    result = {}
    if enabled(engine):
        for recipe, spec in SPECS.items():
            try:
                files(engine, recipe)
            except (EngineError, OSError):
                continue
            result[recipe] = spec
    return result


def relative(value):
    return re.sub(r"^@[0-9a-f]{16}/", "", value)


def check(engine, snap):
    paths = files(engine, snap.recipe)
    spec = SPECS[snap.recipe]
    models = spec["models"].copy()
    if snap.decode_from:
        del models["tae"]
        if spec["full"]:
            models["vae"] = spec["full"]
    s = snap.settings
    if not (
        snap.mode == "managed"
        and s
        and s.vae_tiling
        and s.width == s.height
        and s.width in spec["sizes"]
        and s.width * s.height <= engine.max_pixels
        and s.steps == 4
        and s.cfg == 1
        and s.sampler == spec["sampler"]
        and s.scheduler == spec["scheduler"]
        and not s.negative_prompt
        and s.clip_skip is None
        and s.flow_shift is None
        and not snap.allow_incompatible
        and len(snap.loras) == 1
        and snap.loras[0].multiplier == 1
        and relative(snap.loras[0].path).removeprefix("loras/") == spec["lora"]
        and {k: relative(v) for k, v in snap.components if v} == models
    ):
        raise EngineError("latentUnsupported")
    return paths


def decode_request(engine, snap, key):
    if not snap.keep_latent or snap.decode_from:
        raise EngineError("latentExpired")
    verify(engine, snap, key)
    components = dict(snap.components)
    del components["tae"]
    if full := SPECS[snap.recipe]["full"]:
        components["vae"] = full
    return snap.model_copy(
        update={
            "keep_latent": False,
            "decode_from": key,
            "components": tuple(components.items()),
            "settings": snap.settings.model_copy(update={"vae_tiling": True}),
        }
    )


def cache(data):
    folder = data / "managed-output" / "latents"
    if folder.parent.is_symlink() or folder.is_symlink():
        raise EngineError("latentUnsupported")
    return folder


def paths_for(data, key):
    if not ID.fullmatch(key):
        raise EngineError("latentExpired")
    return tuple(
        cache(data) / (key + suffix) for suffix in (".npy", ".json", ".part.npy")
    )


def cleanup(data, reserve=0):
    entries = []
    now = time.time()
    for path in cache(data).glob("*.npy"):
        key = path.name.split(".")[0]
        if not ID.fullmatch(key):
            continue
        try:
            age = now - path.lstat().st_mtime
            if age >= TTL or path.is_symlink() or path.name.endswith(".part.npy"):
                for item in paths_for(data, key):
                    item.unlink(missing_ok=True)
            else:
                meta = path.with_suffix(".json")
                entries.append((age, path, path.stat().st_size + meta.stat().st_size))
        except FileNotFoundError:
            path.unlink(missing_ok=True)
    total = sum(e[2] for e in entries) + reserve
    for _, path, size in sorted(entries, reverse=True):
        if total <= CAP:
            break
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        total -= size
    for path in cache(data).glob("*.json"):
        if ID.fullmatch(path.stem) and not path.with_suffix(".npy").exists():
            path.unlink(missing_ok=True)


def inspect(path, width, qwen):
    # Only parse a bounded v1 header emitted by this build.
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 * 1024**2:
        raise ValueError
    with path.open("rb") as f:
        if f.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError
        n = int.from_bytes(f.read(2), "little")
        if not 1 <= n <= 1024:
            raise ValueError
        h = ast.literal_eval(f.read(n).decode("ascii").strip())
        shape = h["shape"]
        side = width // (16 if qwen else 8)
        channels = 64 if qwen else 4
        if (
            h["descr"] != "<f4"
            or h.get("fortran_order") is not False
            or shape != (1, channels, side, side)
            or path.stat().st_size != f.tell() + math.prod(shape) * 4
        ):
            raise ValueError
    return {
        "header": json.loads(json.dumps(h)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def identity(engine, snap):
    paths = check(engine, snap)
    return {
        "build": engine.build_digest,
        "recipe": snap.recipe,
        "size": list(snap.size),
        "files": {
            slot: [p.name, p.stat().st_size, p.stat().st_mtime_ns]
            for slot, p in paths.items()
        },
        "space": "dit" if snap.recipe == QWEN else "unet",
        "scale": "wan_vae.hpp@400a530:std64" if snap.recipe == QWEN else "1/0.13025",
        "offset": "wan_vae.hpp@400a530:mean64" if snap.recipe == QWEN else 0,
    }


def publish(engine, snap, key):
    final, meta, tmp = paths_for(engine.data_dir, key)
    info = inspect(tmp, snap.size[0], snap.recipe == QWEN)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, final)
    atomic(
        meta,
        json.dumps(
            {**info, **identity(engine, snap), "job": key, "expires": time.time() + TTL}
        ).encode(),
    )


def verify(engine, snap, key):
    final, meta, _ = paths_for(engine.data_dir, key)
    try:
        if meta.is_symlink() or meta.stat().st_size > 8192:
            raise ValueError
        info = json.loads(meta.read_bytes())
        if info.pop("expires") <= time.time():
            raise ValueError
        expected = {
            **identity(engine, snap),
            **inspect(final, snap.size[0], snap.recipe == QWEN),
            "job": key,
        }
        if info != expected:
            raise ValueError
        return final
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        AttributeError,
        SyntaxError,
        UnicodeError,
    ):
        raise EngineError("latentExpired") from None
