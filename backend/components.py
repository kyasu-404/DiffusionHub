"""Architecture- and metadata-driven model component discovery and compatibility engine.

Determines component roles, architectures, quantization, sizes, and compatibility from:
1. Engine recipes (slot definitions, labels, defaults, features, peer user recipes)
2. Lightweight header inspection of local GGUF and safetensors files (cached by stat)
3. Structured catalog-ID / filename token analysis (works in remote external & mock modes)

Never exposes raw host filesystem paths in returned browser payloads.
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# GGML / GGUF general.file_type -> human-readable quantization name
GGUF_FILE_TYPES: dict[int, str] = {
    0: "FP32",
    1: "FP16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}

DTYPE_LABELS: dict[str, str] = {
    "F16": "FP16",
    "BF16": "BF16",
    "F32": "FP32",
    "F8_E4M3": "FP8",
    "F8_E5M2": "FP8",
    "I8": "INT8",
    "U8": "UINT8",
}

QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"IQ[1-4]_(?:XXS|XS|NL|S|M)|"
    r"TQ[12]_0|"
    r"Q[2-8]_(?:K_(?:S|M|L|XL)|K|0|1)|"
    r"FP8(?:_E4M3(?:FN)?|_E5M2)?|"
    r"BF16|FP16|FP32|F16|F32"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

CATEGORY_DIRS = {
    "diffusion_models",
    "checkpoints",
    "text_encoders",
    "clip_vision",
    "vae",
    "vae_approx",
    "loras",
    "controlnet",
    "embeddings",
}

GENERIC_STEMS = {
    "unet",
    "vae",
    "ae",
    "model",
    "checkpoint",
    "clip_l",
    "clip_g",
    "clip",
    "text_encoder",
    "text_encoder_2",
    "diffusion_pytorch_model",
}

_HEADER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_MAX_CACHE = 512
_MAX_ST_HEADER = 8 * 1024 * 1024


@dataclass(frozen=True)
class ComponentInfo:
    id: str
    category: str
    name: str
    quantization: str | None = None
    size_bytes: int | None = None
    fmt: str = "unknown"
    role: str = "unknown"
    architecture: str = "unknown"
    llm_variant: str | None = None
    llm_size_label: str | None = None
    embedding_length: int | None = None
    projection_dim: int | None = None
    latent_channels: int | None = None
    vae_3d: bool = False
    brand: str | None = None
    lora_role: str | None = None
    accel_kind: str | None = None
    accel_steps: int | None = None
    model_variant: str | None = None


@dataclass
class TargetContext:
    profile_key: str
    recipe_id: str
    architecture: str = "unknown"
    llm_variant: str | None = None
    llm_size_label: str | None = None
    llm_embedding_length: int | None = None
    vae_arch: str = "unknown"
    tae_arch: str = "unknown"
    brand: str | None = None
    needs_vision: bool = False
    peer_defaults: dict[str, set[str]] = field(default_factory=dict)


def strip_dir_prefix(raw: str) -> str:
    return re.sub(r"^@[0-9a-f]+/", "", raw, flags=re.IGNORECASE)


def _norm_quant(token: str | None) -> str | None:
    if not token:
        return None
    up = token.upper()
    if up == "F16":
        return "FP16"
    if up == "F32":
        return "FP32"
    if up.startswith("FP8"):
        return "FP8"
    return up


def extract_quant_from_name(raw: str) -> str | None:
    clean = strip_dir_prefix(raw)
    name = Path(clean).stem
    matches = QUANT_RE.findall(name)
    if not matches:
        return None
    return _norm_quant(matches[-1])


def _read_gguf_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise ValueError("EOF in gguf string len")
    n = struct.unpack("<Q", raw_len)[0]
    if n > 65536:
        raise ValueError("GGUF string too large")
    data = f.read(n)
    if len(data) < n:
        raise ValueError("EOF in gguf string")
    return data.decode("utf-8", "replace")


def _read_gguf_val(f, vtype: int):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        b = f.read(sizes[vtype])
        if len(b) < sizes[vtype]:
            raise ValueError("EOF in gguf scalar")
        if vtype == 4:
            return struct.unpack("<I", b)[0]
        if vtype == 5:
            return struct.unpack("<i", b)[0]
        if vtype == 7:
            return bool(b[0])
        if vtype == 10:
            return struct.unpack("<Q", b)[0]
        return None
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) < 12:
            raise ValueError("EOF in gguf array")
        et, cnt = struct.unpack("<IQ", hdr)
        if cnt > 2_000_000:
            raise ValueError("GGUF array too large")
        if et in sizes:
            f.seek(sizes[et] * cnt, os.SEEK_CUR)
        else:
            for _ in range(min(cnt, 4096)):
                _read_gguf_val(f, et)
            if cnt > 4096:
                raise ValueError("GGUF complex array too large")
        return None
    raise ValueError(f"Unknown GGUF vtype {vtype}")


def _peek_gguf(path: Path) -> dict[str, Any]:
    kv: dict[str, Any] = {}
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            return {}
        hdr = f.read(20)
        if len(hdr) < 20:
            return {}
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", hdr)
        for _ in range(min(n_kv, 96)):
            try:
                k = _read_gguf_str(f)
                raw_vt = f.read(4)
                if len(raw_vt) < 4:
                    break
                vt = struct.unpack("<I", raw_vt)[0]
                v = _read_gguf_val(f, vt)
            except (ValueError, OSError, struct.error):
                break
            if v is not None and (
                k.startswith(("general.", "clip."))
                or k.endswith((".embedding_length", ".block_count", ".projection_dim"))
            ):
                kv[k] = v
    return {"format": "gguf", "kv": kv}


def _peek_safetensors(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        raw_n = f.read(8)
        if len(raw_n) < 8:
            return {}
        n = struct.unpack("<Q", raw_n)[0]
        if n <= 0 or n > _MAX_ST_HEADER:
            return {}
        hdr = json.loads(f.read(n))
    if not isinstance(hdr, dict):
        return {}
    meta = hdr.pop("__metadata__", {})
    if not isinstance(meta, dict):
        meta = {}
    dtype_counts: dict[str, int] = {}
    token_emb_dim = None
    add_emb_dim = None
    vae_conv_in_shape = None
    tae_dec0_shape = None
    has_conditioner = False
    has_first_stage = False
    has_double_blocks = False
    has_conv1 = False
    lora_unet = False
    lora_te1 = False
    lora_te2 = False
    lora_transformer_dim = None
    lora_double_blocks = False
    lora_attn2_dim = None
    t5_emb_dim = None

    for key, val in hdr.items():
        if not isinstance(val, dict):
            continue
        dt = val.get("dtype")
        shape = val.get("shape")
        if isinstance(dt, str):
            # Weight multi-dim tensors higher than scalar alphas
            w = 4 if isinstance(shape, list) and len(shape) >= 2 else 1
            dtype_counts[dt] = dtype_counts.get(dt, 0) + w
        if not isinstance(shape, list):
            continue
        if (
            key.endswith("text_model.embeddings.token_embedding.weight")
            and len(shape) == 2
        ):
            token_emb_dim = shape[1]
        elif (
            key in ("encoder.embed_tokens.weight", "shared.weight") and len(shape) == 2
        ):
            t5_emb_dim = shape[1]
        elif key.endswith("add_embedding.linear_1.weight") and len(shape) == 2:
            add_emb_dim = shape[1]
        elif key.endswith("decoder.conv_in.weight") and len(shape) in (4, 5):
            vae_conv_in_shape = shape
        elif key in ("decoder.layers.0.weight", "decoder.0.weight") and len(shape) == 4:
            tae_dec0_shape = shape
        elif key.startswith("conditioner.embedders."):
            has_conditioner = True
        elif key.startswith("first_stage_model."):
            has_first_stage = True
        elif "double_blocks.0." in key:
            has_double_blocks = True
            if "lora" in key:
                lora_double_blocks = True
        elif key == "conv1.weight":
            has_conv1 = True
        if "lora" in key:
            if key.startswith("lora_unet_"):
                lora_unet = True
                if (
                    "attn2_to_k.lora_down.weight" in key
                    and len(shape) == 2
                    and lora_attn2_dim is None
                ):
                    lora_attn2_dim = shape[1]
            elif key.startswith("lora_te1_"):
                lora_te1 = True
            elif key.startswith("lora_te2_"):
                lora_te2 = True
            elif (
                "transformer_blocks.0." in key
                and "lora.down.weight" in key
                and len(shape) == 2
                and lora_transformer_dim is None
            ):
                lora_transformer_dim = shape[1]

    dominant_dtype = None
    if dtype_counts:
        top = max(dtype_counts.items(), key=lambda kv: kv[1])[0]
        dominant_dtype = DTYPE_LABELS.get(top, top)

    return {
        "format": "safetensors",
        "dtype": dominant_dtype,
        "modelspec_arch": str(
            meta.get("modelspec.architecture")
            or meta.get("ss_base_model_version")
            or ""
        ).strip(),
        "modelspec_title": str(meta.get("modelspec.title") or "").strip(),
        "token_emb_dim": token_emb_dim,
        "t5_emb_dim": t5_emb_dim,
        "add_emb_dim": add_emb_dim,
        "vae_conv_in_shape": vae_conv_in_shape,
        "tae_dec0_shape": tae_dec0_shape,
        "has_conditioner": has_conditioner,
        "has_first_stage": has_first_stage,
        "has_double_blocks": has_double_blocks,
        "has_conv1": has_conv1,
        "lora_unet": lora_unet,
        "lora_te1": lora_te1,
        "lora_te2": lora_te2,
        "lora_transformer_dim": lora_transformer_dim,
        "lora_double_blocks": lora_double_blocks,
        "lora_attn2_dim": lora_attn2_dim,
    }


def _inspect_local_file(
    raw_path: str | Path | None, trusted_roots: tuple[Path, ...] | None = None
) -> tuple[int | None, dict[str, Any]]:
    if not raw_path:
        return None, {}
    try:
        path = Path(raw_path)
        if not path.is_file():
            return None, {}
        resolved = path.resolve()
        if trusted_roots and not any(
            resolved.is_relative_to(root) for root in trusted_roots
        ):
            return None, {}
        st = resolved.stat()
        cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
        if cache_key in _HEADER_CACHE:
            return st.st_size, _HEADER_CACHE[cache_key]
        suffix = resolved.suffix.lower()
        meta: dict[str, Any] = {}
        if suffix == ".gguf":
            meta = _peek_gguf(resolved)
        elif suffix == ".safetensors":
            meta = _peek_safetensors(resolved)
        if len(_HEADER_CACHE) >= _MAX_CACHE:
            _HEADER_CACHE.clear()
        _HEADER_CACHE[cache_key] = meta
        return st.st_size, meta
    except (OSError, ValueError, json.JSONDecodeError, struct.error):
        return None, {}


def _detect_brand(clean_path: str) -> str | None:
    parts = [p.lower() for p in Path(clean_path).parts if p]
    for p in parts:
        if p in CATEGORY_DIRS:
            continue
        if p in ("wai", "janku"):
            return p
    low = clean_path.lower()
    if "wai" in re.split(r"[^a-z0-9]+", low):
        return "wai"
    if "janku" in re.split(r"[^a-z0-9]+", low):
        return "janku"
    return None


def format_readable_name(
    raw_id: str,
    *,
    role: str = "unknown",
    quantization: str | None = None,
    brand: str | None = None,
) -> str:
    """Create a clean human-readable label without @hash prefixes or redundant directories."""
    if not raw_id:
        return ""
    if raw_id.startswith("DEMO"):
        return raw_id
    clean = strip_dir_prefix(raw_id)
    parts = [p for p in clean.split("/") if p]
    if parts and parts[0].lower() in CATEGORY_DIRS:
        parts = parts[1:]
    filename = parts[-1] if parts else clean
    parent = parts[-2] if len(parts) >= 2 else ""
    stem = re.sub(
        r"\.(safetensors|gguf|ckpt|pt|bin)$", "", filename, flags=re.IGNORECASE
    )
    low = stem.lower()

    # Well-known compact names for TAE & standard split components
    if low == "taesdxl" or "taesdxl" in low:
        return "TAESDXL"
    if "taeqi2_1" in low or "taeqi2.1" in low:
        return "TAEQI2.1"
    if "taef1" in low:
        return "TAEF1 (FLUX)"
    if low in ("flux-ae", "flux_ae", "ae") and (
        "flux" in clean.lower() or low == "flux-ae"
    ):
        return "FLUX Autoencoder"

    if role == "lora":
        if "dmd2" in low and "sdxl" in low:
            step = re.search(r"(\d+)\s*step", low)
            return f"DMD2 SDXL ({step.group(1)}-step)" if step else "DMD2 SDXL"
        if "lightning" in low and "sdxl" in low:
            step = re.search(r"(\d+)\s*step", low)
            return (
                f"SDXL Lightning ({step.group(1)}-step)" if step else "SDXL Lightning"
            )
        if "omni-turbo" in low or "chatrlabs" in low:
            ver = re.search(r"v\d+(?:\.\d+)?", low)
            step = re.search(r"(\d+)\s*step", low)
            vtxt = f" {ver.group(0)}" if ver else ""
            stxt = f" ({step.group(1)}-step)" if step else ""
            return f"Qwen Omni Turbo{vtxt}{stxt}"

    # Strip quantization suffix from title because quantization is shown as a dedicated badge
    title_stem = stem
    if quantization:
        title_stem = re.sub(
            r"[-_\s]*" + re.escape(quantization) + r"(?=$|[-_\s])",
            "",
            title_stem,
            flags=re.IGNORECASE,
        )
        # Also remove F16/F32/FP16/FP32 synonyms
        if quantization in ("FP16", "FP32"):
            short_q = "F16" if quantization == "FP16" else "F32"
            title_stem = re.sub(
                r"[-_\s]*" + short_q + r"(?=$|[-_\s])",
                "",
                title_stem,
                flags=re.IGNORECASE,
            )
    title_stem = re.sub(r"[-_]+$", "", title_stem).strip() or stem

    # Special formatting for vision projectors (mmproj)
    is_mmproj = role == "vision_projector" or low.startswith("mmproj")
    if is_mmproj:
        base_mm = re.sub(r"^mmproj[-_\s]*", "", title_stem, flags=re.IGNORECASE)
        words = _title_tokens(base_mm or title_stem)
        return f"{words} (Vision Projector)" if words else "Vision Projector"

    # Generic component names inside a named model folder (e.g. wai/unet, janku/clip_l)
    if low in GENERIC_STEMS and parent:
        prefix = _title_tokens(parent)
        comp = {
            "unet": "UNet",
            "vae": "VAE",
            "ae": "Autoencoder",
            "clip_l": "CLIP-L",
            "clip_g": "CLIP-G",
            "clip": "CLIP",
            "model": "Model",
            "checkpoint": "Checkpoint",
        }.get(low, _title_tokens(title_stem))
        return f"{prefix} · {comp}"

    pretty = _title_tokens(title_stem)
    if parent and brand and brand not in pretty.lower():
        return f"{_title_tokens(parent)} · {pretty}"
    return pretty or filename


def _title_tokens(text: str) -> str:
    acronyms = {
        "sdxl": "SDXL",
        "sd3": "SD3",
        "sd35": "SD3.5",
        "sd15": "SD1.5",
        "dmd2": "DMD2",
        "wai": "WAI",
        "vae": "VAE",
        "tae": "TAE",
        "ae": "AE",
        "unet": "UNet",
        "clip": "CLIP",
        "llm": "LLM",
        "vl": "VL",
        "nsfw": "NSFW",
        "gguf": "GGUF",
        "flux": "FLUX",
        "qwen": "Qwen",
        "qwen3": "Qwen3",
        "qwen3vl": "Qwen3VL",
        "qwen2": "Qwen2",
        "qwen2vl": "Qwen2VL",
        "t5": "T5",
        "t5xxl": "T5-XXL",
        "umt5": "UMT5",
        "lora": "LoRA",
        "dit": "DiT",
    }
    raw_tokens = re.split(r"[_]+|(?<!\d)-(?!\d)|-(?=[A-Za-z])", text)
    out = []
    for tok in raw_tokens:
        if not tok:
            continue
        low = tok.lower()
        if low in acronyms:
            out.append(acronyms[low])
        elif re.fullmatch(r"v\d+(?:\.\d+)*", low):
            out.append(low)
        elif re.fullmatch(r"\d+(?:\.\d+)?b", low):
            out.append(tok.upper())
        elif tok.isupper() and len(tok) <= 5:
            out.append(tok)
        elif any(c.isupper() for c in tok[1:]):
            # Preserve CamelCase like Qwen3VL or IllustriousXL
            out.append(tok)
        else:
            out.append(tok.capitalize())
    return " ".join(out)


def classify_lora_meta(
    path: str,
    *,
    header_arch: str = "unknown",
    quant: str | None = None,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    """Classify a LoRA into architecture/family, role (accelerator/style), kind, and steps."""
    name = Path(strip_dir_prefix(path)).name.lower()
    compact = re.sub(r"[-_\s]+", "", name)
    is_sdxl = "sdxl" in name or header_arch == "sdxl"
    is_qwen_name = any(k in name for k in ("qwen", "omni"))
    is_flux_or_z = any(
        k in name for k in ("flux", "zimage", "z-image", "z_image", "lumina")
    )
    is_sd15 = (
        "sd15" in compact
        or "sd1.5" in name
        or bool(re.search(r"(^|[-_])sd1([-_.]|$)", name))
    )
    is_sd2 = (
        "sd21" in compact
        or "sd2.1" in name
        or bool(re.search(r"(^|[-_])sd2([-_.]|$)", name))
    )
    is_sd3 = "sd3" in name
    is_other_arch = (
        is_flux_or_z
        or is_sd15
        or is_sd2
        or is_sd3
        or any(k in name for k in ("wan2", "chroma", "hidream", "pixart"))
        or header_arch not in ("unknown", "qwen_image", "sdxl")
    )

    if (
        "dmd2" in name
        and not is_qwen_name
        and not is_other_arch
        and header_arch in ("unknown", "sdxl")
    ):
        steps = 8 if "8step" in compact else 4
        return {
            "path": path,
            "family": "sdxl",
            "architecture": "sdxl",
            "role": "accelerator",
            "kind": "dmd2",
            "steps": steps,
            "quantization": quant or extract_quant_from_name(path),
            "sizeBytes": size_bytes,
        }
    if (
        "lightning" in name
        and not is_qwen_name
        and not is_other_arch
        and header_arch in ("unknown", "sdxl")
    ):
        steps = 4 if "4step" in compact else 8
        return {
            "path": path,
            "family": "sdxl",
            "architecture": "sdxl",
            "role": "accelerator",
            "kind": "lightning",
            "steps": steps,
            "quantization": quant or extract_quant_from_name(path),
            "sizeBytes": size_bytes,
        }

    is_qwen_hint = (
        not is_sdxl
        and not is_other_arch
        and (header_arch == "qwen_image" or is_qwen_name or name.startswith("demo"))
    )
    if is_qwen_hint and "4step" in compact:
        return {
            "path": path,
            "family": "qwen",
            "architecture": "qwen_image",
            "role": "accelerator",
            "kind": "qwen_4step",
            "steps": 4,
            "quantization": quant or extract_quant_from_name(path),
            "sizeBytes": size_bytes,
        }
    if is_qwen_hint and "8step" in compact:
        return {
            "path": path,
            "family": "qwen",
            "architecture": "qwen_image",
            "role": "accelerator",
            "kind": "qwen_8step",
            "steps": 8,
            "quantization": quant or extract_quant_from_name(path),
            "sizeBytes": size_bytes,
        }

    if header_arch != "unknown":
        arch = header_arch
    elif is_sdxl:
        arch = "sdxl"
    elif is_qwen_name:
        arch = "qwen_image"
    elif "zimage" in compact or "lumina" in name:
        arch = "z_image"
    elif "flux" in name:
        arch = "flux"
    elif is_sd3:
        arch = "sd3"
    elif is_sd15:
        arch = "sd15"
    elif is_sd2:
        arch = "sd2"
    else:
        arch = "unknown"

    fam_map = {
        "qwen_image": "qwen",
        "z_image": "zimage",
        "sdxl": "sdxl",
        "flux": "flux",
        "sd3": "sd3",
        "sd15": "sd15",
        "sd2": "sd2",
    }
    return {
        "path": path,
        "family": fam_map.get(arch, "unknown"),
        "architecture": arch,
        "role": "style",
        "kind": None,
        "steps": None,
        "quantization": quant or extract_quant_from_name(path),
        "sizeBytes": size_bytes,
    }


def inspect_component(
    file_id: str,
    category: str,
    *,
    raw_entry: dict[str, Any] | None = None,
    trusted_roots: tuple[Path, ...] | None = None,
) -> ComponentInfo:
    """Inspect a catalog file entry and infer role, architecture, quantization, size, and readable name."""
    clean = strip_dir_prefix(file_id)
    stem_low = Path(clean).stem.lower()
    compact = re.sub(r"[-_\s]+", "", stem_low)
    suffix = Path(clean).suffix.lower()
    fmt = (
        "gguf"
        if suffix == ".gguf"
        else "safetensors"
        if suffix == ".safetensors"
        else "ckpt"
        if suffix in (".ckpt", ".pt", ".pth", ".bin")
        else "unknown"
    )

    entry = raw_entry or {}
    size_bytes: int | None = (
        int(entry["size"]) if isinstance(entry.get("size"), int) else None
    )
    raw_path = entry.get("path")
    if not raw_path and trusted_roots:
        for root in trusted_roots:
            cand = root / clean
            try:
                if cand.is_file():
                    raw_path = str(cand)
                    break
            except OSError:
                continue
    local_size, hdr = _inspect_local_file(raw_path, trusted_roots)
    if local_size is not None:
        size_bytes = local_size

    brand = _detect_brand(clean)
    quant: str | None = None
    role = "unknown"
    arch = "unknown"
    llm_variant: str | None = None
    llm_size_label: str | None = None
    emb_len: int | None = None
    proj_dim: int | None = None
    latent_ch: int | None = None
    vae_3d = False
    lora_role = None
    accel_kind = None
    accel_steps = None
    model_variant: str | None = None

    # 1. Inspect binary header evidence (highest accuracy)
    if hdr.get("format") == "gguf":
        kv = hdr.get("kv") or {}
        ft = kv.get("general.file_type")
        if isinstance(ft, int) and ft in GGUF_FILE_TYPES:
            quant = GGUF_FILE_TYPES[ft]
        g_arch = str(kv.get("general.architecture") or "").lower()
        g_type = str(kv.get("general.type") or "").lower()
        g_size = str(kv.get("general.size_label") or "").lower()
        g_name = str(kv.get("general.name") or kv.get("general.basename") or "").lower()
        has_vision = bool(kv.get("clip.has_vision_encoder"))
        proj_type = str(kv.get("clip.projector_type") or "").lower()
        for pk in ("clip.vision.projection_dim", "clip.projection_dim"):
            if isinstance(kv.get(pk), int):
                proj_dim = kv[pk]
                break
        for k, v in kv.items():
            if k.endswith(".embedding_length") and isinstance(v, int):
                emb_len = v
                break

        if has_vision or g_type == "mmproj" or g_arch == "clip" or proj_type:
            role = "vision_projector"
            if "qwen3vl" in proj_type or "qwen2vl" in proj_type or "qwen" in proj_type:
                arch = "qwen_image"
                llm_variant = "qwen3vl" if "qwen3vl" in proj_type else "qwen_vl"
        elif g_arch.startswith("qwen_image"):
            role = "diffusion_model"
            arch = "qwen_image"
        elif g_arch in ("lumina2", "z_image", "zimage"):
            role = "diffusion_model"
            arch = "z_image"
        elif g_arch.startswith("flux"):
            role = "diffusion_model"
            arch = "flux"
            model_variant = _detect_model_variant(
                f"{g_arch} {g_name} {g_size} {stem_low}"
            )
        elif g_arch in ("sdxl", "sd3", "sd1", "sd2", "wan", "chroma"):
            role = "diffusion_model"
            arch = "sd15" if g_arch == "sd1" else g_arch
            model_variant = _detect_model_variant(
                f"{g_arch} {g_name} {g_size} {stem_low}"
            )
        elif g_arch in ("qwen3vl", "qwen2vl", "qwen25vl", "qwen2_vl"):
            role = "llm"
            arch = "qwen_image"
            llm_variant = "qwen3vl" if "3" in g_arch else "qwen2vl"
            if g_size:
                llm_size_label = g_size
        elif g_arch in ("qwen3", "qwen2"):
            role = "llm"
            llm_variant = f"{g_arch}_{g_size}" if g_size else g_arch
            if g_size:
                llm_size_label = g_size
            # Pure non-VL Qwen3-4B is used by Z-Image / FLUX.2 Klein
            if g_arch == "qwen3":
                arch = "z_image"
        elif g_arch in ("t5", "t5encoder", "umt5"):
            role = "t5xxl"
        elif g_arch in ("llama", "mistral", "gemma", "gemma2", "gemma3"):
            role = "llm"
            llm_variant = g_arch
            if g_size:
                llm_size_label = g_size

    elif hdr.get("format") == "safetensors":
        quant = _norm_quant(hdr.get("dtype"))
        ms_arch = str(hdr.get("modelspec_arch") or "").lower()
        if hdr.get("token_emb_dim") == 768:
            role = "clip_l"
            arch = "sdxl" if category == "text_encoders" else arch
        elif hdr.get("token_emb_dim") == 1280:
            role = "clip_g"
            arch = "sdxl"
        elif hdr.get("t5_emb_dim") == 4096:
            role = "t5xxl"
        elif hdr.get("tae_dec0_shape"):
            role = "tae"
            latent_ch = int(hdr["tae_dec0_shape"][1])
            if latent_ch == 4:
                if "taesdxl" in compact or "sdxl" in compact:
                    arch = "sdxl"
                elif "taesd" in compact:
                    arch = "sd15"
                else:
                    arch = "sd_4ch"
            elif latent_ch == 16:
                arch = "flux"
            elif latent_ch == 64:
                arch = "qwen_image"
        elif hdr.get("vae_conv_in_shape"):
            role = "vae"
            shape = hdr["vae_conv_in_shape"]
            latent_ch = int(shape[1])
            vae_3d = len(shape) == 5
            if "flux" in ms_arch or (latent_ch == 16 and not vae_3d):
                arch = "flux"
            elif "qwen" in ms_arch or (latent_ch == 16 and vae_3d):
                arch = "qwen_image"
            elif latent_ch == 4:
                arch = "sdxl"
        elif hdr.get("has_conv1") and "qwen" in ms_arch:
            role = "vae"
            arch = "qwen_image"
            vae_3d = True
        elif hdr.get("add_emb_dim") == 2816:
            role = (
                "checkpoint"
                if (hdr.get("has_conditioner") and hdr.get("has_first_stage"))
                else "diffusion_model"
            )
            arch = "sdxl"
        elif hdr.get("has_double_blocks") and not hdr.get("lora_double_blocks"):
            role = "diffusion_model"
            arch = "flux"
        elif (
            hdr.get("lora_unet")
            or hdr.get("lora_te1")
            or hdr.get("lora_te2")
            or hdr.get("lora_transformer_dim")
            or hdr.get("lora_double_blocks")
        ):
            role = "lora"
            if hdr.get("lora_double_blocks"):
                arch = "flux"
            elif hdr.get("lora_transformer_dim") == 4096:
                arch = "qwen_image"
            elif (
                hdr.get("lora_te2")
                or hdr.get("lora_attn2_dim") == 2048
                or hdr.get("lora_unet")
            ):
                arch = "sdxl"
        elif "flux" in ms_arch:
            arch = "flux"
        elif "qwen_image" in ms_arch or "qwen-image" in ms_arch:
            arch = "qwen_image"
        elif "sdxl" in ms_arch or "xl" in ms_arch:
            arch = "sdxl"
        elif "sd3" in ms_arch:
            arch = "sd3"

    # 2. Complement / fallback with category & structured filename tokens
    if quant is None:
        quant = extract_quant_from_name(clean)

    # Strict mmproj / vision projector detection even without local file access
    is_mmproj_name = (
        category in ("clip_vision", "llm_vision")
        or "mmproj" in compact
        or "visionproj" in compact
        or "clipvision" in compact
        or "vitmerger" in compact
        or "projector" in compact
    )
    if is_mmproj_name:
        role = "vision_projector"
        if arch == "unknown" and ("qwen3vl" in compact or "qwen2vl" in compact):
            arch = "qwen_image"
            llm_variant = "qwen3vl" if "qwen3vl" in compact else "qwen2vl"

    if role == "unknown":
        if category == "vae_approx" or re.search(
            r"(^|[^a-z])tae(sd|sdxl|f1|qi|v)?", stem_low
        ):
            role = "tae"
        elif category == "vae":
            role = "vae"
        elif category == "loras":
            role = "lora"
        elif category == "checkpoints":
            role = "checkpoint"
        elif category == "diffusion_models":
            role = "diffusion_model"
        elif category == "text_encoders":
            if re.search(r"clip[-_]?l\b|vit[-_]?l\b", stem_low):
                role = "clip_l"
            elif re.search(r"clip[-_]?g\b|openclip|vit[-_]?bigg", stem_low):
                role = "clip_g"
            elif "t5" in stem_low:
                role = "t5xxl"
            else:
                role = "llm"

    # Refine LLM variant & size label from filename when headers unavailable
    if role in ("llm", "vision_projector"):
        if llm_size_label is None:
            m_sz = re.search(r"(?<![a-z0-9])(\d+(?:\.\d+)?b)(?![a-z0-9])", stem_low)
            if m_sz:
                llm_size_label = m_sz.group(1).lower()
        if llm_variant is None:
            if "qwen3vl" in compact or "qwen3-vl" in stem_low or "qwen3_vl" in stem_low:
                llm_variant = "qwen3vl"
            elif (
                "qwen2vl" in compact or "qwen25vl" in compact or "qwen2.5vl" in compact
            ):
                llm_variant = "qwen2vl"
            elif "qwen3" in compact:
                llm_variant = f"qwen3_{llm_size_label}" if llm_size_label else "qwen3"
            elif "qwen2" in compact:
                llm_variant = "qwen2"
            elif "llama" in compact:
                llm_variant = "llama"
            elif "mistral" in compact:
                llm_variant = "mistral"
            elif "gemma" in compact:
                llm_variant = "gemma"

    if role in ("diffusion_model", "checkpoint") and model_variant is None:
        model_variant = _detect_model_variant(stem_low)

    # Refine architecture from filename if still unknown
    if arch == "unknown":
        if (
            "taeqi" in compact
            or "qwenimage" in compact
            or "omni" in stem_low
            or (llm_variant in ("qwen3vl", "qwen2vl"))
        ):
            arch = "qwen_image"
        elif "zimage" in compact or "lumina2" in compact or "lumina" in stem_low:
            arch = "z_image"
        elif "taef1" in compact or "flux" in stem_low:
            arch = "flux"
        elif (
            "taesdxl" in compact
            or "sdxl" in compact
            or "illustrious" in stem_low
            or "noobai" in compact
            or "pony" in stem_low
            or brand in ("wai", "janku")
        ):
            arch = "sdxl"
        elif "taesd" in compact:
            arch = "sd15"
        elif "sd35" in compact or "sd3.5" in stem_low or "sd3" in compact:
            arch = "sd3"
        elif "sd15" in compact or "sd1.5" in stem_low:
            arch = "sd15"
        elif "wan2" in compact:
            arch = "wan"
        elif "chroma" in stem_low:
            arch = "chroma"
        elif "qwen" in stem_low and role in ("vae", "tae", "diffusion_model", "lora"):
            arch = "qwen_image"
        elif role == "llm" and (llm_variant or "").startswith("qwen3"):
            arch = "z_image"

    if role == "lora":
        lmeta = classify_lora_meta(
            file_id, header_arch=arch, quant=quant, size_bytes=size_bytes
        )
        arch = lmeta["architecture"]
        lora_role = lmeta["role"]
        accel_kind = lmeta["kind"]
        accel_steps = lmeta["steps"]

    readable = format_readable_name(file_id, role=role, quantization=quant, brand=brand)
    return ComponentInfo(
        id=file_id,
        category=category,
        name=readable,
        quantization=quant,
        size_bytes=size_bytes,
        fmt=fmt,
        role=role,
        architecture=arch,
        llm_variant=llm_variant,
        llm_size_label=llm_size_label,
        embedding_length=emb_len,
        projection_dim=proj_dim,
        latent_channels=latent_ch,
        vae_3d=vae_3d,
        brand=brand,
        lora_role=lora_role,
        accel_kind=accel_kind,
        accel_steps=accel_steps,
        model_variant=model_variant,
    )


def _detect_model_variant(text: str) -> str | None:
    low = text.lower()
    compact = re.sub(r"[-_\s]+", "", low)
    if "flux" in low:
        if "klein" in low:
            is_base = "base" in low
            if "9b" in compact:
                return "flux2-klein-base-9b" if is_base else "flux2-klein-9b"
            if "4b" in compact:
                return "flux2-klein-base-4b" if is_base else "flux2-klein-4b"
            if "flux3" in compact:
                return "flux3-klein-base" if is_base else "flux3-klein"
            return None
        if "flux2" in compact or "flux.2" in low:
            if "dev" in low:
                return "flux2-dev"
            return None
        if "schnell" in low:
            return "flux1-schnell"
        if "kontext" in low:
            return "flux1-kontext"
        if "fill" in low:
            return "flux1-fill"
        if "canny" in low:
            return "flux1-canny"
        if "depth" in low:
            return "flux1-depth"
        if "dev" in low:
            return "flux1-dev"
        return None
    if "sd3" in compact or "sd3.5" in low:
        if "35" in compact or "3.5" in low:
            if "large" in low:
                return "sd35-large"
            if "medium" in low:
                return "sd35-medium"
            return None
        if "medium" in low:
            return "sd3-medium"
        return None
    if "sd2" in compact:
        if "512" in low:
            return "sd2-512-checkpoint"
        if "768" in low:
            return "sd2-768-checkpoint"
    return None


def infer_recipe_architecture(
    recipe: dict[str, Any],
    profile_key: str = "",
    infos: dict[str, ComponentInfo] | None = None,
) -> TargetContext:
    """Infer target architecture and slot expectations from recipe metadata and referenced models."""
    rid = str(recipe.get("id") or "").lower()
    rname = str(recipe.get("name") or "").lower()
    rdesc = str(recipe.get("description") or "").lower()
    rurl = str(recipe.get("model_url") or "").lower()
    blob = f"{rid} {rname} {rdesc} {rurl}"
    slots = {s["id"]: s for s in recipe.get("slots", []) if isinstance(s, dict)}
    slot_labels = " ".join(str(s.get("label") or "").lower() for s in slots.values())
    models = recipe.get("models") or {}

    arch = "unknown"
    llm_variant = None
    brand = None
    for b in ("wai", "janku"):
        if profile_key.startswith(b) or b in rid.split("-"):
            brand = b
            break

    # 1. Check explicitly bound diffusion_model / model metadata first
    if infos:
        for primary_slot in ("diffusion_model", "model"):
            fid = models.get(primary_slot)
            if isinstance(fid, str) and fid in infos:
                pinfo = infos[fid]
                if pinfo.architecture != "unknown":
                    arch = pinfo.architecture
                if pinfo.brand and not brand:
                    brand = pinfo.brand

    # 2. Infer from recipe metadata & slot topology
    if arch == "unknown":
        if "qwen-image" in blob or "qwen_image" in blob or "omni" in rid:
            arch = "qwen_image"
        elif "z-image" in blob or "z_image" in blob or "zimage" in profile_key:
            arch = "z_image"
        elif "sdxl" in blob or ("clip_l" in slots and "clip_g" in slots):
            arch = "sdxl"
        elif "flux" in blob:
            arch = "flux"
        elif "sd3" in blob or "sd35" in blob:
            arch = "sd3"
        elif "sd1" in rid or "sd-turbo" in rid:
            arch = "sd15"
        elif "sd2" in rid:
            arch = "sd2"
        elif "wan2" in rid:
            arch = "wan"
        elif "chroma" in rid:
            arch = "chroma"
        elif profile_key == "qwen":
            arch = "qwen_image"
        elif profile_key == "zimage":
            arch = "z_image"
        elif profile_key in ("wai", "wai_dmd2", "janku", "janku_dmd2", "dmd2"):
            arch = "sdxl"

    # 3. Infer LLM variant & size/dimension expectation from llm slot / bound llm / arch
    llm_label = str((slots.get("llm") or {}).get("label") or "").lower()
    llm_size_label = None
    llm_emb_len = None
    if infos and isinstance(models.get("llm"), str) and models["llm"] in infos:
        bound_llm = infos[models["llm"]]
        llm_variant = bound_llm.llm_variant
        llm_size_label = bound_llm.llm_size_label
        llm_emb_len = bound_llm.embedding_length
    if llm_variant is None:
        if "qwen 3 vl" in llm_label or "qwen3vl" in llm_label or arch == "qwen_image":
            llm_variant = "qwen3vl"
        elif "qwen 3" in llm_label or "qwen3" in llm_label or arch == "z_image":
            llm_variant = "qwen3"
        elif "t5" in llm_label or "t5xxl" in slots:
            llm_variant = "t5xxl"
        elif "llama" in llm_label:
            llm_variant = "llama"
        elif "mistral" in llm_label:
            llm_variant = "mistral"
        elif "gemma" in llm_label:
            llm_variant = "gemma"
    if llm_size_label is None:
        m_lbl_sz = re.search(
            r"(?<![a-z0-9])(\d+(?:\.\d+)?b)(?![a-z0-9])", f"{llm_label} {rid}"
        )
        if m_lbl_sz:
            llm_size_label = m_lbl_sz.group(1).lower()
        elif arch == "z_image":
            llm_size_label = "4b"
        elif arch == "qwen_image":
            llm_size_label = "8b"
    if llm_emb_len is None:
        if arch == "z_image" and llm_size_label == "4b":
            llm_emb_len = 2560
        elif arch == "qwen_image" and llm_size_label == "8b":
            llm_emb_len = 4096

    # 4. Decoder family expectations
    if arch in ("z_image", "flux", "chroma"):
        vae_arch = "flux"
        tae_arch = "flux"
    elif arch == "qwen_image":
        vae_arch = "qwen_image"
        tae_arch = "qwen_image"
    elif arch == "sdxl":
        vae_arch = "sdxl"
        tae_arch = "sdxl"
    elif arch in ("sd15", "sd2"):
        vae_arch = "sdxl"
        tae_arch = "sd15"
    elif arch == "sd3":
        vae_arch = "sd3"
        tae_arch = "sd3"
    else:
        vae_arch = (
            "qwen_image"
            if "qwen" in slot_labels
            else "flux"
            if "flux" in slot_labels
            else "unknown"
        )
        tae_arch = vae_arch

    return TargetContext(
        profile_key=profile_key,
        recipe_id=str(recipe.get("id") or ""),
        architecture=arch,
        llm_variant=llm_variant,
        llm_size_label=llm_size_label,
        llm_embedding_length=llm_emb_len,
        vae_arch=vae_arch,
        tae_arch=tae_arch,
        brand=brand,
        needs_vision="llm_vision" in slots,
    )


def collect_peer_defaults(
    target: TargetContext,
    all_recipes: dict[str, dict[str, Any]] | None,
    infos: dict[str, ComponentInfo],
) -> dict[str, set[str]]:
    """Learn recommended component bindings from peer user recipes sharing the same architecture."""
    defaults: dict[str, set[str]] = {}
    if not all_recipes or target.architecture == "unknown":
        return defaults
    for recipe in all_recipes.values():
        if not isinstance(recipe, dict) or not recipe.get("models"):
            continue
        if "video_frames" in recipe.get("defaults", {}):
            continue
        peer_ctx = infer_recipe_architecture(recipe, infos=infos)
        if peer_ctx.architecture != target.architecture:
            continue
        if target.brand and peer_ctx.brand and peer_ctx.brand != target.brand:
            continue
        for slot_id, fid in recipe["models"].items():
            if isinstance(fid, str) and fid in infos:
                defaults.setdefault(slot_id, set()).add(fid)
    return defaults


def evaluate_slot_option(
    target: TargetContext,
    slot_id: str,
    info: ComponentInfo,
    *,
    recipe_default: str | None = None,
    selected_llm: ComponentInfo | None = None,
) -> tuple[bool, int, str | None]:
    """Evaluate whether a catalog file is compatible with a recipe slot and rank it."""
    score = 0
    if recipe_default and info.id == recipe_default:
        score += 120
    if info.id in target.peer_defaults.get(slot_id, ()):
        score += 50
    if target.brand and info.brand == target.brand:
        score += 35

    # --- Vision projector slot (llm_vision / clip_vision) ---
    if slot_id in ("llm_vision", "clip_vision"):
        if info.role != "vision_projector":
            return False, -100, "textEncoderInVisionSlot"
        if (
            target.architecture != "unknown"
            and info.architecture != "unknown"
            and info.architecture != target.architecture
        ):
            return False, -80, "wrongArchitecture"
        # Hard gate: known projector dim MUST match known text encoder embedding length
        if (
            selected_llm
            and selected_llm.embedding_length is not None
            and info.projection_dim is not None
            and selected_llm.embedding_length != info.projection_dim
        ):
            return False, -120, "dimMismatch"
        if (
            selected_llm
            and selected_llm.llm_variant
            and info.llm_variant
            and selected_llm.llm_variant.split("_")[0] != info.llm_variant.split("_")[0]
        ):
            return False, -110, "wrongEncoderArch"
        score += 60
        if (
            selected_llm
            and selected_llm.embedding_length is not None
            and info.projection_dim is not None
            and selected_llm.embedding_length == info.projection_dim
        ):
            score += 40
        if (
            selected_llm
            and selected_llm.llm_variant
            and info.llm_variant
            and selected_llm.llm_variant == info.llm_variant
        ):
            score += 25
        return True, score, None

    # --- LLM text encoder slot ---
    if slot_id == "llm":
        if info.role == "vision_projector":
            return False, -200, "mmprojInTextSlot"
        if info.role in ("clip_l", "clip_g", "t5xxl"):
            return False, -120, "wrongEncoderSlot"
        if target.llm_variant == "qwen3vl":
            if info.llm_variant and not info.llm_variant.startswith(
                ("qwen3vl", "qwen2vl", "qwen_vl")
            ):
                return False, -90, "wrongEncoderArch"
            if info.llm_variant and "vl" in info.llm_variant:
                score += 65
        elif target.llm_variant and target.llm_variant.startswith("qwen3"):
            # Pure Qwen3 (e.g. Z-Image 4B / FLUX.2 Klein) must not accept Qwen3VL
            if info.llm_variant and "vl" in info.llm_variant:
                return False, -90, "wrongEncoderArch"
            if info.llm_variant and not info.llm_variant.startswith("qwen3"):
                return False, -90, "wrongEncoderArch"
            if info.llm_variant and info.llm_variant.startswith("qwen3"):
                score += 65
        elif target.llm_variant and info.llm_variant:
            if not info.llm_variant.startswith(target.llm_variant):
                return False, -90, "wrongEncoderArch"
            score += 60
        # Hard gate on known embedding length / parameter size (e.g. 0.6B/8B vs 4B on Z-Image)
        if (
            target.llm_embedding_length is not None
            and info.embedding_length is not None
            and info.embedding_length != target.llm_embedding_length
        ):
            return False, -110, "wrongEncoderSize"
        if (
            target.llm_size_label is not None
            and info.llm_size_label is not None
            and info.llm_size_label != target.llm_size_label
        ):
            return False, -105, "wrongEncoderSize"
        if (
            info.architecture == target.architecture
            and target.architecture != "unknown"
        ):
            score += 30
        return True, score, None

    # --- CLIP-L / CLIP-G / T5-XXL slots ---
    if slot_id == "clip_l":
        if info.role == "vision_projector":
            return False, -200, "mmprojInTextSlot"
        if info.role not in ("clip_l", "unknown"):
            return False, -100, "wrongEncoderSlot"
        if info.role == "clip_l":
            score += 60
        return True, score, None

    if slot_id == "clip_g":
        if info.role == "vision_projector":
            return False, -200, "mmprojInTextSlot"
        if info.role not in ("clip_g", "unknown"):
            return False, -100, "wrongEncoderSlot"
        if info.role == "clip_g":
            score += 60
        return True, score, None

    if slot_id in ("t5xxl", "t5"):
        if info.role == "vision_projector":
            return False, -200, "mmprojInTextSlot"
        if info.role not in ("t5xxl", "unknown"):
            return False, -100, "wrongEncoderSlot"
        if info.role == "t5xxl":
            score += 60
        return True, score, None

    # --- Full VAE slot ---
    if slot_id == "vae":
        if info.role == "tae" or info.category == "vae_approx":
            return False, -150, "taeInVaeSlot"
        if target.vae_arch == "sdxl":
            if info.architecture not in ("sdxl", "sd15", "sd2", "unknown"):
                return False, -100, "wrongVaeArch"
            if info.latent_channels is not None and info.latent_channels != 4:
                return False, -100, "wrongVaeArch"
            if info.architecture == "sdxl":
                score += 55
        elif target.vae_arch == "flux":
            if info.architecture not in ("flux", "z_image", "unknown"):
                return False, -100, "wrongVaeArch"
            if info.latent_channels is not None and (
                info.latent_channels != 16 or info.vae_3d
            ):
                return False, -100, "wrongVaeArch"
            if info.architecture == "flux":
                score += 65
        elif target.vae_arch == "qwen_image":
            if info.architecture not in ("qwen_image", "unknown"):
                return False, -100, "wrongVaeArch"
            if info.latent_channels == 4:
                return False, -100, "wrongVaeArch"
            if info.architecture == "qwen_image":
                score += 65
        elif (
            target.vae_arch != "unknown"
            and info.architecture != "unknown"
            and info.architecture != target.vae_arch
        ):
            return False, -100, "wrongVaeArch"
        return True, score, None

    # --- Lightweight TAE slot ---
    if slot_id in ("tae", "taesd"):
        if info.role != "tae" and info.category != "vae_approx":
            return False, -150, "vaeInTaeSlot"
        if target.tae_arch == "sdxl":
            # Reject pure SD1.5 taesd on SDXL; accept sdxl, generic 4ch, or unknown 4ch
            if info.architecture not in ("sdxl", "sd_4ch", "unknown"):
                return False, -100, "wrongTaeArch"
            if info.latent_channels is not None and info.latent_channels != 4:
                return False, -100, "wrongTaeArch"
            if info.architecture in ("sdxl", "sd_4ch"):
                score += 65
        elif target.tae_arch == "sd15":
            if info.architecture not in ("sd15", "sd_4ch", "unknown"):
                return False, -100, "wrongTaeArch"
            if info.latent_channels is not None and info.latent_channels != 4:
                return False, -100, "wrongTaeArch"
            if info.architecture in ("sd15", "sd_4ch"):
                score += 65
        elif target.tae_arch == "qwen_image":
            if info.architecture != "qwen_image":
                return False, -100, "wrongTaeArch"
            score += 65
        elif target.tae_arch == "flux":
            if info.architecture != "flux":
                return False, -100, "wrongTaeArch"
            score += 65
        elif (
            target.tae_arch != "unknown"
            and info.architecture != "unknown"
            and info.architecture != target.tae_arch
        ):
            return False, -100, "wrongTaeArch"
        return True, score, None

    # --- Primary model / diffusion_model slot ---
    if slot_id in ("diffusion_model", "model"):
        if (
            target.architecture == "qwen_image"
            and info.fmt != "gguf"
            and not info.id.startswith("DEMO")
        ):
            return False, -90, "wrongModelArch"
        if (
            target.architecture != "unknown"
            and info.architecture != "unknown"
            and info.architecture != target.architecture
        ):
            return False, -100, "wrongModelArch"
        if (
            target.architecture != "unknown"
            and info.architecture == target.architecture
        ):
            score += 55
        if info.quantization in ("Q4_K_M", "Q8_0", "FP16", "BF16"):
            score += 5
        return True, score, None

    # --- Any other recipe slot (e.g. future controlnet / auxiliary encoder) ---
    if (
        target.architecture != "unknown"
        and info.architecture != "unknown"
        and info.architecture != target.architecture
    ):
        return False, -80, "wrongArchitecture"
    return True, score, None


def evaluate_lora_option(
    target: TargetContext,
    lora_info: ComponentInfo,
    *,
    preferred_kind: str | None = None,
) -> tuple[bool, int, str | None]:
    """Evaluate compatibility of a LoRA against the model architecture."""
    if lora_info.id.startswith("DEMO"):
        return True, 80, None
    if (
        target.architecture != "unknown"
        and lora_info.architecture != "unknown"
        and lora_info.architecture != target.architecture
    ):
        return False, -100, "wrongLoraArch"
    score = 0
    if (
        target.architecture != "unknown"
        and lora_info.architecture == target.architecture
    ):
        score += 50
    if preferred_kind and lora_info.accel_kind == preferred_kind:
        score += 100
    elif lora_info.lora_role == "accelerator":
        score += 30
    return True, score, None


def compatibility_status(
    target: TargetContext,
    slot_id: str,
    info: ComponentInfo,
    *,
    compatible: bool,
    recipe_default: str | None = None,
) -> str:
    """Return 'compatible', 'unknown', or 'incompatible' so unverified files aren't marked verified."""
    if not compatible:
        return "incompatible"
    if info.id.startswith("DEMO"):
        return "compatible"
    if recipe_default and info.id == recipe_default:
        return "compatible"
    if info.id in target.peer_defaults.get(slot_id, ()):
        return "compatible"
    if slot_id in ("clip_l", "clip_g", "t5xxl"):
        return "compatible" if info.role == slot_id else "unknown"
    if slot_id in ("llm_vision", "clip_vision"):
        if info.architecture != "unknown" or info.projection_dim is not None:
            return "compatible"
        return "unknown"
    if slot_id == "lora":
        return "compatible" if info.architecture != "unknown" else "unknown"
    if info.architecture != "unknown":
        return "compatible"
    return "unknown"


def option_dict(
    info: ComponentInfo,
    *,
    compatible: bool,
    recommended: bool,
    reason: str | None,
    compat_status: str | None = None,
) -> dict[str, Any]:
    status = compat_status or ("compatible" if compatible else "incompatible")
    out: dict[str, Any] = {
        "id": info.id,
        "name": info.name,
        "quantization": info.quantization,
        "sizeBytes": info.size_bytes,
        "architecture": info.architecture,
        "role": info.role,
        "compatible": compatible,
        "compatibilityStatus": status,
        "recommended": recommended,
        "reason": reason,
    }
    if info.embedding_length is not None:
        out["embeddingLength"] = info.embedding_length
    if info.projection_dim is not None:
        out["projectionDim"] = info.projection_dim
    if info.llm_variant is not None:
        out["llmVariant"] = info.llm_variant
    if info.llm_size_label is not None:
        out["llmSizeLabel"] = info.llm_size_label
    if info.role == "lora":
        out["path"] = info.id
        out["loraRole"] = info.lora_role
        out["accelKind"] = info.accel_kind
        out["accelSteps"] = info.accel_steps
    return out


def discover_extra_recipes(
    existing_templates: dict[str, dict[str, Any]],
    recipes: dict[str, dict[str, Any]],
    infos: dict[str, ComponentInfo],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Discover newly installed models/user recipes beyond built-in profiles.

    Uses exact variant matching for multi-variant families (e.g. FLUX Dev vs Schnell vs Klein)
    so incompatible steps/encoders are never bound silently.
    """
    covered_primary: set[str] = set()
    covered_recipes: set[str] = set()
    legacy_aliases = {"dmd2", "wai_dmd2", "janku_dmd2"}
    for pid, tpl in existing_templates.items():
        if pid in legacy_aliases:
            continue
        covered_recipes.add(tpl["recipe"])
        comps = tpl.get("initial", {}).get("components") or {}
        for slot_id in ("diffusion_model", "model"):
            if comps.get(slot_id):
                covered_primary.add(comps[slot_id])

    discovered: list[tuple[str, str, dict[str, Any]]] = []
    # 1. User-defined recipes whose primary model is present and not already covered
    for rid, recipe in sorted(recipes.items()):
        if rid in covered_recipes or recipe.get("source") != "user":
            continue
        if "video_frames" in recipe.get("defaults", {}):
            continue
        models = recipe.get("models") or {}
        primary = models.get("diffusion_model") or models.get("model")
        if not isinstance(primary, str) or primary not in infos:
            continue
        if primary in covered_primary:
            continue
        profile_id = f"recipe_{re.sub(r'[^a-zA-Z0-9_-]+', '_', rid)}"
        display = str(recipe.get("name") or rid)
        covered_primary.add(primary)
        covered_recipes.add(rid)
        discovered.append((profile_id, display, recipe))

    # 2. Uncovered standalone diffusion models or checkpoints mapped strictly by variant
    single_arch_builtin = {
        "sd15": ("sd1-checkpoint",),
        "chroma": ("chroma",),
    }
    for fid, info in sorted(infos.items()):
        if info.role not in ("diffusion_model", "checkpoint"):
            continue
        if fid in covered_primary:
            continue
        matched_recipe = None
        if info.model_variant and info.model_variant in recipes:
            cand = recipes[info.model_variant]
            if "video_frames" not in cand.get("defaults", {}):
                matched_recipe = cand
        elif info.architecture in single_arch_builtin:
            matched_recipe = next(
                (
                    recipes[r]
                    for r in single_arch_builtin[info.architecture]
                    if r in recipes
                    and "video_frames" not in recipes[r].get("defaults", {})
                ),
                None,
            )
        if not matched_recipe:
            continue
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", Path(strip_dir_prefix(fid)).stem).strip(
            "_"
        )[:40]
        profile_id = f"model_{slug.lower()}"
        if profile_id in existing_templates or any(
            d[0] == profile_id for d in discovered
        ):
            continue
        # Bind this specific primary model onto a shallow copy of the builtin recipe
        primary_slot = (
            "model"
            if any(s["id"] == "model" for s in matched_recipe.get("slots", []))
            else "diffusion_model"
        )
        bound = {
            **matched_recipe,
            "models": {**(matched_recipe.get("models") or {}), primary_slot: fid},
        }
        covered_primary.add(fid)
        discovered.append((profile_id, info.name, bound))

    return discovered
