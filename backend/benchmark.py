"""Reproducible performance benchmarks, profiling, image divergence, API and CLI.

Three strictly separated series:
  1. existing: measures the currently configured engine as-is.
  2. ab: compares clean (A) vs modified (B) builds of the SAME base revision
     with identical weights and parameters.
  3. sweep: changes exactly one parameter at a time (separate Qwen scenario).

No external service is ever stopped by benchmark execution. Only one engine runs
at a time. Real GPU benchmarks require explicit opt-in; no-GPU tests use
explicitly marked fixtures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageMath, ImageStat
from pydantic import BaseModel, ConfigDict, Field

from . import components as comp_mod
from . import history, monitor
from .engine import PROFILES
from .external import External, ProgressTracker
from .profiles import (
    Adapter,
    Settings,
    classify_lora,
    match_accelerator,
    native_settings,
    profile_family,
    validate,
    wire_models,
)
from .sdcpp import EngineError
from .sdcpp import png as decode_sdcpp_png

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/benchmarks")

SERIES_VALUES = ("existing", "ab", "sweep")
BENCH_PROFILES = ("wai", "janku", "qwen", "zimage")

# Per-profile single-parameter sweeps (never mix SDXL-only TAESDXL into Qwen or Z-Image).
SWEEP_OPTIONS: dict[str, dict[str, dict]] = {
    "wai": {
        "flash_attn": {
            "label_ru": "Attention (Auto vs Diffusion Flash vs Off)",
            "label_en": "Attention (Auto vs Diffusion Flash vs Off)",
            "variants": [
                {"id": "attn_off", "label": "Attn off", "params": {"attn_type": "off"}},
                {
                    "id": "attn_auto",
                    "label": "Attn auto",
                    "params": {"attn_type": "auto"},
                },
                {
                    "id": "attn_diff_flash",
                    "label": "Diffusion Flash",
                    "params": {"attn_type": "off,diffusion=flash"},
                },
            ],
        },
        "vae_type": {
            "label_ru": "Обычный VAE vs TAESDXL",
            "label_en": "Standard VAE vs TAESDXL",
            "variants": [
                {"id": "vae_std", "label": "VAE", "params": {"vae_type": "vae"}},
                {
                    "id": "vae_taesdxl",
                    "label": "TAESDXL",
                    "params": {"vae_type": "taesdxl"},
                },
            ],
        },
        "vae_tiling": {
            "label_ru": "VAE tiling",
            "label_en": "VAE tiling",
            "variants": [
                {
                    "id": "tiling_off",
                    "label": "Tiling off",
                    "params": {"vae_tiling": False},
                },
                {
                    "id": "tiling_on",
                    "label": "Tiling on",
                    "params": {"vae_tiling": True},
                },
            ],
        },
        "text_encoder_placement": {
            "label_ru": "Текстовый энкодер (GPU vs CPU)",
            "label_en": "Text encoder (GPU vs CPU)",
            "variants": [
                {"id": "te_gpu", "label": "CLIP GPU", "params": {"clip_on_cpu": False}},
                {"id": "te_cpu", "label": "CLIP CPU", "params": {"clip_on_cpu": True}},
            ],
        },
        "lora_variant": {
            "label_ru": "Варианты LoRA",
            "label_en": "LoRA variants",
            "variants": [
                {
                    "id": "lora_none",
                    "label": "No LoRA",
                    "params": {"lora_mode": "none"},
                },
                {
                    "id": "lora_accel",
                    "label": "With LoRA",
                    "params": {"lora_mode": "configured"},
                },
            ],
        },
        "sdxl_lora": {
            "label_ru": "Lightning vs DMD2 (CFG 1)",
            "label_en": "Lightning vs DMD2 (CFG 1)",
            "variants": [
                {
                    "id": "lora_lightning",
                    "label": "Lightning LoRA",
                    "params": {"lora_mode": "lightning"},
                },
                {
                    "id": "lora_dmd2",
                    "label": "DMD2 4-step LoRA",
                    "params": {"lora_mode": "dmd2"},
                },
            ],
        },
        "params_backend": {
            "label_ru": "Режим памяти весов (disk vs cpu)",
            "label_en": "Weight residency (disk vs cpu)",
            "variants": [
                {
                    "id": "residency_disk",
                    "label": "params-backend=disk",
                    "params": {"params_backend": "disk"},
                },
                {
                    "id": "residency_cpu",
                    "label": "params-backend=cpu",
                    "params": {"params_backend": "cpu"},
                },
            ],
        },
        "engine_current": {
            "label_ru": "Сборка Vanilla vs Vega-current (400a530)",
            "label_en": "Vanilla vs Vega-current (400a530)",
            "variants": [
                {
                    "id": "vanilla",
                    "label": "Vanilla 400a530",
                    "params": {"build": "vanilla"},
                },
                {
                    "id": "vega_current",
                    "label": "Vega-current 400a530",
                    "params": {"build": "vega-current"},
                },
            ],
        },
    },
    "qwen": {
        "qwen_decoder": {
            "label_ru": "Полный VAE vs TAEQI2.1 (Qwen)",
            "label_en": "Full VAE vs TAEQI2.1 (Qwen)",
            "variants": [
                {"id": "vae_std", "label": "Full VAE", "params": {"vae_type": "vae"}},
                {
                    "id": "vae_taeqi2_1",
                    "label": "TAEQI2.1",
                    "params": {"vae_type": "taeqi2_1"},
                },
            ],
        },
        "qwen_resolution": {
            "label_ru": "Разрешение Qwen (1024×1024 vs 768×768)",
            "label_en": "Qwen resolution (1024×1024 vs 768×768)",
            "variants": [
                {
                    "id": "res_1024",
                    "label": "1024×1024",
                    "params": {"width": 1024, "height": 1024},
                },
                {
                    "id": "res_768",
                    "label": "768×768 (draft)",
                    "params": {"width": 768, "height": 768},
                },
            ],
        },
        "params_backend": {
            "label_ru": "Режим памяти весов Qwen (disk vs mixed/cpu)",
            "label_en": "Qwen weight residency (disk vs mixed/cpu)",
            "variants": [
                {
                    "id": "residency_disk",
                    "label": "params-backend=disk",
                    "params": {"params_backend": "disk"},
                },
                {
                    "id": "residency_diff_cpu",
                    "label": "diffusion=cpu,te=disk",
                    "params": {"params_backend": "disk,diffusion=cpu"},
                },
                {
                    "id": "residency_cpu",
                    "label": "params-backend=cpu",
                    "params": {"params_backend": "cpu"},
                },
            ],
        },
        "engine_current": {
            "label_ru": "Сборка Vanilla vs Vega-current (Qwen)",
            "label_en": "Vanilla vs Vega-current (Qwen)",
            "variants": [
                {
                    "id": "vanilla",
                    "label": "Vanilla 400a530",
                    "params": {"build": "vanilla"},
                },
                {
                    "id": "vega_current",
                    "label": "Vega-current 400a530",
                    "params": {"build": "vega-current"},
                },
            ],
        },
        "vae_tiling": {
            "label_ru": "VAE tiling (Qwen)",
            "label_en": "VAE tiling (Qwen)",
            "variants": [
                {
                    "id": "tiling_off",
                    "label": "Tiling off",
                    "params": {"vae_tiling": False},
                },
                {
                    "id": "tiling_on",
                    "label": "Tiling on",
                    "params": {"vae_tiling": True},
                },
            ],
        },
        "flash_attn": {
            "label_ru": "Attention Qwen (Auto vs Diffusion Flash)",
            "label_en": "Qwen Attention (Auto vs Diffusion Flash)",
            "variants": [
                {
                    "id": "attn_auto",
                    "label": "Attn auto",
                    "params": {"attn_type": "auto"},
                },
                {
                    "id": "attn_diff_flash",
                    "label": "Diffusion Flash",
                    "params": {"attn_type": "off,diffusion=flash"},
                },
            ],
        },
        "text_encoder_placement": {
            "label_ru": "LLM энкодер (GPU vs CPU)",
            "label_en": "LLM encoder (GPU vs CPU)",
            "variants": [
                {"id": "te_gpu", "label": "LLM GPU", "params": {"clip_on_cpu": False}},
                {"id": "te_cpu", "label": "LLM CPU", "params": {"clip_on_cpu": True}},
            ],
        },
        "lora_variant": {
            "label_ru": "Ускоряющая LoRA Qwen (4-step vs 8-step)",
            "label_en": "Qwen acceleration LoRA (4-step vs 8-step)",
            "variants": [
                {
                    "id": "lora_4step",
                    "label": "4-step LoRA",
                    "params": {"lora_mode": "qwen_4step", "steps": 4},
                },
                {
                    "id": "lora_8step",
                    "label": "8-step LoRA",
                    "params": {"lora_mode": "qwen_8step", "steps": 8},
                },
            ],
        },
    },
    "zimage": {
        "zimage_steps": {
            "label_ru": "Шаги Z-Image (8 vs 6 vs 4)",
            "label_en": "Z-Image steps (8 vs 6 vs 4)",
            "variants": [
                {"id": "steps_8", "label": "8 steps", "params": {"steps": 8}},
                {"id": "steps_6", "label": "6 steps", "params": {"steps": 6}},
                {"id": "steps_4", "label": "4 steps", "params": {"steps": 4}},
            ],
        },
        "zimage_decoder": {
            "label_ru": "FLUX AE vs TAEF1 (Z-Image)",
            "label_en": "FLUX AE vs TAEF1 (Z-Image)",
            "variants": [
                {"id": "vae_std", "label": "FLUX AE", "params": {"vae_type": "vae"}},
                {
                    "id": "vae_taef1",
                    "label": "TAEF1",
                    "params": {"vae_type": "taef1"},
                },
            ],
        },
        "flash_attn": {
            "label_ru": "Attention Z-Image (Auto vs Diffusion Flash)",
            "label_en": "Z-Image Attention (Auto vs Diffusion Flash)",
            "variants": [
                {
                    "id": "attn_auto",
                    "label": "Attn auto",
                    "params": {"attn_type": "auto"},
                },
                {
                    "id": "attn_diff_flash",
                    "label": "Diffusion Flash",
                    "params": {"attn_type": "off,diffusion=flash"},
                },
            ],
        },
        "params_backend": {
            "label_ru": "Режим памяти весов Z-Image (disk vs mixed/cpu)",
            "label_en": "Z-Image weight residency (disk vs mixed/cpu)",
            "variants": [
                {
                    "id": "residency_disk",
                    "label": "params-backend=disk",
                    "params": {"params_backend": "disk"},
                },
                {
                    "id": "residency_diff_cpu",
                    "label": "diffusion=cpu,te=disk",
                    "params": {"params_backend": "disk,diffusion=cpu"},
                },
                {
                    "id": "residency_cpu",
                    "label": "params-backend=cpu",
                    "params": {"params_backend": "cpu"},
                },
            ],
        },
        "engine_current": {
            "label_ru": "Сборка Vanilla vs Vega-current (Z-Image)",
            "label_en": "Vanilla vs Vega-current (Z-Image)",
            "variants": [
                {
                    "id": "vanilla",
                    "label": "Vanilla 400a530",
                    "params": {"build": "vanilla"},
                },
                {
                    "id": "vega_current",
                    "label": "Vega-current 400a530",
                    "params": {"build": "vega-current"},
                },
            ],
        },
    },
}
SWEEP_OPTIONS["janku"] = SWEEP_OPTIONS["wai"]

# Conservative historical duration baseline (seconds per default-size generation)
# Used ONLY for pre-run duration estimation, never reported as measured results.
ESTIMATE_BASE_SECONDS = {"wai": 570.0, "janku": 570.0, "qwen": 450.0, "zimage": 310.0}

METRIC_KEYS = (
    "total_ms",
    "load_ms",
    "text_ms",
    "sample_ms",
    "vae_ms",
    "save_ms",
    "ram_peak",
    "gtt_peak",
    "swap_peak",
    "temp_peak",
    "ssim",
    "psnr",
)

CSV_COLUMNS = (
    "benchmark_id",
    "series",
    "profile",
    "fixture",
    "variant",
    "phase",
    "iteration",
    "order_index",
    "status",
    "total_ms",
    "load_ms",
    "text_ms",
    "sample_ms",
    "vae_ms",
    "save_ms",
    "ram_peak",
    "gtt_peak",
    "swap_peak",
    "temp_peak",
    "ssim",
    "psnr",
    "image_sha256",
    "error",
)

_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def file_sha256(path: Path) -> str | None:
    """Compute streamed SHA-256 of a regular file, cached by (path, size, mtime_ns)."""
    try:
        st = path.stat()
        if not path.is_file():
            return None
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
        if key in _HASH_CACHE:
            return _HASH_CACHE[key]
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(4 * 1024 * 1024):
                h.update(chunk)
        digest = h.hexdigest()
        _HASH_CACHE[key] = digest
        return digest
    except OSError:
        return None


def compute_image_metrics(path_a: Path, path_b: Path) -> dict:
    """Compute PSNR (dB) and windowed SSIM (Wang et al. 2004) between two PNGs.

    Returns dict with keys: ssim (float|None), psnr (float|None), identical (bool),
    and optional error. When images are bit-identical (MSE == 0), ssim=1.0,
    psnr=None, identical=True.
    """
    try:
        with (
            Image.open(path_a, formats=["PNG"]) as im_a,
            Image.open(path_b, formats=["PNG"]) as im_b,
        ):
            rgb_a = im_a.convert("RGB")
            rgb_b = im_b.convert("RGB")
            if rgb_a.size != rgb_b.size:
                return {
                    "ssim": None,
                    "psnr": None,
                    "identical": False,
                    "error": "size_mismatch",
                }
            diff = ImageChops.difference(rgb_a, rgb_b)
            rms = ImageStat.Stat(diff).rms
            mse = sum(r * r for r in rms) / len(rms)
            if mse == 0.0:
                return {"ssim": 1.0, "psnr": None, "identical": True}
            psnr = round(10.0 * math.log10((255.0 * 255.0) / mse), 4)

            # Luminance 8x8 block SSIM using C-accelerated Pillow operations
            x = rgb_a.convert("L").convert("F")
            y = rgb_b.convert("L").convert("F")
            w, h = x.size
            bw = max(1, w // 8)
            bh = max(1, h // 8)
            box = Image.Resampling.BOX
            mu_x = x.resize((bw, bh), box)
            mu_y = y.resize((bw, bh), box)
            xx = ImageMath.lambda_eval(lambda a: a["x"] * a["x"], x=x).resize(
                (bw, bh), box
            )
            yy = ImageMath.lambda_eval(lambda a: a["y"] * a["y"], y=y).resize(
                (bw, bh), box
            )
            xy = ImageMath.lambda_eval(lambda a: a["x"] * a["y"], x=x, y=y).resize(
                (bw, bh), box
            )
            c1 = (0.01 * 255.0) ** 2
            c2 = (0.03 * 255.0) ** 2
            total_ssim = 0.0
            n = bw * bh
            for mx, my, ex2, ey2, exy in zip(
                mu_x.get_flattened_data(),
                mu_y.get_flattened_data(),
                xx.get_flattened_data(),
                yy.get_flattened_data(),
                xy.get_flattened_data(),
                strict=True,
            ):
                sx2 = max(0.0, ex2 - mx * mx)
                sy2 = max(0.0, ey2 - my * my)
                sxy = exy - mx * my
                num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
                den = (mx * mx + my * my + c1) * (sx2 + sy2 + c2)
                total_ssim += num / den if den > 0 else 1.0
            ssim = round(max(-1.0, min(1.0, total_ssim / n)), 6)
            return {"ssim": ssim, "psnr": psnr, "identical": False}
    except (OSError, ValueError, SyntaxError) as exc:
        return {"ssim": None, "psnr": None, "identical": False, "error": str(exc)}


def parse_sd_timings(log_text: str) -> dict:
    """Parse stage timings (ms) and Vulkan device name from stable-diffusion.cpp logs.

    Missing stages are always returned as None, never fabricated as 0.
    """
    load_total = 0.0
    load_seen = False
    text_total = 0.0
    text_seen = False
    sample_total = 0.0
    sample_seen = False
    vae_total = 0.0
    vae_seen = False
    save_total = 0.0
    save_seen = False
    vulkan_device = None

    for line in log_text.splitlines():
        if vulkan_device is None:
            m_vk = re.search(r"ggml_vulkan:\s*0\s*=\s*(.+?)(?:\s*\(|$)", line)
            if m_vk:
                vulkan_device = m_vk.group(1).strip()

        m_sec = re.search(
            r"(?:taking|completed\s+in)\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b",
            line,
            re.IGNORECASE,
        )
        if not m_sec:
            continue
        val = float(m_sec.group(1))
        ms = val if m_sec.group(2).lower() == "ms" else val * 1000.0
        low = line.lower()
        if any(
            k in low
            for k in (
                "loading tensors completed",
                "loading model",
                "loading clip",
                "loading vae",
                "loading tae",
                "loading llm",
                "loading lora",
                "init model",
                "total loading",
            )
        ):
            load_total += ms
            load_seen = True
        elif any(
            k in low
            for k in (
                "get_learned_condition completed",
                "conditioning completed",
                "encode_prompt completed",
                "encode prompt",
                "text encoding",
            )
        ):
            text_total += ms
            text_seen = True
        elif any(k in low for k in ("sampling completed", "sample completed")):
            sample_total += ms
            sample_seen = True
        elif any(
            k in low
            for k in (
                "decode_first_stage completed",
                "vae_decode completed",
                "decoding completed",
                "vae decode",
            )
        ):
            vae_total += ms
            vae_seen = True
        elif any(k in low for k in ("save result image", "saving image", "wrote png")):
            save_total += ms
            save_seen = True

    return {
        "load_ms": round(load_total, 2) if load_seen else None,
        "text_ms": round(text_total, 2) if text_seen else None,
        "sample_ms": round(sample_total, 2) if sample_seen else None,
        "vae_ms": round(vae_total, 2) if vae_seen else None,
        "save_ms": round(save_total, 2) if save_seen else None,
        "vulkan_device": vulkan_device,
    }


def detect_tae_final_decode(log_text: str) -> bool:
    """Detect from sd-cli logs whether TAE was used for final decoding (not preview-only)."""
    low = log_text.lower()
    if "tae_preview_only" in low and "true" in low:
        return False
    if re.search(r"(taesd|taeqi|loading\s+tae|using\s+tae|tiny\s+autoencoder)", low):
        return True
    # stable-diffusion.cpp 400a530 logs "[I] VAE weights: <N> MiB":
    # Full SDXL VAE is ~160 MiB and Qwen VAE is ~242 MiB; TAESDXL is ~4.7 MiB and TAEQI2.1 ~15 MiB.
    m = re.search(r"vae\s+weights:\s*([0-9]+(?:\.[0-9]+)?)\s*mib", low)
    return bool(m and float(m.group(1)) < 40.0)


def build_schedule(
    variants: list[str], *, fast: bool = False, repeats: int = 3
) -> list[dict]:
    """Build deterministic execution order.

    - Fast mode: single alternating pair (1 measured run per variant).
    - Full mode: 1 cold run per variant (tracked separately), 1 warmup per variant,
      then `max(3, repeats)` alternating A/B measured iterations.
    """
    if not variants:
        raise ValueError("At least one variant is required")
    schedule: list[dict] = []
    if fast:
        for idx, variant in enumerate(variants):
            schedule.append(
                {
                    "variant": variant,
                    "phase": "measured",
                    "iteration": 1,
                    "order_index": idx,
                }
            )
        return schedule

    n_repeats = max(3, int(repeats))
    order = 0
    for variant in variants:
        schedule.append(
            {
                "variant": variant,
                "phase": "cold",
                "iteration": 0,
                "order_index": order,
            }
        )
        order += 1
    for variant in variants:
        schedule.append(
            {
                "variant": variant,
                "phase": "warmup",
                "iteration": 0,
                "order_index": order,
            }
        )
        order += 1
    for it in range(1, n_repeats + 1):
        for variant in variants:
            schedule.append(
                {
                    "variant": variant,
                    "phase": "measured",
                    "iteration": it,
                    "order_index": order,
                }
            )
            order += 1
    return schedule


def estimate_plan(
    series: str,
    profile: str,
    variants: list[dict],
    *,
    fast: bool = False,
    repeats: int = 3,
    fixture: bool = False,
    width: int = 1024,
    height: int = 1024,
    steps: int = 4,
) -> dict:
    """Compute pre-run generation counts and estimated wall duration."""
    names = [v["id"] for v in variants]
    schedule = build_schedule(names, fast=fast, repeats=repeats)
    if fixture:
        per_gen = 0.25
    else:
        base = ESTIMATE_BASE_SECONDS.get(profile, 500.0)
        costs = {}
        for variant in variants:
            params = variant["params"]
            area = params.get("width", width) * params.get("height", height)
            costs[variant["id"]] = (
                base
                * max(0.25, area / 1024**2)
                * max(0.25, params.get("steps", steps) / 4)
            )
        per_gen = statistics.mean(costs[s["variant"]] for s in schedule)
    cold = sum(1 for s in schedule if s["phase"] == "cold")
    warmup = sum(1 for s in schedule if s["phase"] == "warmup")
    measured = sum(1 for s in schedule if s["phase"] == "measured")
    return {
        "series": series,
        "profile": profile,
        "fixture": fixture,
        "fast": fast,
        "repeats": 1 if fast else max(3, int(repeats)),
        "variants": variants,
        "generations": len(schedule),
        "cold": cold,
        "warmup": warmup,
        "measured": measured,
        "per_generation_s": round(per_gen, 2),
        "estimated_seconds": round(len(schedule) * per_gen, 1),
        "schedule": schedule,
    }


def _stat_block(values: list[float]) -> dict | None:
    if not values:
        return None
    mn = min(values)
    mx = max(values)
    med = statistics.median(values)
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {
        "median": round(med, 4),
        "min": round(mn, 4),
        "max": round(mx, 4),
        "spread": round(mx - mn, 4),
        "stdev": round(sd, 4),
        "count": len(values),
    }


def summarize_runs(runs: list[dict], baseline_variant: str | None = None) -> dict:
    """Aggregate benchmark iterations per variant.

    Cold starts are stored separately from measured median/spread. Warmup runs
    are excluded from statistics. Missing metrics (None) are ignored rather than
    treated as zero.
    """
    variants_order = list(dict.fromkeys(r["variant"] for r in runs))
    if baseline_variant is None and variants_order:
        baseline_variant = variants_order[0]
    by_variant: dict[str, dict] = {}
    for v in variants_order:
        v_runs = [r for r in runs if r["variant"] == v]
        done_measured = [
            r for r in v_runs if r["phase"] == "measured" and r["status"] == "done"
        ]
        cold_runs = [
            r for r in v_runs if r["phase"] == "cold" and r["status"] == "done"
        ]
        cold = None
        if cold_runs:
            c = cold_runs[0]
            cold = {k: c.get(k) for k in METRIC_KEYS}
            cold["image_id"] = c.get("image_id")
            cold["image_sha256"] = c.get("image_sha256")
        metrics = {}
        for k in METRIC_KEYS:
            vals = [
                float(r[k])
                for r in done_measured
                if r.get(k) is not None and math.isfinite(float(r[k]))
            ]
            metrics[k] = _stat_block(vals)
        sample_image = next(
            (r.get("image_id") for r in done_measured if r.get("image_id")),
            cold["image_id"] if cold else None,
        )
        diag_keys = (
            "available_min",
            "rss_peak",
            "pss_peak",
            "proc_swap_peak",
            "proc_minflt_delta",
            "proc_majflt_delta",
            "sys_pgmajfault_delta",
            "swap_in_pages",
            "swap_out_pages",
            "psi_some_ms",
            "psi_full_ms",
            "psi_some_avg10_peak",
            "psi_full_avg10_peak",
            "io_read_bytes",
            "io_write_bytes",
            "cpu_temp_peak",
            "gpu_temp_peak",
        )
        diagnostics: dict[str, float | None] = {}
        for dk in diag_keys:
            vals = []
            for r in done_measured:
                raw = r.get("raw_metrics") or {}
                mem = raw.get("memory") if isinstance(raw, dict) else None
                if isinstance(mem, dict) and isinstance(mem.get(dk), (int, float)):
                    v_f = float(mem[dk])
                    if math.isfinite(v_f):
                        vals.append(v_f)
            if vals:
                diagnostics[dk] = round(statistics.median(vals), 4)
        by_variant[v] = {
            "variant": v,
            "completed_measured": len(done_measured),
            "total_runs": len(v_runs),
            "failed_runs": sum(1 for r in v_runs if r["status"] != "done"),
            "cold": cold,
            "measured": metrics,
            "diagnostics": diagnostics,
            "sample_image_id": sample_image,
        }

    base_total = (
        by_variant.get(baseline_variant, {}).get("measured", {}).get("total_ms")
        if baseline_variant
        else None
    )
    base_med = base_total["median"] if base_total else None
    for v, info in by_variant.items():
        var_total = info["measured"].get("total_ms")
        var_med = var_total["median"] if var_total else None
        if base_med and var_med and var_med > 0:
            info["speedup_vs_baseline"] = round(base_med / var_med, 4)
        else:
            info["speedup_vs_baseline"] = None

    return {
        "baseline": baseline_variant,
        "variants": by_variant,
    }


def check_ab_compatibility(variant_a: dict, variant_b: dict) -> None:
    """Enforce that A/B build comparisons never mix revisions, weights or settings."""
    if variant_a.get("base_commit") != variant_b.get("base_commit"):
        raise ValueError("A/B variants must share the exact same base revision")
    if variant_a.get("model_hashes") != variant_b.get("model_hashes"):
        raise ValueError("A/B variants must use identical model weights")
    for key in (
        "width",
        "height",
        "steps",
        "cfg",
        "seed",
        "sampler",
        "scheduler",
        "prompt",
    ):
        if variant_a.get(key) != variant_b.get(key):
            raise ValueError(f"A/B parameter mismatch: {key}")


def format_csv(record: dict) -> str:
    """Export benchmark iterations as CSV with empty cells for missing metrics."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for run in record.get("runs", []):
        row = {
            "benchmark_id": record["id"],
            "series": record["series"],
            "profile": record["profile"],
            "fixture": int(bool(record.get("fixture"))),
            **run,
        }
        writer.writerow(
            "" if row.get(col) is None else str(row.get(col)) for col in CSV_COLUMNS
        )
    return buf.getvalue()


def _sanitize_value(value):
    if isinstance(value, str):
        return history.safe(value)
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    return value


def format_json(record: dict) -> str:
    """Export full benchmark record as sanitized JSON without secrets."""
    return json.dumps(_sanitize_value(record), ensure_ascii=False, indent=2)


def detect_driver_info(sys_root: Path = Path("/sys")) -> dict:
    """Collect non-sensitive GPU/Vulkan driver identification."""
    pci, _dev = monitor.amd(sys_root)
    info = {"pci": pci, "vulkan_driver": None, "gpu_name": None}
    try:
        env = dict(os.environ)
        radeon = Path("/usr/share/vulkan/icd.d/radeon_icd.json")
        if radeon.is_file() and "VK_DRIVER_FILES" not in env:
            env["VK_DRIVER_FILES"] = str(radeon)
        out = subprocess.check_output(
            ["vulkaninfo", "--summary"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
            env=env,
        )
        m_name = re.search(r"deviceName\s*=\s*(.+)", out)
        m_drv = re.search(r"driverInfo\s*=\s*(.+)", out)
        if m_name:
            info["gpu_name"] = m_name.group(1).strip()
        if m_drv:
            info["vulkan_driver"] = m_drv.group(1).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def binary_version(binary: Path) -> str | None:
    """Read sd-cli/sd-server version line safely via argv without shell."""
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        text = (proc.stdout or proc.stderr or "").strip()
        return text.splitlines()[0] if text else None
    except (OSError, subprocess.SubprocessError):
        return None


def _fixture_png(
    variant: str,
    profile: str,
    seed: int,
    width: int,
    height: int,
    *,
    delta: int = 0,
) -> bytes:
    """Create deterministic synthetic PNG explicitly stamped FIXTURE · NO GPU."""
    # Keep fixture generation fast even at 1024x1024
    w, h = max(64, min(width, 2048)), max(64, min(height, 2048))
    palettes = {
        "wai": (110, 62, 130),
        "janku": (35, 96, 134),
        "qwen": (78, 66, 175),
    }
    r0, g0, b0 = palettes.get(profile, (70, 80, 120))
    r = max(0, min(255, r0 + delta))
    g = max(0, min(255, g0 + (seed % 31)))
    b = max(0, min(255, b0 + delta))
    im = Image.new("RGB", (w, h), (r, g, b))
    draw = ImageDraw.Draw(im)
    step = max(32, min(w, h) // 16)
    for x in range(0, w, step):
        c = (min(255, r + (x // step) * 4), min(255, g + 18), min(255, b + 12))
        draw.rectangle((x, h // 2, min(w, x + step - 2), h), fill=c)
    scale = max(0.5, min(w, h) / 1024.0)
    draw.rectangle((24, 24, int(520 * scale), int(120 * scale)), fill=(22, 18, 42))
    draw.text(
        (36, 36),
        f"FIXTURE · {variant} · seed {seed}",
        fill="white",
        font=ImageFont.load_default(size=max(12, int(28 * scale))),
    )
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def resolve_variants(
    series: str,
    profile: str,
    sweep_param: str | None = None,
    variants_override: list[dict] | None = None,
) -> list[dict]:
    if variants_override:
        return variants_override
    if series == "existing":
        return [{"id": "existing", "label": "Existing config", "params": {}}]
    if series == "ab":
        return [
            {
                "id": "clean_a",
                "label": "Clean A (historical)",
                "params": {"build": "historical"},
            },
            {
                "id": "patched_b",
                "label": "Patched B (vega)",
                "params": {"build": "vega"},
            },
        ]
    if series == "sweep":
        options = SWEEP_OPTIONS.get(profile)
        if not options:
            raise ValueError("unsupportedArchitecture")
        key = sweep_param or next(iter(options))
        if key not in options:
            raise ValueError(f"Unsupported sweep '{key}' for profile '{profile}'")
        return list(options[key]["variants"])
    raise ValueError(f"Unknown series: {series}")


class BenchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    series: Literal["existing", "ab", "sweep"] = "existing"
    profile: str = Field(default="wai", pattern=r"^[a-zA-Z0-9._-]{1,128}$")
    sweep_param: str | None = None
    execution_mode: Literal["auto", "server", "cli"] = "auto"
    fast: bool = True
    repeats: int = Field(default=3, ge=1, le=20)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=4, ge=1, le=100)
    cfg: float = Field(default=1.0, ge=0, le=30)
    seed: int = Field(default=424242, ge=0, lt=2**32)
    sampler: str = ""
    scheduler: str = ""
    prompt: str = Field(
        default="mountain lake at sunrise, crisp detail, natural light",
        min_length=1,
        max_length=1000,
    )
    negative_prompt: str = Field(default="", max_length=1000)
    max_temp_c: float = Field(default=90.0, ge=40.0, le=115.0)
    fixture: bool = False
    confirm: bool = False
    # Optional overrides for CLI / testing
    components: dict[str, str] = Field(default_factory=dict)
    loras: list[Adapter] = Field(default_factory=list)


def _all_model_dirs(primary: Path) -> list[Path]:
    dirs = [primary]
    raw_extra = os.getenv("DIFFUSIONHUB_EXTRA_MODELS_DIRS", "").strip()
    if raw_extra:
        for item in re.split(r"[:,]", raw_extra):
            part = item.strip()
            if part:
                cand = Path(part)
                if cand.is_dir() and cand not in dirs:
                    dirs.append(cand)
    dh_models = Path("/var/lib/diffusionhub/models")
    if dh_models.is_dir() and dh_models not in dirs:
        dirs.append(dh_models)
    return dirs


def _find_in_model_dirs(
    dirs: list[Path], subdirs: tuple[str, ...], pattern: str
) -> Path | None:
    for root in dirs:
        for sub in subdirs:
            folder = root / sub
            if not folder.is_dir():
                continue
            hit = next((p for p in sorted(folder.glob(pattern)) if p.is_file()), None)
            if hit:
                return hit
    return None


def _find_lora_in_dirs(dirs: list[Path], profile: str, kind: str) -> Path | None:
    """Find a LoRA file matching the profile family and requested accelerator kind."""
    family = profile_family(profile)
    matches: list[tuple[dict, Path]] = []
    for root in dirs:
        folder = root / "loras"
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if not p.is_file():
                continue
            meta = classify_lora(p.name)
            if meta["family"] != family or meta["role"] != "accelerator":
                continue
            if kind == "configured":
                matches.append((meta, p))
            elif meta["kind"] == kind:
                return p
    if kind == "configured" and matches:
        # Prefer lightning/dmd2 in deterministic order
        for pref in ("lightning", "dmd2", "qwen_4step", "qwen_8step"):
            for meta, p in matches:
                if meta["kind"] == pref:
                    return p
        return matches[0][1]
    return None


def _scan_cli_catalog(
    search_dirs: list[Path],
) -> tuple[dict[str, comp_mod.ComponentInfo], dict[str, Path]]:
    """Inspect local model directories using the unified metadata-driven component catalog."""
    infos: dict[str, comp_mod.ComponentInfo] = {}
    id_to_path: dict[str, Path] = {}
    categories = (
        "diffusion_models",
        "checkpoints",
        "text_encoders",
        "clip_vision",
        "vae",
        "vae_approx",
        "loras",
    )
    roots = tuple(d.resolve() for d in search_dirs if d.is_dir())
    for idx, base in enumerate(search_dirs):
        if not base.is_dir():
            continue
        for cat in categories:
            folder = base / cat
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.is_symlink():
                    continue
                if path.suffix.lower() not in (".gguf", ".safetensors", ".ckpt", ".pt"):
                    continue
                rel = path.relative_to(base).as_posix()
                cid = rel if idx == 0 or rel not in infos else f"@extra{idx}/{rel}"
                info = comp_mod.inspect_component(
                    cid,
                    cat,
                    raw_entry={"id": cid, "category": cat, "path": str(path)},
                    trusted_roots=roots,
                )
                infos[cid] = info
                id_to_path[cid] = path
    return infos, id_to_path


def _pick_cli_slot(
    target: comp_mod.TargetContext,
    slot_id: str,
    categories: tuple[str, ...],
    infos: dict[str, comp_mod.ComponentInfo],
    id_to_path: dict[str, Path],
    *,
    requested_id: str | None = None,
    selected_llm: comp_mod.ComponentInfo | None = None,
) -> tuple[str | None, Path | None, comp_mod.ComponentInfo | None]:
    if requested_id:
        matches = [
            cid
            for cid, info in infos.items()
            if info.category in categories
            and comp_mod.strip_dir_prefix(cid)
            == comp_mod.strip_dir_prefix(requested_id)
        ]
        if requested_id in matches:
            matches = [requested_id]
        if len(matches) != 1:
            raise ValueError(f"missingOrAmbiguousModel:{slot_id}")
        cid = matches[0]
        if not comp_mod.evaluate_slot_option(
            target, slot_id, infos[cid], selected_llm=selected_llm
        )[0]:
            raise ValueError(f"incompatibleModel:{slot_id}")
        return cid, id_to_path[cid], infos[cid]
    scored: list[tuple[int, str, comp_mod.ComponentInfo]] = []
    for cid, info in infos.items():
        if info.category not in categories:
            continue
        ok, score, _reason = comp_mod.evaluate_slot_option(
            target, slot_id, info, selected_llm=selected_llm
        )
        if ok:
            scored.append((score, cid, info))
    if not scored:
        return None, None, None
    scored.sort(key=lambda item: (-item[0], item[2].name.lower(), item[1]))
    _sc, best_id, best_info = scored[0]
    return best_id, id_to_path[best_id], best_info


def _pick_cli_lora(
    target: comp_mod.TargetContext,
    infos: dict[str, comp_mod.ComponentInfo],
    id_to_path: dict[str, Path],
    kind: str,
) -> tuple[str | None, Path | None, comp_mod.ComponentInfo | None]:
    candidates: list[tuple[int, str, comp_mod.ComponentInfo]] = []
    for cid, info in infos.items():
        if info.category != "loras" or info.lora_role != "accelerator":
            continue
        ok, score, _reason = comp_mod.evaluate_lora_option(
            target, info, preferred_kind=None if kind == "configured" else kind
        )
        if not ok:
            continue
        if kind != "configured" and info.accel_kind != kind:
            continue
        candidates.append((score, cid, info))
    if not candidates:
        return None, None, None
    if kind == "configured":
        order = {"lightning": 0, "dmd2": 1, "qwen_4step": 2, "qwen_8step": 3}
        candidates.sort(
            key=lambda x: (order.get(x[2].accel_kind or "", 9), -x[0], x[1])
        )
    else:
        candidates.sort(key=lambda x: (-x[0], x[1]))
    _sc, best_id, best_info = candidates[0]
    return best_id, id_to_path[best_id], best_info


def _resolve_model_cli_args(
    profile: str,
    models_dir: Path,
    req: BenchRequest,
    variant_params: dict,
    *,
    effective_out: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build deterministic sd-cli argv using the unified metadata-driven component catalog."""
    args: list[str] = []
    hashed_files: dict[str, Path] = {}
    resolved_ids: dict[str, str] = {}
    prompt = req.prompt
    search_dirs = _all_model_dirs(models_dir)
    infos, id_to_path = _scan_cli_catalog(search_dirs)
    resolved_loras: list[dict] = []
    resolved_decoder = "vae"
    req_comps = req.components or {}
    eff_width = int(variant_params.get("width", req.width))
    eff_height = int(variant_params.get("height", req.height))
    eff_steps = int(variant_params.get("steps", req.steps))

    if profile not in BENCH_PROFILES and not req_comps.get("model"):
        raise ValueError("missingModel:model")
    if req_comps.get("model") and profile in ("qwen", "zimage"):
        raise ValueError("unsupportedArchitecture")
    if req_comps.get("model"):
        target = comp_mod.TargetContext(
            profile_key=profile,
            recipe_id="sdxl-checkpoint",
            architecture="sdxl",
            vae_arch="sdxl",
            tae_arch="sdxl",
        )
        cid, ckpt, _info = _pick_cli_slot(
            target,
            "model",
            ("checkpoints",),
            infos,
            id_to_path,
            requested_id=req_comps.get("model"),
        )
        if not _info or _info.architecture != "sdxl":
            raise ValueError("unsupportedArchitecture")
        if not ckpt or not ckpt.is_file():
            raise ValueError("missingModel:model")
        hashed_files["model"] = ckpt
        resolved_ids["model"] = cid or ckpt.name
        args += ["-m", str(ckpt)]

        if variant_params.get("vae_type") in ("taesdxl", "tae"):
            cid, tae, _info = _pick_cli_slot(
                target,
                "tae",
                ("vae_approx", "vae"),
                infos,
                id_to_path,
                requested_id=req_comps.get("tae"),
            )
            if not tae or not tae.is_file():
                raise ValueError("missingTaesdxl")
            args += ["--taesd", str(tae)]
            hashed_files["tae"] = tae
            resolved_ids["tae"] = cid or tae.name
            resolved_decoder = "tae"
        elif req_comps.get("vae"):
            cid, vae, _info = _pick_cli_slot(
                target,
                "vae",
                ("vae",),
                infos,
                id_to_path,
                requested_id=req_comps.get("vae"),
            )
            if not vae or not vae.is_file():
                raise ValueError("missingModel:vae")
            args += ["--vae", str(vae)]
            hashed_files["vae"] = vae
            resolved_ids["vae"] = cid or vae.name
            resolved_decoder = "vae"
        else:
            resolved_decoder = "builtin_vae"

        lora_mode = variant_params.get("lora_mode")
        if lora_mode in ("configured", "lightning", "dmd2"):
            cid, lora_file, linfo = _pick_cli_lora(target, infos, id_to_path, lora_mode)
            if not lora_file or not lora_file.is_file():
                raise ValueError(f"missingLora:{lora_mode}")
            args += ["--lora-model-dir", str(lora_file.parent)]
            prompt = f"{prompt} <lora:{lora_file.stem}:1.0>"
            hashed_files["lora"] = lora_file
            resolved_ids["lora"] = cid or lora_file.name
            resolved_loras.append(
                {
                    "id": cid or lora_file.name,
                    "multiplier": 1.0,
                    "sha256": file_sha256(lora_file) or "",
                    "family": "sdxl",
                    "role": linfo.lora_role if linfo else "accelerator",
                    "kind": linfo.accel_kind if linfo else lora_mode,
                    "steps": linfo.accel_steps if linfo else None,
                }
            )
    elif profile in ("wai", "janku"):
        target = comp_mod.TargetContext(
            profile_key=profile,
            recipe_id=f"{profile}-sdxl-flex",
            architecture="sdxl",
            vae_arch="sdxl",
            tae_arch="sdxl",
            brand=profile,
        )
        for slot_id, flag, cats in (
            ("diffusion_model", "--diffusion-model", ("diffusion_models",)),
            ("clip_l", "--clip_l", ("text_encoders",)),
            ("clip_g", "--clip_g", ("text_encoders",)),
        ):
            cid, path, _info = _pick_cli_slot(
                target,
                slot_id,
                cats,
                infos,
                id_to_path,
                requested_id=req_comps.get(slot_id),
            )
            if not path or not path.is_file():
                raise ValueError(f"missingModel:{slot_id}")
            hashed_files[slot_id] = path
            resolved_ids[slot_id] = cid or path.name
            args += [flag, str(path)]

        if variant_params.get("vae_type") == "taesdxl":
            cid, tae, _info = _pick_cli_slot(
                target,
                "tae",
                ("vae_approx", "vae"),
                infos,
                id_to_path,
                requested_id=req_comps.get("tae"),
            )
            if not tae or not tae.is_file():
                raise ValueError("missingTaesdxl")
            args += ["--taesd", str(tae)]
            hashed_files["tae"] = tae
            resolved_ids["tae"] = cid or tae.name
            resolved_decoder = "tae"
        else:
            cid, vae, _info = _pick_cli_slot(
                target,
                "vae",
                ("vae",),
                infos,
                id_to_path,
                requested_id=req_comps.get("vae"),
            )
            if not vae or not vae.is_file():
                raise ValueError("missingModel:vae")
            args += ["--vae", str(vae)]
            hashed_files["vae"] = vae
            resolved_ids["vae"] = cid or vae.name

        lora_mode = variant_params.get("lora_mode")
        if lora_mode in ("configured", "lightning", "dmd2"):
            cid, lora_file, linfo = _pick_cli_lora(target, infos, id_to_path, lora_mode)
            if not lora_file or not lora_file.is_file():
                raise ValueError(f"missingLora:{lora_mode}")
            args += ["--lora-model-dir", str(lora_file.parent)]
            prompt = f"{prompt} <lora:{lora_file.stem}:1.0>"
            hashed_files["lora"] = lora_file
            resolved_ids["lora"] = cid or lora_file.name
            resolved_loras.append(
                {
                    "id": cid or lora_file.name,
                    "multiplier": 1.0,
                    "sha256": file_sha256(lora_file) or "",
                    "family": "sdxl",
                    "role": linfo.lora_role if linfo else "accelerator",
                    "kind": linfo.accel_kind if linfo else lora_mode,
                    "steps": linfo.accel_steps if linfo else None,
                }
            )
    elif profile == "zimage":
        target = comp_mod.TargetContext(
            profile_key="zimage",
            recipe_id="z-image-turbo-v2-q8",
            architecture="z_image",
            llm_variant="qwen3",
            llm_size_label="4b",
            llm_embedding_length=2560,
            vae_arch="flux",
            tae_arch="flux",
        )
        diff_id, diff, _ = _pick_cli_slot(
            target,
            "diffusion_model",
            ("diffusion_models",),
            infos,
            id_to_path,
            requested_id=req_comps.get("diffusion_model"),
        )
        llm_id, llm, _ = _pick_cli_slot(
            target,
            "llm",
            ("text_encoders",),
            infos,
            id_to_path,
            requested_id=req_comps.get("llm"),
        )
        for label, cid, p in (("diffusion_model", diff_id, diff), ("llm", llm_id, llm)):
            if not p or not p.is_file():
                raise ValueError(f"missingModel:{label}")
            hashed_files[label] = p
            resolved_ids[label] = cid or p.name
        args += ["--diffusion-model", str(diff), "--llm", str(llm)]
        if variant_params.get("vae_type") in ("taef1", "tae"):
            cid, tae, _ = _pick_cli_slot(
                target,
                "tae",
                ("vae_approx", "vae"),
                infos,
                id_to_path,
                requested_id=req_comps.get("tae"),
            )
            if not tae or not tae.is_file():
                raise ValueError("missingTaef1")
            args += ["--taesd", str(tae)]
            hashed_files["tae"] = tae
            resolved_ids["tae"] = cid or tae.name
            resolved_decoder = "tae"
        else:
            cid, vae, _ = _pick_cli_slot(
                target,
                "vae",
                ("vae",),
                infos,
                id_to_path,
                requested_id=req_comps.get("vae"),
            )
            if not vae or not vae.is_file():
                raise ValueError("missingModel:vae")
            args += ["--vae", str(vae)]
            hashed_files["vae"] = vae
            resolved_ids["vae"] = cid or vae.name
    elif profile == "qwen":
        target = comp_mod.TargetContext(
            profile_key="qwen",
            recipe_id="qwen-image-21",
            architecture="qwen_image",
            llm_variant="qwen3vl",
            vae_arch="qwen_image",
            tae_arch="qwen_image",
            needs_vision=True,
        )
        diff_id, diff, _ = _pick_cli_slot(
            target,
            "diffusion_model",
            ("diffusion_models",),
            infos,
            id_to_path,
            requested_id=req_comps.get("diffusion_model"),
        )
        llm_id, llm, llm_info = _pick_cli_slot(
            target,
            "llm",
            ("text_encoders",),
            infos,
            id_to_path,
            requested_id=req_comps.get("llm"),
        )
        mm_id, mmproj, _ = _pick_cli_slot(
            target,
            "llm_vision",
            ("text_encoders", "clip_vision"),
            infos,
            id_to_path,
            requested_id=req_comps.get("llm_vision"),
            selected_llm=llm_info,
        )
        for label, cid, p in (
            ("diffusion_model", diff_id, diff),
            ("llm", llm_id, llm),
            ("llm_vision", mm_id, mmproj),
        ):
            if not p or not p.is_file():
                raise ValueError(f"missingModel:{label}")
            hashed_files[label] = p
            resolved_ids[label] = cid or p.name
        args += [
            "--diffusion-model",
            str(diff),
            "--llm",
            str(llm),
            "--llm_vision",
            str(mmproj),
        ]
        if variant_params.get("vae_type") == "taeqi2_1":
            cid, tae, _ = _pick_cli_slot(
                target,
                "tae",
                ("vae_approx", "vae"),
                infos,
                id_to_path,
                requested_id=req_comps.get("tae"),
            )
            if not tae or not tae.is_file():
                raise ValueError("missingTaeqi2_1")
            args += ["--taesd", str(tae)]
            hashed_files["tae"] = tae
            resolved_ids["tae"] = cid or tae.name
            resolved_decoder = "tae"
        else:
            cid, vae, _ = _pick_cli_slot(
                target,
                "vae",
                ("vae",),
                infos,
                id_to_path,
                requested_id=req_comps.get("vae"),
            )
            if not vae or not vae.is_file():
                raise ValueError("missingModel:vae")
            args += ["--vae", str(vae)]
            hashed_files["vae"] = vae
            resolved_ids["vae"] = cid or vae.name
        lora_mode = variant_params.get("lora_mode", "qwen_4step")
        if lora_mode != "none":
            target_kind = "qwen_8step" if lora_mode == "qwen_8step" else "qwen_4step"
            cid, lora_file, linfo = _pick_cli_lora(
                target, infos, id_to_path, target_kind
            )
            if not lora_file or not lora_file.is_file():
                raise ValueError(f"missingLora:{target_kind}")
            args += ["--lora-model-dir", str(lora_file.parent)]
            prompt = f"{prompt} <lora:{lora_file.stem}:1.0>"
            hashed_files["lora"] = lora_file
            resolved_ids["lora"] = cid or lora_file.name
            resolved_loras.append(
                {
                    "id": cid or lora_file.name,
                    "multiplier": 1.0,
                    "sha256": file_sha256(lora_file) or "",
                    "family": "qwen",
                    "role": linfo.lora_role if linfo else "accelerator",
                    "kind": linfo.accel_kind if linfo else target_kind,
                    "steps": linfo.accel_steps if linfo else None,
                }
            )
    else:
        raise ValueError(f"unsupportedProfile:{profile}")

    args += [
        "-p",
        prompt,
        "-W",
        str(eff_width),
        "-H",
        str(eff_height),
        "--steps",
        str(eff_steps),
        "--cfg-scale",
        str(req.cfg),
        "-s",
        str(req.seed),
        "--threads",
        str(int(os.getenv("DIFFUSIONHUB_THREADS", "6"))),
    ]
    if req.negative_prompt:
        args += ["-n", req.negative_prompt]
    if req.sampler:
        args += ["--sampling-method", req.sampler]
    if req.scheduler:
        args += ["--scheduler", req.scheduler]

    attn_type = variant_params.get("attn_type")
    if isinstance(attn_type, str) and attn_type:
        args += ["--attn-type", attn_type]
    elif "flash_attn" in variant_params:
        attn_type = "off,diffusion=flash" if variant_params.get("flash_attn") else "off"
        args += ["--attn-type", attn_type]
    params_backend = variant_params.get("params_backend")
    if isinstance(params_backend, str) and params_backend:
        args += ["--params-backend", params_backend]
    if variant_params.get("vae_tiling", True):
        args.append("--vae-tiling")
    if variant_params.get("clip_on_cpu"):
        args += ["--backend", "te=cpu"]

    hashes = {k: file_sha256(p) or "" for k, p in hashed_files.items()}
    sanitized_flags = [
        Path(tok).name if (tok.startswith("/") and "/" in tok) else tok
        for tok in args
        if tok != prompt
    ]
    if effective_out is not None:
        effective_out.update(
            {
                "execution_path": "sd-cli",
                "profile": profile,
                "decoder": resolved_decoder,
                "components": {
                    k: resolved_ids.get(k, p.name) for k, p in hashed_files.items()
                },
                "component_files": {k: p.name for k, p in hashed_files.items()},
                "loras": resolved_loras,
                "width": eff_width,
                "height": eff_height,
                "steps": eff_steps,
                "cfg": req.cfg,
                "sampler": req.sampler or "auto",
                "scheduler": req.scheduler or "auto",
                "attn_type": attn_type or "auto",
                "params_backend": params_backend or "default",
                "flash_attn": bool(
                    variant_params.get("flash_attn")
                    or (isinstance(attn_type, str) and "flash" in attn_type)
                ),
                "vae_tiling": bool(variant_params.get("vae_tiling", True)),
                "clip_on_cpu": bool(variant_params.get("clip_on_cpu")),
                "build": variant_params.get("build", "vanilla"),
                "cli_args": sanitized_flags,
            }
        )
    return args, hashes


def _find_cli_binary(build_name: str) -> Path | None:
    engines_dir = Path(
        os.getenv("DIFFUSIONHUB_ENGINES_DIR", "/opt/diffusionhub/engines")
    )
    candidates = [
        engines_dir / build_name / "bin" / "sd-cli",
        engines_dir / build_name / "sd-cli",
    ]
    if build_name == "vanilla":
        candidates.append(Path("/opt/stable-diffusion/bin/sd-cli"))
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def _offline_family(req):
    if req.profile in SWEEP_OPTIONS:
        return req.profile
    model = req.components.get("model")
    if req.execution_mode != "cli" or not model:
        raise ValueError("unsupportedArchitecture")
    root = Path(
        os.getenv("DIFFUSIONHUB_MODELS_DIR", "/var/lib/stable-diffusion/models")
    )
    infos, paths = _scan_cli_catalog(_all_model_dirs(root))
    target = comp_mod.TargetContext(
        profile_key=req.profile, recipe_id="sdxl-checkpoint", architecture="sdxl"
    )
    _, _, info = _pick_cli_slot(
        target, "model", ("checkpoints",), infos, paths, requested_id=model
    )
    if not info or info.architecture != "sdxl":
        raise ValueError("unsupportedArchitecture")
    return ARCH_SWEEPS[info.architecture]


def _cli_request(req, variant):
    if req.loras:
        raise ValueError("unsupportedCliLoras")
    if (
        variant["params"].get("vae_tiling") is False
        and req.width * req.height >= 1024**2
    ):
        raise ValueError("tilingRequired")
    models_dir = Path(
        os.getenv("DIFFUSIONHUB_MODELS_DIR", "/var/lib/stable-diffusion/models")
    )
    if not models_dir.is_dir():
        raise ValueError("missingModelsDir")
    params = variant.get("params", {})
    build = params.get("build", "vanilla")
    if build == "historical":
        binary = _find_cli_binary("experimental") or _find_cli_binary("historical")
    else:
        binary = _find_cli_binary(build)
    if not binary:
        raise ValueError(f"missingBinary:{build}")
    effective: dict = {}
    argv_args, hashes = _resolve_model_cli_args(
        req.profile, models_dir, req, params, effective_out=effective
    )
    effective.update(
        binary=str(binary),
        build=binary.parent.parent.name
        if binary.parent.name == "bin"
        else binary.parent.name,
    )
    return binary, argv_args, hashes, effective


def _require_idle_cli():
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = path.read_text().strip()
        except (OSError, UnicodeError):
            continue
        if name in ("sd-server", "sd-cli"):
            raise ValueError("engineRunning")


def _exec_cli_variant(store, req, variant, metadata, cancel):
    _require_idle_cli()
    binary, argv_args, hashes, effective = variant["_prepared"]
    build = effective["build"]
    metadata.setdefault("model_hashes", {}).update(hashes)
    metadata.setdefault("effective_variants", {})[variant["id"]] = effective
    metadata.setdefault("revisions", {})[variant["id"]] = {
        "version": binary_version(binary),
        "binary_sha256": file_sha256(binary),
        "build": build,
    }
    tmp_out = store.benchmarks / f"cli-{uuid4().hex}.png"
    try:
        result = run_sd_cli_iteration(
            binary,
            argv_args,
            tmp_out,
            max_temp_c=req.max_temp_c,
            cancel=cancel,
        )
        result.setdefault("raw", {})["effective"] = effective
        return result
    finally:
        tmp_out.unlink(missing_ok=True)


ARCH_SWEEPS = {"sdxl": "wai", "qwen_image": "qwen", "z_image": "zimage"}
PROCESS_KEYS = {"build", "params_backend", "clip_on_cpu", "attn_type", "flash_attn"}


def _counter_delta(start, end, key):
    a, b = start.get(key), end.get(key)
    if isinstance(a, int) and isinstance(b, int) and b >= a:
        return b - a
    return None


def _check_duplicate(seen, key, request):
    fingerprint = json.dumps(request, sort_keys=True)
    if any(other != key and fp == fingerprint for other, fp in seen.items()):
        raise ValueError("identicalVariants")
    seen[key] = fingerprint


def _checkpoint_bound(engine, key, tpl, recipes):
    """Generic SDXL templates can recommend an unrelated first checkpoint."""
    selected = tpl["initial"]["components"].get("model")
    if not selected or tpl.get("architecture") != "sdxl":
        return True
    preset = engine.profiles.get(key)
    if preset:
        return selected == preset.models.get("model")
    default = (recipes.get(tpl["recipe"], {}).get("models") or {}).get("model")
    if default:
        return selected == default
    return tpl["recipe"] != "sdxl-checkpoint" and not key.startswith("recipe_")


def _server_request(engine, req, variant, tpl, recipes):
    if PROCESS_KEYS.intersection(variant.get("params", {})):
        raise ValueError("cliRequired")
    components = {**tpl["initial"]["components"], **req.components}
    if "tae" in req.components and "vae" not in req.components:
        components.pop("vae", None)
    if "vae" in req.components and "tae" not in req.components:
        components.pop("tae", None)
    loras = list(req.loras)
    if not loras and tpl["initial"]["loras"]:
        loras = [Adapter(**x) for x in tpl["initial"]["loras"]]
    params = variant.get("params", {})
    tiling_locked = bool(tpl.get("tilingLocked"))
    if "vae_tiling" in params:
        req_tiling = bool(params["vae_tiling"])
        if tiling_locked and not req_tiling:
            raise ValueError("tilingLocked")
        vae_tiling = req_tiling
    else:
        vae_tiling = (
            True if tiling_locked else bool(tpl["initial"]["settings"]["vae_tiling"])
        )

    vae_type = params.get("vae_type")
    dec_info = tpl.get("decoder") or {}
    if vae_type in ("taesdxl", "taeqi2_1", "taef1", "tae"):
        tae_id = dec_info.get("tae")
        if not tae_id:
            raise ValueError(f"missingTae:{vae_type}")
        components["tae"] = tae_id
        components.pop("vae", None)
    elif vae_type == "vae":
        components.pop("tae", None)
        if dec_info.get("builtinVae"):
            components.pop("vae", None)
        elif dec_info.get("vae") and "vae" not in components:
            components["vae"] = dec_info["vae"]

    lora_mode = params.get("lora_mode")
    if lora_mode == "none":
        loras = []
    elif lora_mode in ("qwen_4step", "qwen_8step", "dmd2", "lightning"):
        match = (tpl.get("accelerators") or {}).get(lora_mode) or match_accelerator(
            tpl["loras"], req.profile, lora_mode
        )
        if not match:
            raise ValueError(f"missingLora:{lora_mode}")
        loras = [Adapter(path=match, multiplier=1.0)]
    elif lora_mode == "configured" and not loras:
        match = next(
            (path for path in tpl.get("accelerators", {}).values() if path), None
        ) or match_accelerator(tpl["loras"], req.profile)
        if not match:
            raise ValueError("missingLora:configured")
        loras = [Adapter(path=match, multiplier=1.0)]

    eff_width = int(params.get("width", req.width))
    eff_height = int(params.get("height", req.height))
    eff_steps = int(params.get("steps", req.steps))
    settings = Settings(
        width=eff_width,
        height=eff_height,
        steps=eff_steps,
        cfg=req.cfg,
        sampler=req.sampler or tpl["initial"]["settings"]["sampler"],
        scheduler=req.scheduler or tpl["initial"]["settings"]["scheduler"],
        negative_prompt=req.negative_prompt,
        vae_tiling=bool(vae_tiling),
    )
    if "tae" not in components and eff_width * eff_height >= 1024**2 and not vae_tiling:
        if "vae_tiling" in params:
            raise ValueError("tilingRequired")
        if tpl.get("tiling"):
            settings = settings.model_copy(update={"vae_tiling": True})
        elif getattr(engine, "mode", None) == "managed":
            raise ValueError("tilingRequired")
    if "requiredAny" in tpl:
        validate(
            {**tpl, "needsLora": False} if lora_mode == "none" else tpl,
            settings,
            components,
            loras,
        )
    recipe_def = recipes.get(tpl["recipe"])
    wire_selection = wire_models(recipe_def, components)
    for key in ("vae", "tae"):
        if (recipe_def or {}).get("models", {}).get(key) and key not in components:
            wire_selection[key] = ""
    body = {
        "model": {"recipe": tpl["recipe"], "models": wire_selection},
        "prompt": req.prompt,
        "seed": req.seed,
        "width": settings.width,
        "height": settings.height,
        "batch_count": 1,
        "output_format": "png",
        "preview": "none",
        "embed_image_metadata": False,
        "lora": [{**a.model_dump(), "is_high_noise": False} for a in loras],
    }
    body.update(
        native_settings(
            settings,
            tiling_supported=bool(tpl.get("tiling")),
            tiling_locked=tiling_locked,
        )
    )

    decoder_kind = (
        "tae"
        if "tae" in components
        else (
            "builtin_vae"
            if dec_info.get("builtinVae") and "vae" not in components
            else "vae"
        )
    )
    effective = {
        "execution_path": "sd-server",
        "engine_mode": getattr(engine, "mode", "external"),
        "binary": str(engine.binary) if getattr(engine, "binary", None) else None,
        "params_backend": getattr(engine, "residency", None),
        "backend": getattr(engine, "backend", None),
        "engine_build": getattr(engine, "build_name", None),
        "recipe": tpl["recipe"],
        "components": components,
        "wire_models": wire_selection,
        "decoder": decoder_kind,
        "loras": [{**a.model_dump(), **classify_lora(a.path)} for a in loras],
        "settings": settings.model_dump(),
    }

    return body, effective


class Runner:
    """Single-benchmark orchestrator attached to FastAPI app state or CLI."""

    def __init__(
        self,
        store,
        collector=None,
        engine_getter=None,
        *,
        timeout_s: float = 3600.0,
        poll_interval_s: float = 0.5,
        cancel_grace_s: float = 30.0,
    ):
        self.store = store
        self.collector = collector
        self.engine_getter = engine_getter
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.cancel_grace_s = float(cancel_grace_s)
        self._lock = Lock()
        self._active_id: str | None = None
        self._cancel = Event()
        self._thread: Thread | None = None
        self._progress: dict = {}

    @property
    def active_id(self) -> str | None:
        with self._lock:
            return self._active_id

    def progress(self) -> dict:
        with self._lock:
            return dict(self._progress)

    def stop_all(self):
        self._cancel.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=15)

    def cancel(self, bench_id: str) -> bool:
        with self._lock:
            if self._active_id != bench_id:
                return False
            self._cancel.set()
            return True

    def _queue_busy(self) -> bool:
        with self.store.connect() as db:
            row = db.execute(
                "SELECT 1 FROM jobs WHERE status IN ('running','cancelling','review') LIMIT 1"
            ).fetchone()
            return row is not None

    def plan(self, req, prepared=None):
        engine = self.engine_getter() if self.engine_getter else None
        tpl = None
        family = req.profile
        if isinstance(engine, External) and (
            not req.fixture or family not in SWEEP_OPTIONS
        ):
            try:
                _, templates, errors, recipes = engine._catalog_with_recipes(
                    engine.profiles
                )
            except EngineError as exc:
                raise ValueError(exc.code) from None
            tpl = templates.get(req.profile)
            if not tpl or req.profile in errors or tpl.get("missingComponents"):
                raise ValueError(errors.get(req.profile, "selection"))
            if not req.components.get("model") and not _checkpoint_bound(
                engine, req.profile, tpl, recipes
            ):
                raise ValueError("missingModel:model")
            family = ARCH_SWEEPS.get(tpl.get("architecture"))
            if not family:
                raise ValueError("unsupportedArchitecture")
        else:
            family = _offline_family(req)
        variants = resolve_variants(req.series, family, req.sweep_param)
        plan = estimate_plan(
            req.series,
            req.profile,
            variants,
            fast=req.fast,
            repeats=req.repeats,
            fixture=req.fixture,
            width=req.width,
            height=req.height,
            steps=req.steps,
        )
        if req.fixture:
            return plan
        process = any(PROCESS_KEYS.intersection(v["params"]) for v in variants)
        if process and req.execution_mode == "server":
            raise ValueError("cliRequired")
        cli = process or req.execution_mode == "cli"
        if cli:
            if isinstance(engine, External):
                raise ValueError("cliRequiresOffline")
            _require_idle_cli()
        elif not tpl:
            raise ValueError("realEngineUnavailable")
        plan["execution_path"] = "sd-cli" if cli else "sd-server"
        effective = plan["effective_variants"] = {}
        seen = {}
        for variant in variants:
            key = variant["id"]
            if cli:
                item = _cli_request(req, variant)
                signature = [str(item[0]), item[1]]
            else:
                try:
                    item = _server_request(engine, req, variant, tpl, recipes)
                except EngineError as exc:
                    raise ValueError(exc.code) from None
                signature = item[0]
            _check_duplicate(seen, key, signature)
            effective[key] = item[-1]
            if prepared is not None:
                prepared[key] = item
        return plan

    def start(self, req: BenchRequest, *, fixture_faults: dict | None = None) -> dict:
        if not req.fixture and not req.confirm:
            raise ValueError("Real benchmark requires explicit confirmation")
        prepared = {}
        plan = self.plan(req, prepared)
        lease_owner = None
        with self._lock:
            if self._active_id is not None:
                raise RuntimeError("benchmarkRunning")
            bench_id = uuid4().hex
            if not req.fixture:
                blocked = self.store.lease.blocked_reason()
                if blocked:
                    raise RuntimeError(blocked)
                if self._queue_busy():
                    raise RuntimeError("queueBusy")
                candidate_owner = f"benchmark:{bench_id}"
                if not self.store.lease.try_acquire(candidate_owner, timeout=0.2):
                    raise RuntimeError("queueBusy")
                if self._queue_busy():
                    self.store.lease.release(candidate_owner)
                    raise RuntimeError("queueBusy")
                lease_owner = candidate_owner
            self._active_id = bench_id
            self._cancel = Event()
            self._progress = {
                "id": bench_id,
                "completed": 0,
                "total": plan["generations"],
                "current_variant": None,
                "current_phase": None,
            }

        try:
            profile_label = (
                PROFILES[req.profile][0] if req.profile in PROFILES else req.profile
            )
            title = f"{req.series.upper()} · {profile_label}"
            if req.series == "sweep" and req.sweep_param:
                title += f" · {req.sweep_param}"
            if req.fixture:
                title += " [FIXTURE]"
            metadata = {
                "seed": req.seed,
                "resolution": [req.width, req.height],
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler": req.sampler or "auto",
                "scheduler": req.scheduler or "auto",
                "execution_mode": req.execution_mode,
                "execution_path": plan.get("execution_path"),
                "effective_variants": plan.get("effective_variants", {}),
                "max_temp_c": req.max_temp_c,
                "fixture": req.fixture,
                "driver": {
                    "pci": "fixture",
                    "vulkan_driver": "FIXTURE (no GPU)",
                    "gpu_name": "FIXTURE",
                }
                if req.fixture
                else detect_driver_info(),
                "model_hashes": {},
                "revisions": {},
            }
            now = datetime.now(UTC).isoformat()
            with self.store.connect(write=True) as db:
                db.execute(
                    """INSERT INTO benchmarks(
                        id,created_at,series,status,fixture,fast,profile,title,config,metadata,summary
                    ) VALUES(?,?,?,'running',?,?,?,?,?,?,?)""",
                    (
                        bench_id,
                        now,
                        req.series,
                        int(req.fixture),
                        int(req.fast),
                        req.profile,
                        title,
                        req.model_dump_json(),
                        json.dumps(metadata),
                        "{}",
                    ),
                )

            thread = Thread(
                target=self._run_worker,
                args=(
                    bench_id,
                    req,
                    {**plan, "prepared": prepared},
                    metadata,
                    fixture_faults or {},
                    lease_owner,
                ),
                name="diffusion-benchmark",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return {"id": bench_id, "plan": plan}
        except Exception:
            if lease_owner is not None:
                self.store.lease.release(lease_owner)
            with self._lock:
                if self._active_id == bench_id:
                    self._active_id = None
            raise

    def run_sync(
        self, req: BenchRequest, *, fixture_faults: dict | None = None
    ) -> dict:
        started = self.start(req, fixture_faults=fixture_faults)
        if self._thread:
            self._thread.join()
        return self.get(started["id"])

    def _run_worker(
        self,
        bench_id: str,
        req: BenchRequest,
        plan: dict,
        metadata: dict,
        faults: dict,
        lease_owner: str | None = None,
    ):
        final_status = "done"
        final_error = None
        baseline_variant = plan["variants"][0]["id"]
        baseline_images: dict[tuple[str, int], Path] = {}
        first_baseline_path: Path | None = None
        variants_by_id = {v["id"]: v for v in plan["variants"]}

        try:
            for idx, step in enumerate(plan["schedule"]):
                if self._cancel.is_set():
                    final_status = "cancelled"
                    break
                if not req.fixture and self._queue_busy():
                    final_status = "aborted"
                    final_error = "queueBusy"
                    break
                variant = dict(variants_by_id[step["variant"]])
                variant["_prepared"] = plan["prepared"].get(variant["id"])
                with self._lock:
                    self._progress.update(
                        completed=idx,
                        current_variant=variant["id"],
                        current_phase=step["phase"],
                    )
                if req.fixture:
                    result = self._exec_fixture(req, variant, step, faults=faults)
                else:
                    result = self._exec_real(req, variant, step, metadata)

                img_id = None
                img_sha = None
                ssim = None
                psnr = None
                if result.get("png"):
                    img_id = uuid4().hex
                    img_path = self.store.benchmarks / f"{img_id}.png"
                    history.atomic(img_path, result["png"])
                    img_sha = hashlib.sha256(result["png"]).hexdigest()
                    key = (step["phase"], step["iteration"])
                    if variant["id"] == baseline_variant:
                        baseline_images[key] = img_path
                        if first_baseline_path is None:
                            first_baseline_path = img_path
                        ssim = 1.0
                        psnr = None
                    else:
                        ref = baseline_images.get(key) or first_baseline_path
                        if ref and ref.is_file():
                            m = compute_image_metrics(ref, img_path)
                            ssim = m["ssim"]
                            psnr = m["psnr"]

                run_id = uuid4().hex
                with self.store.connect(write=True) as db:
                    db.execute(
                        """INSERT INTO benchmark_runs(
                            id,benchmark_id,variant,phase,iteration,order_index,status,
                            total_ms,load_ms,text_ms,sample_ms,vae_ms,save_ms,
                            ram_peak,gtt_peak,swap_peak,temp_peak,
                            image_id,image_sha256,ssim,psnr,error,raw_metrics
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            run_id,
                            bench_id,
                            variant["id"],
                            step["phase"],
                            step["iteration"],
                            step["order_index"],
                            result["status"],
                            result.get("total_ms"),
                            result.get("load_ms"),
                            result.get("text_ms"),
                            result.get("sample_ms"),
                            result.get("vae_ms"),
                            result.get("save_ms"),
                            result.get("ram_peak"),
                            result.get("gtt_peak"),
                            result.get("swap_peak"),
                            result.get("temp_peak"),
                            img_id,
                            img_sha,
                            ssim,
                            psnr,
                            result.get("error"),
                            json.dumps(result.get("raw", {})),
                        ),
                    )
                if result.get("stop_unconfirmed"):
                    # Do not allow subsequent GPU jobs until remote execution is reconciled.
                    raw_info = result.get("raw") or {}
                    block_reason = (
                        result.get("error")
                        if result.get("error") in ("stopUnconfirmed", "uncertainSubmit")
                        else "stopUnconfirmed"
                    )
                    eng = self.engine_getter() if self.engine_getter else None
                    self.store.lease.block(
                        block_reason,
                        job_id=bench_id,
                        engine_id=raw_info.get("remote_job_id"),
                        target=raw_info.get("target") or getattr(eng, "target", None),
                    )
                    with self.store.connect(write=True) as db:
                        db.execute("UPDATE queue SET paused=1")
                    final_status = "aborted"
                    final_error = block_reason
                    break
                if result["status"] == "overheat":
                    final_status = "aborted"
                    final_error = "overheat"
                    break
                if result["status"] == "cancelled" or self._cancel.is_set():
                    final_status = "cancelled"
                    break
                if result["status"] == "failed":
                    final_status = "failed"
                    final_error = result.get("error") or "engine"
                    break
        except Exception as exc:
            log.exception("Benchmark %s failed", bench_id)
            final_status = "failed"
            final_error = str(exc)[:200]
        finally:
            if lease_owner is not None:
                self.store.lease.release(lease_owner)
            metadata.pop("_variant_fingerprints", None)
            runs = self._load_runs(bench_id)
            summary = summarize_runs(runs, baseline_variant)
            with self.store.connect(write=True) as db:
                db.execute(
                    "UPDATE benchmarks SET status=?,metadata=?,summary=?,error=? WHERE id=?",
                    (
                        final_status,
                        json.dumps(metadata),
                        json.dumps(summary),
                        final_error,
                        bench_id,
                    ),
                )
            with self._lock:
                self._progress.update(
                    completed=len(runs),
                    current_variant=None,
                    current_phase=None,
                )
                self._active_id = None

    def _exec_fixture(
        self, req: BenchRequest, variant: dict, step: dict, *, faults: dict
    ) -> dict:
        """Deterministic no-GPU fixture execution with optional fault injection."""
        delay = float(faults.get("delay_s", 0.02))
        if delay > 0 and self._cancel.wait(delay):
            return {"status": "cancelled", "error": "cancelled"}

        temp = float(faults.get("temp_c", 62.0))
        if faults.get("overheat_on_order") == step["order_index"]:
            temp = req.max_temp_c + 3.5
        if temp >= req.max_temp_c:
            return {
                "status": "overheat",
                "temp_peak": temp,
                "error": "overheat",
            }

        missing = set(faults.get("missing_metrics", ()))
        is_second = variant["id"] not in (
            "existing",
            "clean_a",
            "fa_off",
            "vae_std",
            "tiling_off",
            "te_gpu",
            "lora_none",
            "lora_4step",
        )
        cold_extra = 2200.0 if step["phase"] == "cold" else 0.0
        scale = 0.82 if is_second else 1.0
        jitter = (step["iteration"] % 3) * 18.0
        load_ms = (2400.0 + cold_extra) if step["phase"] == "cold" else 140.0
        text_ms = 310.0 + jitter * 0.2
        sample_ms = round((1850.0 * scale) + jitter, 2)
        vae_ms = round((480.0 * (0.65 if variant["id"] == "vae_taesdxl" else 1.0)), 2)
        save_ms = 38.0
        total_ms = round(load_ms + text_ms + sample_ms + vae_ms + save_ms, 2)
        png_bytes = _fixture_png(
            variant["id"],
            req.profile,
            req.seed,
            min(req.width, 512),
            min(req.height, 512),
            delta=4 if is_second else 0,
        )
        res = {
            "status": "done",
            "total_ms": total_ms,
            "load_ms": None if "load_ms" in missing else load_ms,
            "text_ms": None if "text_ms" in missing else text_ms,
            "sample_ms": None if "sample_ms" in missing else sample_ms,
            "vae_ms": None if "vae_ms" in missing else vae_ms,
            "save_ms": None if "save_ms" in missing else save_ms,
            "ram_peak": None if "ram_peak" in missing else 4.2 * 2**30,
            "gtt_peak": None if "gtt_peak" in missing else 2.8 * 2**30,
            "swap_peak": None if "swap_peak" in missing else 0.0,
            "temp_peak": None if "temp_peak" in missing else temp,
            "png": png_bytes,
            "raw": {"fixture": True},
        }
        return res

    def _sample_system(self, sampler: monitor.Sampler) -> tuple[dict, float | None]:
        s = sampler.sample()
        temps = [
            t
            for t in (s.get("gpuTemp"), s.get("cpuTemp"))
            if isinstance(t, (int, float))
        ]
        hot = max(temps) if temps else None
        return s, hot

    def _exec_real(
        self, req: BenchRequest, variant: dict, step: dict, metadata: dict
    ) -> dict:
        if metadata["execution_path"] == "sd-cli":
            return _exec_cli_variant(self.store, req, variant, metadata, self._cancel)
        return self._exec_real_server(req, variant, step, metadata)

    def _exec_real_server(
        self, req: BenchRequest, variant: dict, step: dict, metadata: dict
    ) -> dict:
        """Execute a real iteration via configured sd-server (existing/sweep)."""
        engine = self.engine_getter() if self.engine_getter else None
        if not isinstance(engine, External):
            return {
                "status": "failed",
                "error": "realEngineUnavailable",
            }
        sampler = monitor.Sampler(self.store.path.parent)
        s0, hot0 = self._sample_system(sampler)
        if hot0 is not None and hot0 >= req.max_temp_c:
            return {"status": "overheat", "temp_peak": hot0, "error": "overheat"}

        try:
            prepared = variant.get("_prepared")
            if prepared is None:
                _, templates, _, recipes = engine._catalog_with_recipes(engine.profiles)
                prepared = _server_request(
                    engine, req, variant, templates[req.profile], recipes
                )
            body, effective = prepared
            if req.series == "sweep":
                _check_duplicate(
                    metadata.setdefault("_variant_fingerprints", {}),
                    variant["id"],
                    body,
                )
            metadata.setdefault("effective_variants", {})[variant["id"]] = effective

            t_start = time.monotonic()
            deadline = t_start + self.timeout_s
            srv_pid = getattr(engine, "pid", None)
            initial_pid = srv_pid
            vm0 = sampler.vmstat_counters()
            psi0 = monitor.memory_psi(sampler.proc)
            s_pid0 = sampler.sample(pid=srv_pid) if srv_pid else s0
            phase_io = {}
            previous = s_pid0
            phase = "unclassified"
            mem_diag: dict[str, float | int | None] = {
                "available_min": s_pid0.get("available"),
                "rss_peak": s_pid0.get("procRss"),
                "pss_peak": s_pid0.get("procPss"),
                "proc_swap_peak": s_pid0.get("procSwap"),
                "psi_some_avg10_peak": psi0.get("psiSomeAvg10"),
                "psi_full_avg10_peak": psi0.get("psiFullAvg10"),
                "cpu_temp_peak": s_pid0.get("cpuTemp"),
                "gpu_temp_peak": s_pid0.get("gpuTemp"),
            }
            last_pid_sample = s_pid0
            job_id, _created = engine.client.submit(body)
            tracker = ProgressTracker()
            stage_times: dict[str, float] = {}
            cur_stage: str | None = None
            cur_since = t_start
            peaks: dict[str, float | None] = {
                "ram_peak": s0.get("ramUsed"),
                "gtt_peak": s0.get("gtt"),
                "swap_peak": s0.get("swap"),
                "temp_peak": hot0,
            }
            stopping_reason: str | None = None
            stop_deadline: float | None = None
            cancel_confirmed = False
            cancel_attempts = 0
            max_cancel_attempts = 5
            poll_failures = 0

            def _terminal_for_stop(remote_status: str) -> dict:
                run_status = (
                    "overheat"
                    if stopping_reason == "overheat"
                    else "cancelled"
                    if stopping_reason == "cancelled"
                    else "failed"
                )
                return {
                    "status": run_status,
                    **peaks,
                    "error": stopping_reason,
                    "raw": {
                        "stage_times": stage_times,
                        "effective": effective,
                        "remote_terminal": remote_status,
                    },
                }

            def _unconfirmed(trigger: str) -> dict:
                run_status = (
                    "overheat"
                    if trigger == "overheat"
                    else "cancelled"
                    if trigger == "cancelled"
                    else "failed"
                )
                return {
                    "status": run_status,
                    **peaks,
                    "error": "stopUnconfirmed",
                    "stop_unconfirmed": True,
                    "raw": {
                        "stage_times": stage_times,
                        "effective": effective,
                        "trigger": trigger,
                        "remote_job_id": job_id,
                        "target": getattr(engine, "target", None),
                    },
                }

            while True:
                sample, hot = self._sample_system(sampler)
                srv_pid = getattr(engine, "pid", None)
                if srv_pid != initial_pid:
                    initial_pid = None
                    srv_pid = None
                    phase_io.clear()
                if srv_pid:
                    pid_sample = sampler.sample(pid=srv_pid)
                    sample = {**sample, **pid_sample}
                    bucket = phase_io.setdefault(
                        phase, {"intervals": 0, "read_bytes": 0, "write_bytes": 0}
                    )
                    bucket["intervals"] += 1
                    for src, dst in (
                        ("procReadBytes", "read_bytes"),
                        ("procWriteBytes", "write_bytes"),
                    ):
                        delta = _counter_delta(previous, sample, src)
                        if delta is None:
                            bucket[dst] = None
                        elif bucket[dst] is not None:
                            bucket[dst] += delta
                    previous = sample
                last_pid_sample = sample
                for dst, src in (
                    ("ram_peak", sample.get("ramUsed")),
                    ("gtt_peak", sample.get("gtt")),
                    ("swap_peak", sample.get("swap")),
                    ("temp_peak", hot),
                ):
                    if isinstance(src, (int, float)):
                        prev = peaks[dst]
                        peaks[dst] = src if prev is None else max(prev, src)
                if isinstance(sample.get("available"), (int, float)):
                    prev = mem_diag.get("available_min")
                    mem_diag["available_min"] = (
                        sample["available"]
                        if prev is None
                        else min(prev, sample["available"])
                    )
                for dst, src in (
                    ("rss_peak", sample.get("procRss")),
                    ("pss_peak", sample.get("procPss")),
                    ("proc_swap_peak", sample.get("procSwap")),
                    ("psi_some_avg10_peak", sample.get("psiSomeAvg10")),
                    ("psi_full_avg10_peak", sample.get("psiFullAvg10")),
                    ("cpu_temp_peak", sample.get("cpuTemp")),
                    ("gpu_temp_peak", sample.get("gpuTemp")),
                ):
                    if isinstance(src, (int, float)):
                        prev = mem_diag.get(dst)
                        mem_diag[dst] = src if prev is None else max(prev, src)

                now_m = time.monotonic()
                if stopping_reason is None:
                    if hot is not None and hot >= req.max_temp_c:
                        stopping_reason = "overheat"
                        stop_deadline = now_m + self.cancel_grace_s
                    elif self._cancel.is_set():
                        stopping_reason = "cancelled"
                        stop_deadline = now_m + self.cancel_grace_s
                    elif now_m >= deadline:
                        stopping_reason = "timeout"
                        stop_deadline = now_m + self.cancel_grace_s

                if (
                    stopping_reason is not None
                    and not cancel_confirmed
                    and cancel_attempts < max_cancel_attempts
                ):
                    cancel_attempts += 1
                    try:
                        cresp = engine.client.cancel(job_id)
                        cstatus = (
                            cresp.get("status") if isinstance(cresp, dict) else None
                        )
                        if cstatus in ("cancelled", "failed", "completed"):
                            return _terminal_for_stop(cstatus)
                        if cstatus in ("queued", "generating") or (
                            isinstance(cresp, dict)
                            and cresp.get("cancel_requested") is True
                        ):
                            cancel_confirmed = True
                    except EngineError:
                        pass

                try:
                    reply = engine.client.job(job_id)
                    poll_failures = 0
                except EngineError as exc:
                    poll_failures += 1
                    now_err = time.monotonic()
                    if stopping_reason is not None:
                        if (
                            stop_deadline is not None and now_err >= stop_deadline
                        ) or poll_failures >= 5:
                            return _unconfirmed(stopping_reason)
                        time.sleep(self.poll_interval_s)
                        continue
                    if (
                        exc.code in ("network", "unavailableEngine")
                        and poll_failures < 3
                        and now_err < deadline
                    ):
                        self._cancel.wait(self.poll_interval_s)
                        continue
                    return _unconfirmed(exc.code)

                now_m = time.monotonic()
                status = reply.get("status")
                if reply.get("cancel_requested") is True:
                    cancel_confirmed = True
                prog = reply.get("progress") or {}
                if status in ("queued", "generating"):
                    update = tracker.observe(status, prog)
                    phase = update["phase"]
                    if update.get("substage"):
                        phase += "." + update["substage"]
                stage = prog.get("stage") if isinstance(prog, dict) else None
                if stage != cur_stage:
                    if cur_stage is not None:
                        stage_times[cur_stage] = stage_times.get(cur_stage, 0.0) + (
                            (now_m - cur_since) * 1000.0
                        )
                    cur_stage = stage
                    cur_since = now_m

                if stopping_reason is not None:
                    if status in ("cancelled", "failed", "completed"):
                        return _terminal_for_stop(status)
                    if stop_deadline is not None and now_m >= stop_deadline:
                        return _unconfirmed(stopping_reason)
                    # Real sleep interval even when self._cancel is already set (no busy-spin).
                    time.sleep(self.poll_interval_s)
                    continue

                if status == "completed":
                    if cur_stage is not None:
                        stage_times[cur_stage] = stage_times.get(cur_stage, 0.0) + (
                            (now_m - cur_since) * 1000.0
                        )
                    t_save0 = time.monotonic()
                    raw_png = history.clean_png(
                        decode_sdcpp_png(reply.get("result")), keep_color=True
                    )
                    save_ms = round((time.monotonic() - t_save0) * 1000.0, 2)
                    total_ms = round((time.monotonic() - t_start) * 1000.0, 2)
                    tracked = tracker.finalize(prog)
                    vm1 = sampler.vmstat_counters()
                    psi1 = monitor.memory_psi(sampler.proc)
                    if "pswpin" in vm0 and "pswpin" in vm1:
                        mem_diag["swap_in_pages"] = max(
                            0, vm1["pswpin"] - vm0["pswpin"]
                        )
                    if "pswpout" in vm0 and "pswpout" in vm1:
                        mem_diag["swap_out_pages"] = max(
                            0, vm1["pswpout"] - vm0["pswpout"]
                        )
                    if "pgmajfault" in vm0 and "pgmajfault" in vm1:
                        mem_diag["sys_pgmajfault_delta"] = max(
                            0, vm1["pgmajfault"] - vm0["pgmajfault"]
                        )
                    if isinstance(psi0.get("psiSomeTotalUs"), int) and isinstance(
                        psi1.get("psiSomeTotalUs"), int
                    ):
                        mem_diag["psi_some_ms"] = round(
                            max(0, psi1["psiSomeTotalUs"] - psi0["psiSomeTotalUs"])
                            / 1000.0,
                            2,
                        )
                    if isinstance(psi0.get("psiFullTotalUs"), int) and isinstance(
                        psi1.get("psiFullTotalUs"), int
                    ):
                        mem_diag["psi_full_ms"] = round(
                            max(0, psi1["psiFullTotalUs"] - psi0["psiFullTotalUs"])
                            / 1000.0,
                            2,
                        )
                    if srv_pid:
                        for src, dst in (
                            ("procMajFlt", "proc_majflt_delta"),
                            ("procMinFlt", "proc_minflt_delta"),
                            ("procReadBytes", "io_read_bytes"),
                            ("procWriteBytes", "io_write_bytes"),
                        ):
                            mem_diag[dst] = _counter_delta(s_pid0, last_pid_sample, src)
                    load_ms = tracked.get("loading_ms")
                    text_ms = tracked.get("prompt_ms")
                    sample_ms = tracked.get("sampling_ms")
                    vae_ms = tracked.get("decoding_ms")
                    eng_save = tracked.get("saving_ms")
                    total_save = (
                        round(float(eng_save) + save_ms, 2)
                        if isinstance(eng_save, (int, float))
                        else save_ms
                    )
                    return {
                        "status": "done",
                        "total_ms": total_ms,
                        "load_ms": float(load_ms) if load_ms is not None else None,
                        "text_ms": float(text_ms) if text_ms is not None else None,
                        "sample_ms": float(sample_ms)
                        if sample_ms is not None
                        else None,
                        "vae_ms": float(vae_ms) if vae_ms is not None else None,
                        "save_ms": total_save,
                        **peaks,
                        "png": raw_png,
                        "raw": {
                            "stage_times": stage_times,
                            "timings": tracked,
                            "phase_io": phase_io,
                            "effective": effective,
                            "memory": mem_diag,
                        },
                    }
                if status == "cancelled":
                    return {
                        "status": "cancelled",
                        **peaks,
                        "error": "cancelled",
                        "raw": {"stage_times": stage_times, "effective": effective},
                    }
                if status == "failed":
                    return {
                        "status": "failed",
                        **peaks,
                        "error": "engine",
                        "raw": {"stage_times": stage_times, "effective": effective},
                    }
                self._cancel.wait(self.poll_interval_s)
        except ValueError as exc:
            return {"status": "failed", "error": str(exc)}
        except EngineError as exc:
            if exc.uncertain:
                return {
                    "status": "failed",
                    "error": "uncertainSubmit",
                    "stop_unconfirmed": True,
                    "uncertain": True,
                    "raw": {
                        "trigger": exc.code,
                        "remote_job_id": None,
                        "target": getattr(engine, "target", None),
                    },
                }
            return {"status": "failed", "error": exc.code}

    def _load_runs(self, bench_id: str) -> list[dict]:
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT * FROM benchmark_runs WHERE benchmark_id=? ORDER BY order_index ASC",
                (bench_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["raw_metrics"] = json.loads(d["raw_metrics"] or "{}")
            out.append(d)
        return out

    def list(self, limit: int = 30) -> list[dict]:
        with self.store.connect() as db:
            rows = db.execute(
                """SELECT id,created_at,series,status,fixture,fast,profile,title,summary,error
                FROM benchmarks ORDER BY created_at DESC, id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {
                **dict(r),
                "fixture": bool(r["fixture"]),
                "fast": bool(r["fast"]),
                "summary": json.loads(r["summary"] or "{}"),
            }
            for r in rows
        ]

    def get(self, bench_id: str) -> dict | None:
        if not history.ID.fullmatch(bench_id):
            return None
        with self.store.connect() as db:
            row = db.execute(
                "SELECT * FROM benchmarks WHERE id=?", (bench_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["fixture"] = bool(d["fixture"])
        d["fast"] = bool(d["fast"])
        d["config"] = json.loads(d["config"] or "{}")
        d["metadata"] = json.loads(d["metadata"] or "{}")
        d["summary"] = json.loads(d["summary"] or "{}")
        d["runs"] = self._load_runs(bench_id)
        return d


def run_sd_cli_iteration(
    binary: Path,
    argv_args: list[str],
    output_png: Path,
    *,
    env_extra: dict[str, str] | None = None,
    max_temp_c: float = 90.0,
    cancel: Event | None = None,
    sampler: monitor.Sampler | None = None,
    timeout_s: float = 3600.0,
) -> dict:
    """Execute one sd-cli generation via argv without shell, measuring timings and peaks."""
    if sampler is None:
        sampler = monitor.Sampler(output_png.parent)
    s0 = sampler.sample()
    temps0 = [
        t for t in (s0.get("gpuTemp"), s0.get("cpuTemp")) if isinstance(t, (int, float))
    ]
    hot0 = max(temps0) if temps0 else None
    if hot0 is not None and hot0 >= max_temp_c:
        return {"status": "overheat", "temp_peak": hot0, "error": "overheat"}

    env = dict(os.environ)
    env.pop("SD_VK_TILE", None)
    env.pop("SD_VK_F16_ACT", None)
    env.pop("GGML_VK_DISABLE_F16", None)
    env.setdefault("GGML_VK_DISABLE_COOPMAT2", "1")
    radeon = Path("/usr/share/vulkan/icd.d/radeon_icd.json")
    if radeon.is_file() and "VK_DRIVER_FILES" not in env:
        env["VK_DRIVER_FILES"] = str(radeon)
    bin_dir = str(binary.resolve().parent)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev_ld}" if prev_ld else bin_dir
    if env_extra:
        for k, v in env_extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v

    cmd = [str(binary), *argv_args, "-o", str(output_png)]
    peaks: dict[str, float | None] = {
        "ram_peak": s0.get("ramUsed"),
        "gtt_peak": s0.get("gtt"),
        "swap_peak": s0.get("swap"),
        "temp_peak": hot0,
    }
    vm0 = sampler.vmstat_counters()
    psi0 = monitor.memory_psi(sampler.proc)
    mem_diag: dict[str, float | int | None] = {
        "available_min": s0.get("available"),
        "rss_peak": None,
        "pss_peak": None,
        "proc_swap_peak": None,
        "proc_minflt_delta": None,
        "proc_majflt_delta": None,
        "sys_pgmajfault_delta": None,
        "swap_in_pages": None,
        "swap_out_pages": None,
        "swap_in_peak_bps": s0.get("swapIn"),
        "swap_out_peak_bps": s0.get("swapOut"),
        "psi_some_ms": None,
        "psi_full_ms": None,
        "psi_some_avg10_peak": psi0.get("psiSomeAvg10"),
        "psi_full_avg10_peak": psi0.get("psiFullAvg10"),
        "io_read_bytes": None,
        "io_write_bytes": None,
        "cpu_temp_peak": s0.get("cpuTemp"),
        "gpu_temp_peak": s0.get("gpuTemp"),
    }
    proc_last: dict = {}
    output_png.unlink(missing_ok=True)
    t0 = time.monotonic()
    log_path = output_png.with_suffix(".log")
    with log_path.open("w+", encoding="utf-8", errors="replace") as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
        )
        aborted_reason = None
        while proc.poll() is None:
            if cancel and cancel.is_set():
                aborted_reason = "cancelled"
                proc.terminate()
                break
            if time.monotonic() - t0 > timeout_s:
                aborted_reason = "timeout"
                proc.terminate()
                break
            sample = sampler.sample(pid=proc.pid)
            temps = [
                t
                for t in (sample.get("gpuTemp"), sample.get("cpuTemp"))
                if isinstance(t, (int, float))
            ]
            hot = max(temps) if temps else None
            for dst, src in (
                ("ram_peak", sample.get("ramUsed")),
                ("gtt_peak", sample.get("gtt")),
                ("swap_peak", sample.get("swap")),
                ("temp_peak", hot),
            ):
                if isinstance(src, (int, float)):
                    prev = peaks[dst]
                    peaks[dst] = src if prev is None else max(prev, src)
            if isinstance(sample.get("available"), (int, float)):
                prev = mem_diag["available_min"]
                mem_diag["available_min"] = (
                    sample["available"]
                    if prev is None
                    else min(prev, sample["available"])
                )
            for dst, src in (
                ("rss_peak", sample.get("procRss")),
                ("pss_peak", sample.get("procPss")),
                ("proc_swap_peak", sample.get("procSwap")),
                ("swap_in_peak_bps", sample.get("swapIn")),
                ("swap_out_peak_bps", sample.get("swapOut")),
                ("psi_some_avg10_peak", sample.get("psiSomeAvg10")),
                ("psi_full_avg10_peak", sample.get("psiFullAvg10")),
                ("cpu_temp_peak", sample.get("cpuTemp")),
                ("gpu_temp_peak", sample.get("gpuTemp")),
            ):
                if isinstance(src, (int, float)):
                    prev = mem_diag[dst]
                    mem_diag[dst] = src if prev is None else max(prev, src)
            for k in ("procMinFlt", "procMajFlt", "procReadBytes", "procWriteBytes"):
                if isinstance(sample.get(k), int):
                    proc_last[k] = sample[k]
            if hot is not None and hot >= max_temp_c:
                aborted_reason = "overheat"
                proc.terminate()
                break
            time.sleep(0.5)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        logf.seek(0)
        log_text = logf.read()
    log_path.unlink(missing_ok=True)
    vm1 = sampler.vmstat_counters()
    psi1 = monitor.memory_psi(sampler.proc)
    if "pswpin" in vm0 and "pswpin" in vm1:
        mem_diag["swap_in_pages"] = max(0, vm1["pswpin"] - vm0["pswpin"])
    if "pswpout" in vm0 and "pswpout" in vm1:
        mem_diag["swap_out_pages"] = max(0, vm1["pswpout"] - vm0["pswpout"])
    if "pgmajfault" in vm0 and "pgmajfault" in vm1:
        mem_diag["sys_pgmajfault_delta"] = max(0, vm1["pgmajfault"] - vm0["pgmajfault"])
    if isinstance(psi0.get("psiSomeTotalUs"), int) and isinstance(
        psi1.get("psiSomeTotalUs"), int
    ):
        mem_diag["psi_some_ms"] = round(
            max(0, psi1["psiSomeTotalUs"] - psi0["psiSomeTotalUs"]) / 1000.0, 2
        )
    if isinstance(psi0.get("psiFullTotalUs"), int) and isinstance(
        psi1.get("psiFullTotalUs"), int
    ):
        mem_diag["psi_full_ms"] = round(
            max(0, psi1["psiFullTotalUs"] - psi0["psiFullTotalUs"]) / 1000.0, 2
        )
    mem_diag["proc_minflt_delta"] = proc_last.get("procMinFlt")
    mem_diag["proc_majflt_delta"] = proc_last.get("procMajFlt")
    mem_diag["io_read_bytes"] = proc_last.get("procReadBytes")
    mem_diag["io_write_bytes"] = proc_last.get("procWriteBytes")
    total_ms = round((time.monotonic() - t0) * 1000.0, 2)

    if aborted_reason == "overheat":
        output_png.unlink(missing_ok=True)
        return {
            "status": "overheat",
            "total_ms": total_ms,
            **peaks,
            "error": "overheat",
            "raw": {"memory": mem_diag},
        }
    if aborted_reason == "cancelled":
        output_png.unlink(missing_ok=True)
        return {
            "status": "cancelled",
            "total_ms": total_ms,
            **peaks,
            "error": "cancelled",
            "raw": {"memory": mem_diag},
        }
    if aborted_reason == "timeout":
        output_png.unlink(missing_ok=True)
        return {
            "status": "failed",
            "total_ms": total_ms,
            **peaks,
            "error": "timeout",
            "raw": {"memory": mem_diag},
        }
    if proc.returncode != 0 or not output_png.is_file():
        tail = "\n".join(log_text.splitlines()[-8:])
        return {
            "status": "failed",
            "total_ms": total_ms,
            **peaks,
            "error": f"exit_{proc.returncode}",
            "raw": {"log_tail": history.safe(tail), "memory": mem_diag},
        }

    timings = parse_sd_timings(log_text)
    t_read = time.monotonic()
    raw_bytes = output_png.read_bytes()
    history.inspect_png(raw_bytes)
    clean_bytes = history.clean_png(raw_bytes, keep_color=True)
    save_ms = timings["save_ms"] or round((time.monotonic() - t_read) * 1000.0, 2)
    return {
        "status": "done",
        "total_ms": total_ms,
        "load_ms": timings["load_ms"],
        "text_ms": timings["text_ms"],
        "sample_ms": timings["sample_ms"],
        "vae_ms": timings["vae_ms"],
        "save_ms": save_ms,
        **peaks,
        "png": clean_bytes,
        "raw": {
            "vulkan_device": timings["vulkan_device"],
            "tae_used": detect_tae_final_decode(log_text),
            "memory": mem_diag,
        },
    }


def compare_benchmarks(
    runner: Runner,
    bench_a_id: str,
    bench_b_id: str,
    variant_a: str | None = None,
    variant_b: str | None = None,
) -> dict:
    """Compare two saved benchmark runs (and optional variants) including stage deltas and image SSIM/PSNR."""
    rec_a = runner.get(bench_a_id)
    rec_b = runner.get(bench_b_id)
    if not rec_a or not rec_b:
        raise KeyError("benchmarkNotFound")
    vars_a = rec_a.get("summary", {}).get("variants") or {}
    vars_b = rec_b.get("summary", {}).get("variants") or {}
    if not vars_a or not vars_b:
        raise ValueError("noVariants")
    va_key = variant_a if variant_a in vars_a else next(iter(vars_a))
    vb_key = variant_b if variant_b in vars_b else next(iter(vars_b))
    va = vars_a[va_key]
    vb = vars_b[vb_key]

    stage_deltas = {}
    for k in ("total_ms", "load_ms", "text_ms", "sample_ms", "vae_ms", "save_ms"):
        ma = (va.get("measured", {}).get(k) or {}).get("median")
        mb = (vb.get("measured", {}).get(k) or {}).get("median")
        delta = round(mb - ma, 2) if (ma is not None and mb is not None) else None
        pct = round(((mb - ma) / ma) * 100.0, 2) if (ma and mb is not None) else None
        speedup = round(ma / mb, 4) if (ma and mb and mb > 0) else None
        stage_deltas[k] = {
            "a": ma,
            "b": mb,
            "delta_ms": delta,
            "delta_pct": pct,
            "speedup": speedup,
        }

    img_a = va.get("sample_image_id")
    img_b = vb.get("sample_image_id")
    image_metrics = None
    if img_a and img_b:
        pa = runner.store.benchmarks / f"{img_a}.png"
        pb = runner.store.benchmarks / f"{img_b}.png"
        if pa.is_file() and pb.is_file():
            image_metrics = compute_image_metrics(pa, pb)

    same_model = rec_a["profile"] == rec_b["profile"]
    exec_a = (rec_a.get("metadata") or {}).get("execution_path")
    exec_b = (rec_b.get("metadata") or {}).get("execution_path")
    mixed_execution_paths = bool(exec_a and exec_b and exec_a != exec_b)
    if mixed_execution_paths or rec_a["fixture"] != rec_b["fixture"]:
        for stage in stage_deltas.values():
            stage.update(speedup=None, delta_pct=None, delta_ms=None)
    image_warning = None
    if not same_model:
        image_warning = "different_models"
    elif (
        image_metrics
        and image_metrics.get("ssim") is not None
        and image_metrics["ssim"] < 0.5
    ):
        image_warning = "different_images"

    return {
        "a": {
            "id": rec_a["id"],
            "title": rec_a["title"],
            "profile": rec_a["profile"],
            "fixture": rec_a["fixture"],
            "execution_path": exec_a,
            "variant": va_key,
            "summary": va,
            "image_url": f"/api/benchmarks/{rec_a['id']}/image/{img_a}"
            if img_a
            else None,
        },
        "b": {
            "id": rec_b["id"],
            "title": rec_b["title"],
            "profile": rec_b["profile"],
            "fixture": rec_b["fixture"],
            "execution_path": exec_b,
            "variant": vb_key,
            "summary": vb,
            "image_url": f"/api/benchmarks/{rec_b['id']}/image/{img_b}"
            if img_b
            else None,
        },
        "same_model": same_model,
        "mixed_execution_paths": mixed_execution_paths,
        "image_warning": image_warning,
        "stages": stage_deltas,
        "image": image_metrics,
    }


@router.get("")
def list_benchmarks(request: Request):
    runner: Runner = request.app.state.bench
    engine = request.app.state.engine
    profiles = {key: PROFILES[key][0] for key in BENCH_PROFILES}
    sweeps = SWEEP_OPTIONS
    if isinstance(engine, External):
        profiles = {}
        sweeps = {}
        try:
            _, templates, errors, recipes = engine._catalog_with_recipes(
                engine.profiles
            )
            for key, tpl in templates.items():
                family = ARCH_SWEEPS.get(tpl.get("architecture"))
                if (
                    family
                    and key not in errors
                    and _checkpoint_bound(engine, key, tpl, recipes)
                    and not tpl.get("missingComponents")
                    and (not tpl.get("needsLora") or tpl["initial"]["loras"])
                ):
                    profiles[key] = tpl["name"]
                    sweeps[key] = SWEEP_OPTIONS[family]
        except EngineError:
            pass
    return {
        "profiles": profiles,
        "runs": runner.list(),
        "active": runner.progress() if runner.active_id else None,
        "sweeps": sweeps,
        "engine_mode": getattr(engine, "mode", None),
        "real_available": isinstance(engine, External),
    }


@router.post("/plan")
def plan_benchmark(request: Request, req: BenchRequest):
    try:
        return request.app.state.bench.plan(req)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/run", status_code=202)
def start_benchmark(request: Request, req: BenchRequest):
    runner: Runner = request.app.state.bench
    try:
        return runner.start(req)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/compare")
def compare_saved_benchmarks(
    request: Request,
    a: str = Query(...),
    b: str = Query(...),
    va: str | None = Query(None),
    vb: str | None = Query(None),
):
    runner: Runner = request.app.state.bench
    try:
        return compare_benchmarks(runner, a, b, va, vb)
    except KeyError:
        raise HTTPException(404) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{bench_id}")
def get_benchmark(request: Request, bench_id: str):
    runner: Runner = request.app.state.bench
    rec = runner.get(bench_id)
    if not rec:
        raise HTTPException(404)
    if runner.active_id == bench_id:
        rec["progress"] = runner.progress()
    return rec


@router.post("/{bench_id}/cancel")
def cancel_benchmark(request: Request, bench_id: str):
    runner: Runner = request.app.state.bench
    if not runner.cancel(bench_id):
        raise HTTPException(409, "notRunning")
    return {"cancelled": True}


@router.get("/{bench_id}/export")
def export_benchmark(
    request: Request,
    bench_id: str,
    format: Literal["json", "csv"] = Query("json"),
):
    runner: Runner = request.app.state.bench
    rec = runner.get(bench_id)
    if not rec:
        raise HTTPException(404)
    if format == "csv":
        return Response(
            format_csv(rec),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="benchmark-{bench_id[:8]}.csv"'
            },
        )
    return Response(
        format_json(rec),
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="benchmark-{bench_id[:8]}.json"'
        },
    )


@router.get("/{bench_id}/image/{image_id}")
def benchmark_image(request: Request, bench_id: str, image_id: str):
    if not history.ID.fullmatch(bench_id) or not history.ID.fullmatch(image_id):
        raise HTTPException(404)
    store = request.app.state.store
    with store.connect() as db:
        row = db.execute(
            "SELECT image_sha256 FROM benchmark_runs WHERE benchmark_id=? AND image_id=?",
            (bench_id, image_id),
        ).fetchone()
    if not row:
        raise HTTPException(404)
    try:
        data = history.read(store.benchmarks / f"{image_id}.png", history.PNG_LIMIT)
        if (
            row["image_sha256"]
            and hashlib.sha256(data).hexdigest() != row["image_sha256"]
        ):
            raise ValueError("Digest mismatch")
        return Response(data, media_type="image/png")
    except (ValueError, OSError):
        raise HTTPException(404) from None


def _cli_main(argv: list[str] | None = None) -> int:
    from .main import DATABASE
    from .store import Store

    parser = argparse.ArgumentParser(
        prog="python -m backend.benchmark",
        description="Reproducible DiffusionHub benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--series", choices=SERIES_VALUES, default="existing")
        p.add_argument("--profile", default="wai")
        p.add_argument("--sweep-param", default=None)
        p.add_argument(
            "--execution-mode", choices=("auto", "server", "cli"), default="auto"
        )
        p.add_argument("--fast", action="store_true")
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--width", type=int, default=1024)
        p.add_argument("--height", type=int, default=1024)
        p.add_argument("--steps", type=int, default=4)
        p.add_argument("--cfg", type=float, default=1.0)
        p.add_argument("--seed", type=int, default=424242)
        p.add_argument("--sampler", default="")
        p.add_argument("--scheduler", default="")
        p.add_argument("--components", default="{}")
        p.add_argument(
            "--prompt",
            default="mountain lake at sunrise, crisp detail, natural light",
        )
        p.add_argument("--max-temp", type=float, default=90.0)
        p.add_argument("--fixture", action="store_true")

    p_plan = sub.add_parser("plan", help="Show generation count and duration estimate.")
    add_common(p_plan)

    p_run = sub.add_parser("run", help="Run a benchmark suite.")
    add_common(p_run)
    p_run.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly authorize real GPU benchmark execution.",
    )
    p_run.add_argument("--export-json", type=Path, default=None)
    p_run.add_argument("--export-csv", type=Path, default=None)

    p_list = sub.add_parser("list", help="List saved benchmarks.")
    p_list.add_argument("--limit", type=int, default=20)

    p_export = sub.add_parser("export", help="Export a saved benchmark.")
    p_export.add_argument("id")
    p_export.add_argument("--format", choices=("json", "csv"), default="json")
    p_export.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    engine = None
    if os.getenv("DIFFUSIONHUB_MODE") == "external" or os.getenv("DIFFUSIONHUB_URL"):
        try:
            engine = External.from_env()
        except (KeyError, ValueError):
            engine = None
    if args.cmd in ("plan", "run"):
        req = BenchRequest(
            series=args.series,
            profile=args.profile,
            sweep_param=args.sweep_param,
            execution_mode=args.execution_mode,
            fast=args.fast,
            repeats=args.repeats,
            width=args.width,
            height=args.height,
            steps=args.steps,
            cfg=args.cfg,
            seed=args.seed,
            sampler=args.sampler,
            scheduler=args.scheduler,
            components=json.loads(args.components or "{}"),
            prompt=args.prompt,
            max_temp_c=args.max_temp,
            fixture=args.fixture,
            confirm=getattr(args, "execute", False) or args.fixture,
        )

    if args.cmd == "plan":
        try:
            plan = Runner(None, engine_getter=lambda: engine).plan(req)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    store = Store(DATABASE)
    store.migrate()
    runner = Runner(store, engine_getter=lambda: engine)

    if args.cmd == "list":
        print(json.dumps(runner.list(args.limit), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "export":
        rec = runner.get(args.id)
        if not rec:
            print(f"Benchmark not found: {args.id}", file=sys.stderr)
            return 1
        text = format_csv(rec) if args.format == "csv" else format_json(rec)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if args.cmd == "run":
        if not args.fixture and not args.execute:
            print(
                "Refusing real benchmark without --execute (or pass --fixture for no-GPU test).",
                file=sys.stderr,
            )
            return 2
        try:
            rec = runner.run_sync(req)
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.export_json:
            args.export_json.write_text(format_json(rec), encoding="utf-8")
        if args.export_csv:
            args.export_csv.write_text(format_csv(rec), encoding="utf-8")
        print(format_json(rec))
        return 0 if rec["status"] == "done" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
