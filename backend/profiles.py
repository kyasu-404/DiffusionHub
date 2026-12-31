"""Public form schema and validation shared by submission and execution."""

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .sdcpp import EngineError

RECIPES = {
    "qwen": "qwen-image-21",
    "wai": "sdxl-checkpoint",
    "wai_dmd2": "sdxl-checkpoint",
    "janku": "sdxl-checkpoint",
    "janku_dmd2": "sdxl-checkpoint",
    "zimage": "z-image-turbo-v2-q8",
    "dmd2": "sdxl-checkpoint",
}
RECIPE_CANDIDATES = {
    "qwen": ("qwen-image-21",),
    "wai": ("wai-sdxl-flex", "wai-sdxl", "sdxl-checkpoint"),
    "wai_dmd2": ("wai-sdxl-flex", "wai-sdxl", "sdxl-checkpoint"),
    "janku": ("janku-sdxl-flex", "janku-sdxl", "sdxl-checkpoint"),
    "janku_dmd2": ("janku-sdxl-flex", "janku-sdxl", "sdxl-checkpoint"),
    "zimage": ("z-image-turbo-v2-q8", "z-image-turbo", "z-image"),
    "dmd2": (
        "sdxl-checkpoint",
        "wai-sdxl-flex",
        "wai-sdxl",
        "janku-sdxl-flex",
        "janku-sdxl",
    ),
}
DMD2_PROFILES = {"dmd2", "wai_dmd2", "janku_dmd2"}
ACCELERATED = {"qwen", *DMD2_PROFILES}
DEMO_LORA = "DEMO · 4-step"


def allowed_recipe(key, recipe_id):
    return recipe_id in RECIPE_CANDIDATES.get(key, ())


def choose_recipe(key, recipes, files, preset=None):
    """Select an appropriate non-video recipe, supporting both monolithic and split SDXL."""
    if preset and preset.recipe:
        if key == "qwen" and "turbo" in preset.recipe.lower():
            return None
        candidate = recipes.get(preset.recipe)
        if candidate and "video_frames" not in candidate.get("defaults", {}):
            return candidate
        return None
    fallback = None
    for recipe_id in RECIPE_CANDIDATES.get(key, ()):
        recipe = recipes.get(recipe_id)
        if not recipe or "video_frames" in recipe.get("defaults", {}):
            continue
        if fallback is None:
            fallback = recipe
        slots = recipe.get("slots", [])
        primary = [s for s in slots if s.get("id") in ("model", "diffusion_model")]
        if any(
            category in (s.get("categories") or [s.get("category")])
            for s in primary
            for category in files.values()
        ):
            return recipe
    return fallback


class Adapter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    path: str = Field(min_length=1, max_length=1024)
    multiplier: float = Field(ge=-4, le=4)


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, strict=True
    )
    width: int = Field(ge=256, le=4096)
    height: int = Field(ge=256, le=4096)
    steps: int = Field(ge=1, le=500)
    cfg: float = Field(ge=0, le=50)
    sampler: str = ""
    scheduler: str = ""
    negative_prompt: str = Field(default="", max_length=2000)
    clip_skip: int | None = Field(default=None, ge=1, le=12)
    flow_shift: float | None = Field(default=None, ge=0, le=100)
    vae_tiling: bool = False


def profile_family(key: str) -> str:
    if key == "qwen":
        return "qwen"
    if key == "zimage":
        return "zimage"
    return "sdxl"


def classify_lora(path: str) -> dict:
    """Classify a LoRA catalog ID or filename into explicit family, role, kind and steps.

    Stylistic adapters are never classified as step accelerators.
    """
    name = Path(path).name.lower()
    compact = re.sub(r"[-_\s]+", "", name)
    is_sdxl = "sdxl" in name
    is_qwen_or_flux = any(k in name for k in ("qwen", "flux", "zimage"))
    if "dmd2" in name and not is_qwen_or_flux:
        steps = 8 if "8step" in compact else 4
        return {
            "path": path,
            "family": "sdxl",
            "role": "accelerator",
            "kind": "dmd2",
            "steps": steps,
        }
    if "lightning" in name and not is_qwen_or_flux:
        steps = 4 if "4step" in compact else 8
        return {
            "path": path,
            "family": "sdxl",
            "role": "accelerator",
            "kind": "lightning",
            "steps": steps,
        }
    is_qwen_hint = not is_sdxl and (
        "qwen" in name or "omni" in name or "turbo" in name or name.startswith("demo")
    )
    if is_qwen_hint and "4step" in compact:
        return {
            "path": path,
            "family": "qwen",
            "role": "accelerator",
            "kind": "qwen_4step",
            "steps": 4,
        }
    if is_qwen_hint and "8step" in compact:
        return {
            "path": path,
            "family": "qwen",
            "role": "accelerator",
            "kind": "qwen_8step",
            "steps": 8,
        }
    family = (
        "sdxl"
        if is_sdxl
        else "qwen"
        if ("qwen" in name or "omni" in name)
        else "zimage"
        if "zimage" in name
        else "unknown"
    )
    return {
        "path": path,
        "family": family,
        "role": "style",
        "kind": None,
        "steps": None,
    }


def match_accelerator(
    loras: list[str], key: str, kind: str | None = None
) -> str | None:
    """Return a LoRA matching the profile family and requested accelerator kind, or None."""
    family = profile_family(key)
    for item in loras:
        meta = classify_lora(item)
        if meta["family"] != family or meta["role"] != "accelerator":
            continue
        if kind is None or meta["kind"] == kind:
            return item
    return None


def accelerators_for_profile(key: str, loras: list[str]) -> dict[str, str | None]:
    family = profile_family(key)
    if family == "qwen":
        return {
            "qwen_4step": match_accelerator(loras, key, "qwen_4step"),
            "qwen_8step": match_accelerator(loras, key, "qwen_8step"),
        }
    if family == "zimage":
        return {}
    return {
        "dmd2": match_accelerator(loras, key, "dmd2"),
        "lightning": match_accelerator(loras, key, "lightning"),
    }


def wire_models(recipe: dict | None, selected: dict[str, str]) -> dict[str, str]:
    """Build sd-server `model.models`, explicitly opting out of omitted recipe defaults.

    In pinned stable-diffusion.cpp (400a530), omitting a slot that has a default in the
    recipe causes the server to merge the default back in; sending an empty string opts out.
    """
    out = dict(selected)
    if not recipe:
        return out
    defaults = recipe.get("models") or {}
    required_any = recipe.get("required_any") or []
    for slot_id, default_val in defaults.items():
        if not default_val or slot_id in out:
            continue
        if slot_id in ("tae", "taesd") and ("tae" in out or "taesd" in out):
            continue
        if any(
            slot_id in group and set(out).intersection(group) for group in required_any
        ):
            out[slot_id] = ""
    return out


def _filter_decoder_choices(key, slot_id, raw_choices, files):
    """Keep VAE and TAE choices strictly matched to the model family; never return incompatible files."""
    qwen = key == "qwen"
    zimage = key == "zimage"
    if slot_id == "tae":
        tae_only = [
            f for f in raw_choices if files.get(f) == "vae_approx" or "tae" in f.lower()
        ]
        if zimage:
            # Z-Image uses FLUX 16-channel latents (taef1); never offer 4-ch TAESDXL or Qwen TAEQI2.1.
            return [f for f in tae_only if "taef1" in f.lower() or "flux" in f.lower()]
        if qwen:
            return [
                f
                for f in tae_only
                if "taesd" not in f.lower()
                and "taef1" not in f.lower()
                and "flux" not in f.lower()
            ]
        return [
            f
            for f in tae_only
            if "taeqi" not in f.lower()
            and "qwen" not in f.lower()
            and "taef1" not in f.lower()
            and "flux" not in f.lower()
        ]
    if slot_id == "vae":
        non_tae = [
            f
            for f in raw_choices
            if files.get(f) != "vae_approx" and "tae" not in f.lower()
        ]
        if qwen:
            return [
                f
                for f in non_tae
                if "flux" not in f.lower()
                and "sdxl" not in f.lower()
                and "/wai/" not in f.lower()
                and "/janku/" not in f.lower()
            ]
        if zimage:
            return [
                f
                for f in non_tae
                if "qwen" not in f.lower()
                and "sdxl" not in f.lower()
                and "/wai/" not in f.lower()
                and "/janku/" not in f.lower()
            ]
        return [
            f for f in non_tae if "qwen" not in f.lower() and "flux" not in f.lower()
        ]
    return raw_choices


def _default_decoder_file(key, slot_id, choices):
    """Select the preferred default VAE or TAE file for a profile without mixing families."""
    if not choices:
        return None
    if slot_id == "tae":
        needle = "taeqi" if key == "qwen" else "taef1" if key == "zimage" else "taesdxl"
        return next((c for c in choices if needle in c.lower()), choices[0])
    if key in ("wai", "wai_dmd2"):
        return next((c for c in choices if "wai" in c.lower()), choices[0])
    if key in ("janku", "janku_dmd2"):
        return next((c for c in choices if "janku" in c.lower()), choices[0])
    if key == "qwen":
        return next((c for c in choices if "qwen" in c.lower()), choices[0])
    if key == "zimage":
        return next((c for c in choices if "flux" in c.lower()), choices[0])
    return choices[0]


def template(
    key, name, recipe, files, caps, features, preset=None, *, tiling_locked=False
):
    """Expose only relevant slot IDs and catalog choices, never server paths."""
    qwen = key == "qwen"
    dmd2_variant = key in ("wai_dmd2", "janku_dmd2")
    defaults = recipe.get("defaults", {})
    limits = caps.get("limits", {})
    resolved = recipe.get("effective_features", {})
    any_slots = {s for group in recipe.get("required_any", []) for s in group}

    def supported(flag, default=False):
        return (
            features.get(flag) is not False
            and flag not in recipe.get("disabled_features", [])
            and resolved.get(flag, default or flag in recipe.get("features", []))
            is True
        )

    slots = []
    slot_choices = {}
    for slot in recipe["slots"]:
        categories = slot.get("categories") or [slot.get("category")]
        raw_choices = [
            file
            for file, category in files.items()
            if category in categories
            and (
                not qwen
                or slot["id"] != "diffusion_model"
                or file.lower().endswith(".gguf")
            )
        ]
        choices = _filter_decoder_choices(key, slot["id"], raw_choices, files)
        slot_choices[slot["id"]] = choices
        slots.append(
            {
                "id": slot["id"],
                "required": slot["required"]
                or slot["id"] in {"model", "diffusion_model"}
                or (
                    slot["id"] not in any_slots
                    and bool(recipe.get("models", {}).get(slot["id"]))
                ),
                "choices": choices,
            }
        )
    loras = (
        [
            item["path"]
            for item in caps.get("loras", [])
            if isinstance(item.get("path"), str)
        ]
        if supported("lora", True)
        else []
    )
    models = dict(preset.models) if preset else {}
    if not models and recipe.get("models"):
        preset_models = {
            slot_id: file_id
            for slot_id, file_id in recipe["models"].items()
            if isinstance(file_id, str)
            and file_id in files
            and file_id in slot_choices.get(slot_id, ())
        }
        if len(preset_models) == len(
            [v for v in recipe["models"].values() if isinstance(v, str) and v]
        ):
            models = preset_models

    default_vae = _default_decoder_file(key, "vae", slot_choices.get("vae", []))
    default_tae = _default_decoder_file(key, "tae", slot_choices.get("tae", []))
    if (
        "vae" in any_slots
        and "vae" not in models
        and "tae" not in models
        and default_vae
    ):
        models["vae"] = default_vae

    initial_loras = (
        [{"path": preset.lora, "multiplier": preset.multiplier}]
        if preset and preset.lora
        else []
    )
    accels = accelerators_for_profile(key, loras)
    if dmd2_variant and not initial_loras:
        dmd2_match = accels.get("dmd2")
        if dmd2_match:
            initial_loras = [{"path": dmd2_match, "multiplier": 1.0}]

    samplers = caps.get("samplers", [])
    schedulers = caps.get("schedulers", [])
    if dmd2_variant:
        sampler = (
            "lcm"
            if "lcm" in samplers
            else (
                "euler" if "euler" in samplers else defaults.get("sampling_method", "")
            )
        )
        scheduler = "discrete" if "discrete" in schedulers else ""
    else:
        sampler = defaults.get("sampling_method", "")
        scheduler = defaults.get("scheduler", "") if key == "zimage" else ""
    tiling_supported = supported("vae_tiling", True)
    effective_tiling_locked = bool(tiling_locked and tiling_supported)
    server_tiling_default = bool(
        caps.get("defaults_by_mode", {})
        .get("img_gen", {})
        .get("vae_tiling_params", {})
        .get("enabled", False)
    )
    initial_tiling = bool(
        tiling_supported
        and (
            effective_tiling_locked
            or server_tiling_default
            or dmd2_variant
            or key == "zimage"
        )
    )
    return {
        "id": key,
        "name": name,
        "recipe": recipe.get("id") or RECIPES[key],
        "slots": slots,
        "requiredAny": recipe.get("required_any", []),
        "decoder": {
            "default": "auto",
            "autoSlot": "vae" if default_vae else ("tae" if default_tae else None),
            "vae": default_vae,
            "tae": default_tae,
        },
        "loras": loras,
        "accelerators": accels,
        "needsLora": key in ACCELERATED,
        "negative": supported("negative_prompt", True),
        "tiling": tiling_supported,
        "tilingLocked": effective_tiling_locked,
        "clip": supported("clip_skip"),
        "flow": supported("flow_shift"),
        "samplers": samplers,
        "schedulers": schedulers,
        "multiple": recipe.get("size_multiple", 32 if qwen else 64),
        "minWidth": max(256, limits.get("min_width", 256)),
        "minHeight": max(256, limits.get("min_height", 256)),
        "maxWidth": min(4096, limits.get("max_width", 4096)),
        "maxHeight": min(4096, limits.get("max_height", 4096)),
        "pixels": min(4096**2, limits.get("max_generation_pixels", 4096**2)),
        "initial": {
            "components": models,
            "loras": initial_loras,
            "settings": Settings(
                width=1024 if dmd2_variant else defaults.get("width", 1024),
                height=1024 if dmd2_variant else defaults.get("height", 1024),
                steps=preset.steps
                if preset
                else 4
                if key in ACCELERATED
                else defaults.get("steps", 20),
                cfg=1.0 if (qwen or dmd2_variant) else defaults.get("cfg_scale", 5),
                sampler=sampler if sampler in samplers else "",
                scheduler=scheduler if scheduler in schedulers else "",
                vae_tiling=initial_tiling,
            ).model_dump(),
        },
    }


def demo_templates(profiles):
    items = []
    for key, (name, *_) in profiles.items():
        recipe = {
            "slots": [
                {"id": "vae", "required": False, "category": "vae"},
                {"id": "tae", "required": False, "category": "vae_approx"},
            ],
            "required_any": [["vae", "tae"]],
            "features": ["flow_shift" if key in ("qwen", "zimage") else "clip_skip"],
            "defaults": (
                {
                    "width": 768,
                    "height": 768,
                    "steps": 8,
                    "cfg_scale": 1,
                    "sampling_method": "euler",
                    "scheduler": "discrete",
                }
                if key == "zimage"
                else {}
            ),
        }
        caps = {
            "samplers": ["euler", "euler_a", "dpm++2m", "lcm"],
            "schedulers": ["discrete", "karras", "exponential", "sgm_uniform"],
            "loras": [] if key in DMD2_PROFILES else [{"path": DEMO_LORA}],
        }
        demo_files = {"DEMO · VAE": "vae"}
        if key != "zimage":
            demo_files["DEMO · TAEQI2.1" if key == "qwen" else "DEMO · TAESDXL"] = (
                "vae_approx"
            )
        item = template(key, name, recipe, demo_files, caps, {})
        if key == "qwen":
            item["initial"]["loras"] = [{"path": DEMO_LORA, "multiplier": 1}]
        items.append(item)
    return items


def validate(item, settings, models, loras):
    if (item["needsLora"] and not loras) or any(
        entry.path not in item["loras"] for entry in loras
    ):
        raise EngineError("missingLora")
    if len({entry.path for entry in loras}) != len(loras):
        raise EngineError("duplicateLora")
    if not models.keys() <= {s["id"] for s in item["slots"]}:
        raise EngineError("selection")
    for slot in item["slots"]:
        key = slot["id"]
        required = slot["required"] or (
            key == "llm_vision" and models.get("llm", "").lower().endswith(".gguf")
        )
        if (required or key in models) and models.get(key) not in slot["choices"]:
            raise EngineError("selection")
    if any(not set(models).intersection(group) for group in item["requiredAny"]):
        raise EngineError("selection")
    if "vae" in models and "tae" in models:
        raise EngineError("selection")
    if (
        not item["minWidth"] <= settings.width <= item["maxWidth"]
        or not item["minHeight"] <= settings.height <= item["maxHeight"]
        or settings.width % item["multiple"]
        or settings.height % item["multiple"]
        or settings.width * settings.height > item["pixels"]
    ):
        raise EngineError("invalidSize")
    if (
        (settings.sampler and settings.sampler not in item["samplers"])
        or (settings.scheduler and settings.scheduler not in item["schedulers"])
        or (settings.negative_prompt and not item["negative"])
        or (settings.vae_tiling and not item["tiling"])
        or (settings.flow_shift is not None and not item["flow"])
        or (settings.clip_skip is not None and not item["clip"])
    ):
        raise EngineError("unsupported")


def native_settings(settings, *, tiling_supported=True, tiling_locked=False):
    sample = {"sample_steps": settings.steps, "guidance": {"txt_cfg": settings.cfg}}
    if settings.sampler:
        sample["sample_method"] = settings.sampler
    if settings.scheduler:
        sample["scheduler"] = settings.scheduler
    if settings.flow_shift is not None:
        sample["flow_shift"] = settings.flow_shift
    result = {"sample_params": sample}
    if settings.negative_prompt:
        result["negative_prompt"] = settings.negative_prompt
    if settings.clip_skip is not None:
        result["clip_skip"] = settings.clip_skip
    if tiling_locked:
        result["vae_tiling_params"] = {"enabled": True}
    elif tiling_supported:
        result["vae_tiling_params"] = {"enabled": bool(settings.vae_tiling)}
    elif settings.vae_tiling:
        result["vae_tiling_params"] = {"enabled": True}
    return result
