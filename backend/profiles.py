"""Public form schema and validation shared by submission and execution."""

from pydantic import BaseModel, ConfigDict, Field

from .sdcpp import EngineError

RECIPES = {
    "qwen": "qwen-image-21",
    "wai": "sdxl-checkpoint",
    "wai_dmd2": "sdxl-checkpoint",
    "janku": "sdxl-checkpoint",
    "janku_dmd2": "sdxl-checkpoint",
    "dmd2": "sdxl-checkpoint",
}
RECIPE_CANDIDATES = {
    "qwen": ("qwen-image-21",),
    "wai": ("wai-sdxl-flex", "wai-sdxl", "sdxl-checkpoint"),
    "wai_dmd2": ("wai-sdxl-flex", "wai-sdxl", "sdxl-checkpoint"),
    "janku": ("janku-sdxl-flex", "janku-sdxl", "sdxl-checkpoint"),
    "janku_dmd2": ("janku-sdxl-flex", "janku-sdxl", "sdxl-checkpoint"),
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


def _filter_decoder_choices(key, slot_id, raw_choices, files):
    """Keep VAE and TAE choices cleanly matched to the model family."""
    qwen = key == "qwen"
    if slot_id == "tae":
        tae_only = [
            f for f in raw_choices if files.get(f) == "vae_approx" or "tae" in f.lower()
        ]
        pool = tae_only or raw_choices
        if qwen:
            family = [f for f in pool if "taesd" not in f.lower()]
            return family or pool
        family = [f for f in pool if "taeqi" not in f.lower()]
        return family or pool
    if slot_id == "vae":
        non_tae = [
            f
            for f in raw_choices
            if files.get(f) != "vae_approx" and "tae" not in f.lower()
        ]
        return non_tae or raw_choices
    return raw_choices


def _default_decoder_file(key, slot_id, choices):
    """Select the preferred default VAE or TAE file for a profile without mixing families."""
    if not choices:
        return None
    if slot_id == "tae":
        needle = "taeqi" if key == "qwen" else "taesdxl"
        return next((c for c in choices if needle in c.lower()), choices[0])
    if key in ("wai", "wai_dmd2"):
        return next((c for c in choices if "wai" in c.lower()), choices[0])
    if key in ("janku", "janku_dmd2"):
        return next((c for c in choices if "janku" in c.lower()), choices[0])
    if key == "qwen":
        return next((c for c in choices if "qwen" in c.lower()), choices[0])
    return choices[0]


def template(key, name, recipe, files, caps, features, preset=None):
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
            if isinstance(file_id, str) and file_id in files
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
    if dmd2_variant and not initial_loras:
        dmd2_match = next((x for x in loras if "dmd2" in x.lower()), None)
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
        scheduler = ""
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
        "needsLora": key in ACCELERATED,
        "negative": supported("negative_prompt", True),
        "tiling": supported("vae_tiling", True),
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
                vae_tiling=bool(dmd2_variant and supported("vae_tiling", True)),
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
            "features": ["flow_shift" if key == "qwen" else "clip_skip"],
        }
        caps = {
            "samplers": ["euler", "euler_a", "dpm++2m", "lcm"],
            "schedulers": ["discrete", "karras", "exponential", "sgm_uniform"],
            "loras": [] if key in DMD2_PROFILES else [{"path": DEMO_LORA}],
        }
        demo_files = {
            "DEMO · VAE": "vae",
            "DEMO · TAEQI2.1" if key == "qwen" else "DEMO · TAESDXL": "vae_approx",
        }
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


def native_settings(settings):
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
    if settings.vae_tiling:
        result["vae_tiling_params"] = {"enabled": True}
    return result
