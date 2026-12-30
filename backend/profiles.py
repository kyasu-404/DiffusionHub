"""Public form schema and validation shared by submission and execution."""

from pydantic import BaseModel, ConfigDict, Field

from .sdcpp import EngineError

RECIPES = {
    "qwen": "qwen-image-21",
    "wai": "sdxl-checkpoint",
    "janku": "sdxl-checkpoint",
    "dmd2": "sdxl-checkpoint",
}
RECIPE_CANDIDATES = {
    "qwen": ("qwen-image-21",),
    "wai": ("wai-sdxl", "sdxl-checkpoint"),
    "janku": ("janku-sdxl", "sdxl-checkpoint"),
    "dmd2": ("sdxl-checkpoint", "wai-sdxl", "janku-sdxl"),
}
ACCELERATED = {"qwen", "dmd2"}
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


def template(key, name, recipe, files, caps, features, preset=None):
    """Expose only relevant slot IDs and catalog choices, never server paths."""
    qwen = key == "qwen"
    defaults = recipe.get("defaults", {})
    limits = caps.get("limits", {})
    resolved = recipe.get("effective_features", {})

    def supported(flag, default=False):
        return (
            features.get(flag) is not False
            and flag not in recipe.get("disabled_features", [])
            and resolved.get(flag, default or flag in recipe.get("features", []))
            is True
        )

    slots = []
    for slot in recipe["slots"]:
        categories = slot.get("categories") or [slot.get("category")]
        choices = [
            file
            for file, category in files.items()
            if category in categories
            and (
                not qwen
                or slot["id"] != "diffusion_model"
                or file.lower().endswith(".gguf")
            )
        ]
        slots.append(
            {
                "id": slot["id"],
                "required": slot["required"]
                or slot["id"] in {"model", "diffusion_model"}
                or bool(recipe.get("models", {}).get(slot["id"])),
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
    models = preset.models if preset else {}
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
    sampler = defaults.get("sampling_method", "")
    samplers = caps.get("samplers", [])
    return {
        "id": key,
        "name": name,
        "recipe": recipe.get("id") or RECIPES[key],
        "slots": slots,
        "requiredAny": recipe.get("required_any", []),
        "loras": loras,
        "needsLora": key in ACCELERATED,
        "negative": supported("negative_prompt", True),
        "tiling": supported("vae_tiling", True),
        "clip": supported("clip_skip"),
        "flow": supported("flow_shift"),
        "samplers": samplers,
        "schedulers": caps.get("schedulers", []),
        "multiple": recipe.get("size_multiple", 32 if qwen else 64),
        "minWidth": max(256, limits.get("min_width", 256)),
        "minHeight": max(256, limits.get("min_height", 256)),
        "maxWidth": min(4096, limits.get("max_width", 4096)),
        "maxHeight": min(4096, limits.get("max_height", 4096)),
        "pixels": min(4096**2, limits.get("max_generation_pixels", 4096**2)),
        "initial": {
            "components": models,
            "loras": [{"path": preset.lora, "multiplier": preset.multiplier}]
            if preset and preset.lora
            else [],
            "settings": Settings(
                width=defaults.get("width", 1024),
                height=defaults.get("height", 1024),
                steps=preset.steps
                if preset
                else 4
                if key in ACCELERATED
                else defaults.get("steps", 20),
                cfg=defaults.get("cfg_scale", 1 if qwen else 5),
                sampler=sampler if sampler in samplers else "",
            ).model_dump(),
        },
    }


def demo_templates(profiles):
    items = []
    for key, (name, *_) in profiles.items():
        recipe = {
            "slots": [{"id": "vae", "required": False, "category": "vae"}],
            "features": ["flow_shift" if key == "qwen" else "clip_skip"],
        }
        caps = {
            "samplers": ["euler", "euler_a", "dpm++2m"],
            "schedulers": ["discrete", "karras", "exponential"],
            "loras": [] if key == "dmd2" else [{"path": DEMO_LORA}],
        }
        item = template(key, name, recipe, {"DEMO · VAE": "vae"}, caps, {})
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
