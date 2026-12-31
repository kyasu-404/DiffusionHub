"""Public form schema and validation shared by submission and execution."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .components import (
    classify_lora_meta,
    collect_peer_defaults,
    compatibility_status,
    evaluate_lora_option,
    evaluate_slot_option,
    infer_recipe_architecture,
    inspect_component,
    option_dict,
    strip_dir_prefix,
)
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
    low = key.lower()
    if low == "qwen" or "qwen" in low:
        return "qwen"
    if low == "zimage" or "z-image" in low or "z_image" in low:
        return "zimage"
    if low in ("wai", "wai_dmd2", "janku", "janku_dmd2", "dmd2") or any(
        tok in low for tok in ("sdxl", "wai", "janku", "illustrious", "pony", "noobai")
    ):
        return "sdxl"
    return "unknown"


def classify_lora(path: str) -> dict:
    """Classify a LoRA catalog ID or filename into explicit family, role, kind and steps.

    Stylistic adapters are never classified as step accelerators.
    """
    meta = classify_lora_meta(path)
    return {
        "path": meta["path"],
        "family": meta["family"],
        "role": meta["role"],
        "kind": meta["kind"],
        "steps": meta["steps"],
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


def _match_lora_file_entry(
    lora_path: str, file_entries: list[dict] | None
) -> dict | None:
    if not file_entries:
        return None
    clean_lora = strip_dir_prefix(lora_path).lstrip("/")
    lora_name = Path(clean_lora).name.lower()
    for entry in file_entries:
        if entry.get("category") != "loras":
            continue
        eid = strip_dir_prefix(str(entry.get("id") or ""))
        rel = str(entry.get("relative_path") or "")
        if eid == clean_lora or rel == clean_lora or rel.endswith("/" + clean_lora):
            return entry
    for entry in file_entries:
        if entry.get("category") != "loras":
            continue
        ename = Path(str(entry.get("name") or entry.get("id") or "")).name.lower()
        if ename == lora_name:
            return entry
    return None


def template(
    key,
    name,
    recipe,
    files,
    caps,
    features,
    preset=None,
    *,
    tiling_locked=False,
    file_entries=None,
    all_recipes=None,
    trusted_roots=None,
):
    """Expose compatible & inspectable slot choices and metadata, never server paths."""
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

    entry_map = (
        {
            entry["id"]: entry
            for entry in file_entries
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }
        if file_entries
        else {}
    )
    infos = {
        fid: inspect_component(
            fid,
            cat,
            raw_entry=entry_map.get(fid),
            trusted_roots=trusted_roots,
        )
        for fid, cat in files.items()
    }
    target = infer_recipe_architecture(recipe, profile_key=key, infos=infos)
    target.peer_defaults = collect_peer_defaults(target, all_recipes, infos)

    recipe_models = recipe.get("models") or {}
    # Order slots so primary model & text encoder resolve before vision projector
    slot_defs = list(recipe["slots"])
    eval_order = sorted(
        slot_defs,
        key=lambda s: (
            0
            if s["id"] in ("diffusion_model", "model")
            else 1
            if s["id"] in ("llm", "clip_l", "clip_g", "t5xxl")
            else 2
        ),
    )

    slot_results: dict[str, dict] = {}
    selected_llm_info = None
    for slot in eval_order:
        sid = slot["id"]
        categories = slot.get("categories") or [slot.get("category")]
        raw_choices = [
            file for file, category in files.items() if category in categories
        ]
        r_default = (
            recipe_models.get(sid) if isinstance(recipe_models.get(sid), str) else None
        )
        compat_scored = []
        incompat_list = []
        for fid in raw_choices:
            info = infos[fid]
            is_compat, score, reason = evaluate_slot_option(
                target,
                sid,
                info,
                recipe_default=r_default,
                selected_llm=selected_llm_info if sid == "llm_vision" else None,
            )
            c_status = compatibility_status(
                target,
                sid,
                info,
                compatible=is_compat,
                recipe_default=r_default,
            )
            if is_compat:
                verified_rank = 1 if c_status == "compatible" else 0
                compat_scored.append((verified_rank, score, c_status, info))
            else:
                incompat_list.append((reason or "incompatible", info))
        compat_scored.sort(
            key=lambda item: (-item[0], -item[1], item[3].name.lower(), item[3].id)
        )
        incompat_list.sort(key=lambda pair: (pair[0], pair[1].name.lower(), pair[1].id))

        # Only mark verified-compatible (or recipe-default) candidates as recommended ★
        top_verified = next(
            (item[3].id for item in compat_scored if item[0] == 1), None
        )
        recommended_id = top_verified
        if sid == "llm" and compat_scored:
            selected_llm_info = infos[recommended_id or compat_scored[0][3].id]

        options = [
            option_dict(
                info,
                compatible=True,
                recommended=(recommended_id is not None and info.id == recommended_id),
                reason=None,
                compat_status=c_status,
            )
            for _vr, _sc, c_status, info in compat_scored
        ] + [
            option_dict(
                info,
                compatible=False,
                recommended=False,
                reason=reason,
                compat_status="incompatible",
            )
            for reason, info in incompat_list
        ]
        compat_ids = [info.id for _vr, _sc, _cs, info in compat_scored]
        all_ids = compat_ids + [info.id for _r, info in incompat_list]
        slot_required = bool(
            slot.get("required")
            or sid in {"model", "diffusion_model"}
            or (sid not in any_slots and bool(r_default))
        )
        slot_results[sid] = {
            "id": sid,
            "required": slot_required,
            "choices": compat_ids,
            "allChoices": all_ids,
            "options": options,
            "recommended": recommended_id,
            "missingCompatible": bool(slot_required and not compat_ids),
        }

    # Preserve original recipe slot order in API payload
    slots = [slot_results[s["id"]] for s in slot_defs]
    slot_choices = {s["id"]: s["choices"] for s in slots}

    raw_loras = (
        [
            item["path"]
            for item in caps.get("loras", [])
            if isinstance(item.get("path"), str)
        ]
        if supported("lora", True)
        else []
    )
    preferred_lora_kind = (
        "qwen_4step"
        if target.architecture == "qwen_image"
        else "dmd2"
        if dmd2_variant or key == "dmd2"
        else None
    )
    lora_compat_scored = []
    lora_incompat = []
    for lpath in raw_loras:
        matched_entry = _match_lora_file_entry(lpath, file_entries)
        linfo = inspect_component(
            lpath,
            "loras",
            raw_entry=matched_entry,
            trusted_roots=trusted_roots,
        )
        is_compat, score, reason = evaluate_lora_option(
            target, linfo, preferred_kind=preferred_lora_kind
        )
        if is_compat:
            lora_compat_scored.append((score, linfo))
        else:
            lora_incompat.append((reason or "wrongLoraArch", linfo))
    lora_compat_scored.sort(
        key=lambda pair: (-pair[0], pair[1].name.lower(), pair[1].id)
    )
    lora_incompat.sort(key=lambda pair: (pair[0], pair[1].name.lower(), pair[1].id))

    recommended_lora_id = None
    if preferred_lora_kind:
        for _sc, linfo in lora_compat_scored:
            if linfo.accel_kind == preferred_lora_kind:
                recommended_lora_id = linfo.id
                break
    elif target.architecture == "sdxl":
        for _sc, linfo in lora_compat_scored:
            if linfo.lora_role == "accelerator":
                recommended_lora_id = linfo.id
                break

    lora_options = [
        option_dict(
            linfo,
            compatible=True,
            recommended=(linfo.id == recommended_lora_id),
            reason=None,
            compat_status=compatibility_status(target, "lora", linfo, compatible=True),
        )
        for _sc, linfo in lora_compat_scored
    ] + [
        option_dict(
            linfo,
            compatible=False,
            recommended=False,
            reason=reason,
            compat_status="incompatible",
        )
        for reason, linfo in lora_incompat
    ]
    loras = [linfo.id for _sc, linfo in lora_compat_scored]
    all_loras = loras + [linfo.id for _r, linfo in lora_incompat]

    # Build recommended components automatically for zero-manual-setup generation
    models: dict[str, str] = {}
    if preset:
        models = dict(preset.models)
    else:
        for slot_id, file_id in recipe_models.items():
            if (
                isinstance(file_id, str)
                and file_id in files
                and file_id in slot_choices.get(slot_id, ())
            ):
                models[slot_id] = file_id
        for s in slots:
            sid = s["id"]
            if sid in models:
                continue
            if s["required"] and s["recommended"]:
                models[sid] = s["recommended"]
        # Automatically attach compatible vision projector (mmproj) when GGUF LLM needs it
        if (
            "llm_vision" in slot_results
            and "llm_vision" not in models
            and models.get("llm", "").lower().endswith(".gguf")
            and slot_results["llm_vision"]["recommended"]
        ):
            models["llm_vision"] = slot_results["llm_vision"]["recommended"]

    default_vae = (
        slot_results["vae"]["recommended"]
        or (
            slot_results["vae"]["choices"][0]
            if slot_results["vae"]["choices"]
            else None
        )
        if "vae" in slot_results
        else None
    )
    default_tae = (
        slot_results["tae"]["recommended"]
        or (
            slot_results["tae"]["choices"][0]
            if slot_results["tae"]["choices"]
            else None
        )
        if "tae" in slot_results
        else None
    )
    if (
        "vae" in any_slots
        and "vae" not in models
        and "tae" not in models
        and (default_vae or default_tae)
    ):
        if default_vae:
            models["vae"] = default_vae
        elif default_tae:
            models["tae"] = default_tae

    initial_loras = (
        [{"path": preset.lora, "multiplier": preset.multiplier}]
        if preset and preset.lora
        else []
    )
    # Build accelerators strictly from target architecture (never treat unknown as SDXL)
    if target.architecture == "qwen_image":
        accels = {
            "qwen_4step": next(
                (
                    li.id
                    for _sc, li in lora_compat_scored
                    if li.lora_role == "accelerator" and li.accel_kind == "qwen_4step"
                ),
                None,
            ),
            "qwen_8step": next(
                (
                    li.id
                    for _sc, li in lora_compat_scored
                    if li.lora_role == "accelerator" and li.accel_kind == "qwen_8step"
                ),
                None,
            ),
        }
    elif target.architecture == "sdxl":
        accels = {
            "dmd2": next(
                (
                    li.id
                    for _sc, li in lora_compat_scored
                    if li.lora_role == "accelerator" and li.accel_kind == "dmd2"
                ),
                None,
            ),
            "lightning": next(
                (
                    li.id
                    for _sc, li in lora_compat_scored
                    if li.lora_role == "accelerator" and li.accel_kind == "lightning"
                ),
                None,
            ),
        }
    else:
        accels = {}
    if not initial_loras:
        if dmd2_variant and accels.get("dmd2"):
            initial_loras = [{"path": accels["dmd2"], "multiplier": 1.0}]
        elif qwen and accels.get("qwen_4step"):
            initial_loras = [{"path": accels["qwen_4step"], "multiplier": 1.0}]

    # Collect structured missing component warnings for clear UI feedback
    missing_components: list[dict[str, str]] = []
    for s in slots:
        sid = s["id"]
        needs_vision = sid == "llm_vision" and models.get("llm", "").lower().endswith(
            ".gguf"
        )
        if (s["required"] or needs_vision) and not s["choices"]:
            missing_components.append({"slot": sid, "reason": "noCompatibleComponent"})
    for group in recipe.get("required_any", []):
        if not any(slot_choices.get(sid) for sid in group):
            missing_components.append(
                {"slot": "/".join(group), "reason": "noCompatibleDecoder"}
            )
    if key in ACCELERATED and not initial_loras and not loras:
        missing_components.append({"slot": "lora", "reason": "noCompatibleLora"})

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
    has_model_slot = any(s["id"] == "model" for s in slot_defs)
    vae_in_required_any = any("vae" in grp for grp in recipe.get("required_any", []))
    vae_required = bool(slot_results.get("vae", {}).get("required"))
    has_builtin_vae = bool(
        has_model_slot and not vae_in_required_any and not vae_required
    )
    return {
        "id": key,
        "name": name,
        "architecture": target.architecture,
        "recipe": recipe.get("id") or RECIPES.get(key, key),
        "slots": slots,
        "requiredAny": recipe.get("required_any", []),
        "decoder": {
            "default": "auto",
            "autoSlot": (
                "builtin"
                if has_builtin_vae
                else ("vae" if default_vae else ("tae" if default_tae else None))
            ),
            "builtinVae": has_builtin_vae,
            "vae": default_vae,
            "tae": default_tae,
        },
        "loras": loras,
        "allLoras": all_loras,
        "loraOptions": lora_options,
        "accelerators": accels,
        "missingComponents": missing_components,
        "recommended": {
            "components": dict(models),
            "loras": list(initial_loras),
            "decoderMode": "auto",
        },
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


def validate(item, settings, models, loras, *, allow_incompatible=False):
    valid_loras = (
        item.get("allLoras", item["loras"]) if allow_incompatible else item["loras"]
    )
    if (item["needsLora"] and not loras) or any(
        entry.path not in valid_loras for entry in loras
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
        allowed = (
            slot.get("allChoices", slot["choices"])
            if allow_incompatible
            else slot["choices"]
        )
        if (required or key in models) and models.get(key) not in allowed:
            raise EngineError("selection")
    if any(not set(models).intersection(group) for group in item["requiredAny"]):
        raise EngineError("selection")
    if "vae" in models and "tae" in models:
        raise EngineError("selection")
    # Pair compatibility check: selected llm and llm_vision must agree in dimension and variant
    if not allow_incompatible and "llm" in models and "llm_vision" in models:
        slots_by_id = {s["id"]: s for s in item["slots"]}
        llm_opt = next(
            (
                o
                for o in slots_by_id.get("llm", {}).get("options", ())
                if o.get("id") == models["llm"]
            ),
            None,
        )
        vis_opt = next(
            (
                o
                for o in slots_by_id.get("llm_vision", {}).get("options", ())
                if o.get("id") == models["llm_vision"]
            ),
            None,
        )
        if llm_opt and vis_opt:
            emb = llm_opt.get("embeddingLength")
            pdim = vis_opt.get("projectionDim")
            if emb is not None and pdim is not None and emb != pdim:
                raise EngineError("selection")
            lv = llm_opt.get("llmVariant")
            vv = vis_opt.get("llmVariant")
            if lv and vv and lv.split("_")[0] != vv.split("_")[0]:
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
