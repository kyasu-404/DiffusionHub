"""Owner-managed sd-server. No lifecycle operations or implicit current model."""

import hashlib
import os
import time

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .components import discover_extra_recipes, inspect_component
from .engine import PROFILES, Cancelled, Execution, Snapshot, Suspended
from .history import clean_png, observations
from .profiles import (
    ACCELERATED,
    choose_recipe,
    native_settings,
    template,
    validate,
    wire_models,
)
from .sdcpp import Client, EngineError, png, require


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    recipe: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,128}$")
    models: dict[str, str] = Field(min_length=1)
    steps: int = Field(ge=1, le=500)
    lora: str | None = None
    multiplier: float = 1.0


def check_profile(selection, recipes, files, caps):
    recipe = recipes.get(selection.recipe)
    if not recipe or "video_frames" in recipe.get("defaults", {}):
        return "selection"
    slots = {s["id"]: s for s in recipe["slots"]}
    models = selection.models
    if (
        not ({"model", "diffusion_model"} & models.keys())
        or not models.keys() <= slots.keys()
    ):
        return "selection"
    if any(s["required"] and k not in models for k, s in slots.items()):
        return "selection"
    if any(
        not set(models).intersection(group) for group in recipe.get("required_any", [])
    ):
        return "selection"
    for key, value in models.items():
        slot = slots[key]
        categories = slot.get("categories") or [slot.get("category")]
        if value not in files or (
            categories != [None] and files[value] not in categories
        ):
            return "selection"
    # Reject implicit file selections inherited from mutable user recipes,
    # while allowing a required_any alternative (e.g. tae replacing default vae).
    required_any = recipe.get("required_any", [])
    for k, v in recipe.get("models", {}).items():
        if not v or k in models:
            continue
        satisfied_by_alt = any(
            k in group and set(models).intersection(group) for group in required_any
        )
        if not satisfied_by_alt:
            return "selection"
    if selection.lora is not None and (
        recipe.get("effective_features", {}).get("lora") is False
        or "lora" in recipe.get("disabled_features", [])
        or selection.lora not in {item["path"] for item in caps.get("loras", [])}
    ):
        return "missingLora"
    return None


class External:
    mode = "external"

    def __init__(self, client, profiles, duration=3600, interval=1):
        self.client = client
        self.profiles = profiles
        self.duration = duration
        self.interval = interval
        self.target = hashlib.sha256(client.base.encode()).hexdigest()

    @classmethod
    def from_env(cls):
        client = Client(
            os.environ["DIFFUSIONHUB_URL"], os.getenv("DIFFUSIONHUB_KEY", "")
        )
        profiles = TypeAdapter(dict[str, Selection]).validate_json(
            os.getenv("DIFFUSIONHUB_PROFILES", "{}")
        )
        if not profiles.keys() <= PROFILES.keys():
            raise ValueError
        return cls(client, profiles)

    def discover(self, profiles):
        cancel, _, errors = self.catalog(profiles)
        return cancel, errors

    def catalog(self, profiles):
        cancel, templates, errors, _ = self._catalog_with_recipes(profiles)
        return cancel, templates, errors

    def _catalog_with_recipes(self, profiles):
        caps = self.client.capabilities()
        try:
            require(caps["generation_model_selection"] is True)
            modes = caps["supported_modes"]
            formats = caps["output_formats_by_mode"]["img_gen"]
            require(
                isinstance(modes, list)
                and isinstance(formats, list)
                and "png" in formats
            )
            status = self.client.status()
            require(status["state"] in ("empty", "configured"))
            # Modes describe the current model. An empty server has no modes.
            if status["state"] == "configured" and "img_gen" not in modes:
                raise EngineError("noImage")
            features = (
                caps["features_by_mode"]["img_gen"]
                if "img_gen" in modes
                else caps["features"]
            )
            cancel = all(
                features.get(flag) is True
                for flag in ("cancel_queued", "cancel_generating")
            )
            recipes = {r["id"]: r for r in self.client.recipes()["recipes"]}
            file_entries = list(self.client.model_files()["files"])
            files = {f["id"]: f["category"] for f in file_entries}
            trusted_roots = None
            if hasattr(self, "models_dir"):
                roots = [self.models_dir, *getattr(self, "extra_models_dirs", ())]
                trusted_roots = tuple(roots)
            tiling_locked = bool(
                self.mode == "managed" and getattr(self, "vae_tiling", False)
            )
            errors = {}
            templates = {}
            for name in dict.fromkeys([*profiles, *PROFILES]):
                profile = profiles.get(name)
                if name in PROFILES:
                    recipe = choose_recipe(name, recipes, files, profile)
                    display_name = PROFILES[name][0]
                elif profile and profile.recipe in recipes:
                    recipe = recipes[profile.recipe]
                    display_name = str(recipe.get("name") or name)
                else:
                    recipe = None
                    display_name = name
                if not recipe:
                    errors[name] = "selection"
                    continue
                item = template(
                    name,
                    display_name,
                    recipe,
                    files,
                    caps,
                    features,
                    profile,
                    tiling_locked=tiling_locked,
                    file_entries=file_entries,
                    all_recipes=recipes,
                    trusted_roots=trusted_roots,
                )
                templates[name] = item
                if not profile:
                    continue
                problem = check_profile(profile, recipes, files, caps)
                valid_loras = item.get("allLoras", item["loras"])
                if (name in ACCELERATED and not profile.lora) or (
                    profile.lora and profile.lora not in valid_loras
                ):
                    problem = "missingLora"
                if problem:
                    errors[name] = problem

            # Auto-discover additional newly installed models/user recipes
            infos = {
                f["id"]: inspect_component(
                    f["id"],
                    f["category"],
                    raw_entry=f,
                    trusted_roots=trusted_roots,
                )
                for f in file_entries
                if isinstance(f, dict) and isinstance(f.get("id"), str)
            }
            for extra_id, extra_name, extra_recipe in discover_extra_recipes(
                templates, recipes, infos
            ):
                if extra_id in templates:
                    continue
                templates[extra_id] = template(
                    extra_id,
                    extra_name,
                    extra_recipe,
                    files,
                    caps,
                    features,
                    tiling_locked=tiling_locked,
                    file_entries=file_entries,
                    all_recipes=recipes,
                    trusted_roots=trusted_roots,
                )
            return cancel, templates, errors, recipes
        except (TypeError, KeyError, AttributeError, ValueError):
            raise EngineError("incompatible") from None

    def snapshot(self, prompt, profile, seed):
        p = self.profiles[profile]
        name, fmt, *_ = PROFILES[profile]
        return Snapshot(
            mode=self.mode,
            model=name,
            format=fmt,
            lora=p.lora,
            steps=p.steps,
            profile=profile,
            prompt=prompt,
            seed=seed,
            recipe=p.recipe,
            components=tuple(p.models.items()),
            multiplier=p.multiplier,
            target=self.target,
        ).model_dump_json()

    def execute(self, run: Execution):
        request = run.request
        if request.target != self.target:
            raise EngineError("targetChanged", uncertain=True)
        if run.recovering:
            if not run.engine_id or not run.created or not run.deadline:
                raise EngineError("unknownPost", uncertain=True)
            return self.poll(run, run.engine_id, run.created, run.deadline)
        profile = Selection(
            recipe=request.recipe,
            models=dict(request.components),
            steps=request.steps,
            lora=request.lora,
            multiplier=request.multiplier,
        )
        cancel, templates, errors, recipes = self._catalog_with_recipes(
            {request.profile: profile}
        )
        if request.profile in errors:
            raise EngineError(errors[request.profile])
        tpl = templates[request.profile]
        if request.settings:
            validate(
                tpl,
                request.settings,
                profile.models,
                request.loras,
                allow_incompatible=request.allow_incompatible,
            )
        run.progress(-1, "submitting", cancel)
        if run.cancelled():
            raise Cancelled
        recipe_def = recipes.get(profile.recipe)
        wire_selection = wire_models(recipe_def, profile.models)
        body = {
            "model": {"recipe": profile.recipe, "models": wire_selection},
            "prompt": request.prompt,
            "seed": request.seed,
            "width": request.size[0],
            "height": request.size[1],
            "batch_count": 1,
            "sample_params": {"sample_steps": request.steps},
            "output_format": "png",
            "preview": "none",
            "embed_image_metadata": False,
            "lora": [
                {
                    "path": profile.lora,
                    "multiplier": profile.multiplier,
                    "is_high_noise": False,
                }
            ]
            if profile.lora
            else [],
        }
        if request.settings:
            body.update(
                native_settings(
                    request.settings,
                    tiling_supported=bool(tpl.get("tiling")),
                    tiling_locked=bool(tpl.get("tilingLocked")),
                )
            )
            body["lora"] = [
                {**entry.model_dump(), "is_high_noise": False}
                for entry in request.loras
            ]
        deadline = time.time() + self.duration
        job, created = self.client.submit(body)
        run.accepted(job, created, deadline)
        return self.poll(run, job, created, deadline)

    def poll(self, run, job, created, deadline):
        cancel_confirmed = False
        cancel_attempts = 0
        max_cancel_attempts = 5
        pending = None
        failures = 0
        while not run.stop.is_set():
            try:
                reply = pending if pending is not None else self.client.job(job)
                pending = None
                require(
                    reply.get("kind") == "img_gen"
                    and reply.get("id") == job
                    and reply.get("created") == created
                )
                status = reply.get("status")
                if status == "completed":
                    data = png(reply.get("result"))
                    run.observed.update(observations(reply))
                    return clean_png(data, keep_color=True)
                if status == "failed":
                    raise EngineError("engine")
                if status == "cancelled":
                    raise Cancelled
                require(status in ("queued", "generating"))
                if reply.get("cancel_requested") is True:
                    cancel_confirmed = True
                if time.time() >= deadline:
                    raise EngineError("jobTimeout")
                phase, ratio, step_done, step_total, eta_s = progress_detail(
                    status, reply.get("progress")
                )
                run.progress(
                    ratio,
                    phase,
                    step=step_done,
                    total_steps=step_total,
                    eta_s=eta_s,
                )
                failures = 0
                if (
                    run.cancelled()
                    and not cancel_confirmed
                    and cancel_attempts < max_cancel_attempts
                    and time.time() < deadline
                ):
                    cancel_attempts += 1
                    # A terminal reply may already contain the only copy before TTL.
                    response = self.client.cancel(job)
                    if response:
                        if "id" in response:
                            require(response.get("id") == job)
                        if "created" in response:
                            require(response.get("created") == created)
                        if response.get("status") in (
                            "completed",
                            "cancelled",
                            "failed",
                        ):
                            cancel_confirmed = True
                            pending = response
                            continue
                        if (
                            response.get("status") in ("queued", "generating")
                            or response.get("cancel_requested") is True
                        ):
                            cancel_confirmed = True
                    # 409 returns {} so the next GET re-reads the actual state.
                    continue
            except EngineError as exc:
                if (
                    exc.code in ("network", "unavailableEngine")
                    and failures < 3
                    and time.time() < deadline
                ):
                    failures += 1
                else:
                    exc.uncertain = exc.code not in ("engine", "invalidImage")
                    raise
            run.stop.wait(self.interval)
        raise Suspended


def progress_detail(status, info):
    phase, ratio = progress(status, info)
    if not isinstance(info, dict) or phase != "sampling":
        return phase, ratio, None, None, None
    done, total = info.get("completed"), info.get("total")
    if not (
        type(done) is int and type(total) is int and 0 <= done <= total and total > 0
    ):
        return phase, ratio, None, None, None
    rate = info.get("rate")
    eta_s = None
    remaining = total - done
    if remaining <= 0:
        eta_s = 0.0
    elif isinstance(rate, (int, float)) and rate > 0:
        eta_s = remaining / float(rate)
    else:
        stage_ms = info.get("stage_elapsed_ms")
        if isinstance(stage_ms, (int, float)) and stage_ms > 0 and done > 0:
            eta_s = (float(stage_ms) / 1000.0) * (remaining / done)
    return phase, ratio, done, total, eta_s


def progress(status, info):
    if status == "queued":
        return "queued", -1
    if not isinstance(info, dict):
        return "generating", -1
    stage = info.get("stage")
    if stage == "waiting":
        return "waiting", -1
    if stage in ("preparing", "loading", "loading_model"):
        return "preparing", -1
    if stage in ("vae_decode", "encoding"):
        return "encoding", -1
    if stage == "sampling":
        done, total = info.get("completed"), info.get("total")
        if (
            type(done) is int
            and type(total) is int
            and 0 <= done <= total
            and total > 0
        ):
            return "sampling", done * 100 // total
    return "generating", -1
