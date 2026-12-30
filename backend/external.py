"""Owner-managed sd-server. No lifecycle operations or implicit current model."""

import hashlib
import os
import time

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .engine import PROFILES, Cancelled, Execution, Snapshot, Suspended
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
    # Reject implicit file selections inherited from mutable user recipes.
    if any(v and k not in models for k, v in recipe.get("models", {}).items()):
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
            limits = caps.get("limits", {})
            require(
                limits.get("max_generation_pixels", 1024**2) >= 1024**2
                and all(
                    limits.get("max_" + side, 1024)
                    >= 1024
                    >= limits.get("min_" + side, 0)
                    for side in ("width", "height")
                )
            )
            recipes = {r["id"]: r for r in self.client.recipes()["recipes"]}
            files = {f["id"]: f["category"] for f in self.client.model_files()["files"]}
            errors = {}
            for name, profile in profiles.items():
                problem = check_profile(profile, recipes, files, caps)
                if profile.lora and features.get("lora") is False:
                    problem = "missingLora"
                if problem:
                    errors[name] = problem
            return cancel, errors
        except (TypeError, KeyError, AttributeError):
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
        cancel, errors = self.discover({request.profile: profile})
        if errors:
            raise EngineError(errors[request.profile])
        run.progress(-1, "submitting", cancel)
        if run.cancelled():
            raise Cancelled
        body = {
            "model": {"recipe": profile.recipe, "models": profile.models},
            "prompt": request.prompt,
            "seed": request.seed,
            "width": request.size[0],
            "height": request.size[1],
            "batch_count": 1,
            "sample_params": {"sample_steps": request.steps},
            "output_format": "png",
            "preview": "none",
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
        deadline = time.time() + self.duration
        job, created = self.client.submit(body)
        run.accepted(job, created, deadline)
        return self.poll(run, job, created, deadline)

    def poll(self, run, job, created, deadline):
        sent = False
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
                    return png(reply.get("result"))
                if status == "failed":
                    raise EngineError("engine")
                if status == "cancelled":
                    raise Cancelled
                require(status in ("queued", "generating"))
                if time.time() >= deadline:
                    raise EngineError("jobTimeout")
                phase, ratio = progress(status, reply.get("progress"))
                run.progress(ratio, phase)
                if run.cancelled() and not sent:
                    sent = True
                    # A terminal reply may already contain the only copy before TTL.
                    response = self.client.cancel(job)
                    if response.get("status") in ("completed", "cancelled", "failed"):
                        pending = response
                    continue
                failures = 0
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
