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
        if (request.keep_latent or request.decode_from) and self.mode != "managed":
            raise EngineError("latentUnsupported")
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
        if request.keep_latent or request.decode_from:
            from .latent_graph import graph

            job, created = self.client.submit(graph(self, run), dgl=True)
        else:
            job, created = self.client.submit(body)
        run.accepted(job, created, deadline)
        return self.poll(run, job, created, deadline)

    def poll(self, run, job, created, deadline):
        cancel_confirmed = False
        cancel_attempts = 0
        max_cancel_attempts = 5
        pending = None
        failures = 0
        tracker = ProgressTracker()
        while not run.stop.is_set():
            try:
                reply = pending if pending is not None else self.client.job(job)
                pending = None
                dgl = run.request.keep_latent or run.request.decode_from
                require(
                    reply.get("kind") == ("dgl" if dgl else "img_gen")
                    and reply.get("id") == job
                    and reply.get("created") == created
                )
                status = reply.get("status")
                if status == "completed":
                    if dgl:
                        media = reply.get("result", {}).get("media", [])
                        require(
                            len(media) == 1 and media[0].get("mime_type") == "image/png"
                        )
                        reply = {
                            **reply,
                            "result": {
                                "output_format": "png",
                                "images": [
                                    {"index": 0, "b64_json": media[0].get("b64_json")}
                                ],
                            },
                        }
                    data = png(reply.get("result"))
                    obs = observations(reply)
                    timings = tracker.finalize(
                        reply.get("progress"), engine_ms=obs.get("engine_ms")
                    )
                    if timings:
                        obs["timings"] = timings
                    run.observed.update(obs)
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
                update = tracker.observe(status, reply.get("progress"))
                run.progress(
                    update["ratio"],
                    update["phase"],
                    step=update["step"],
                    total_steps=update["total_steps"],
                    eta_s=update["eta_s"],
                    substage=update["substage"],
                    sample_pass=update["pass"],
                    detail_completed=update["detail_completed"],
                    detail_total=update["detail_total"],
                    detail_unit=update["detail_unit"],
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


def _valid_pair(done, total) -> bool:
    return type(done) is int and type(total) is int and 0 <= done <= total and total > 0


def _raw_to_phase(status: str, info) -> tuple[str, int]:
    if status == "queued":
        return "queued", -1
    if not isinstance(info, dict):
        return "generating", -1
    stage = info.get("stage")
    if stage == "waiting":
        return "waiting", -1
    if stage == "downloading":
        return "downloading", -1
    if stage in ("loading", "loading_model"):
        return "loading", -1
    if stage in ("preparing", "executing"):
        return "preparing", -1
    if stage in ("prompt", "prompt_encoding", "conditioning"):
        return "prompt", -1
    if stage in ("vae_decode", "tiling", "decoding", "vae_encode", "audio_decode"):
        done, total = info.get("completed"), info.get("total")
        if info.get("unit") == "tiles" and _valid_pair(done, total):
            return "decoding", done * 100 // total
        return "decoding", -1
    if stage in ("encoding", "saving"):
        return "saving", -1
    if stage == "sampling":
        done, total = info.get("completed"), info.get("total")
        if _valid_pair(done, total):
            return "sampling", done * 100 // total
        return "sampling", -1
    return "generating", -1


class ProgressTracker:
    """Stateful per-job progress & non-overlapping timing tracker.

    Preserves reliable sampling progress across nested service events
    (e.g. `sampling -> preparing -> sampling` or `sampling -> loading -> sampling`)
    for both patched and unmodified sd-server builds, avoids fabricated ETA or
    percentage guesses, and aggregates non-overlapping phase timings.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._sampling_active = False
        self._sampling_pass: int | None = None
        self._last_step: int | None = None
        self._last_total_steps: int | None = None
        self._sampling_start_mono: float | None = None
        self._step_points: list[tuple[int, float]] = []
        self._current_bucket: str | None = None
        self._bucket_since: float | None = None
        self._nested_bucket: str | None = None
        self._bucket_ms: dict[str, float] = {}
        self._nested_ms: dict[str, float] = {}
        self._seen_buckets: set[str] = set()
        self._last_engine_timings: dict | None = None

    @staticmethod
    def _bucket_for_phase(phase: str) -> str:
        return {
            "queued": "engine_queue_ms",
            "waiting": "engine_queue_ms",
            "preparing": "preparing_ms",
            "loading": "loading_ms",
            "prompt": "prompt_ms",
            "sampling": "sampling_ms",
            "decoding": "decoding_ms",
            "saving": "saving_ms",
        }.get(phase, "other_ms")

    def _accumulate(self, now: float, next_bucket: str, nested_key: str | None = None):
        if self._current_bucket is not None and self._bucket_since is not None:
            dt_ms = max(0.0, (now - self._bucket_since) * 1000.0)
            self._bucket_ms[self._current_bucket] = (
                self._bucket_ms.get(self._current_bucket, 0.0) + dt_ms
            )
            if self._nested_bucket is not None:
                self._nested_ms[self._nested_bucket] = (
                    self._nested_ms.get(self._nested_bucket, 0.0) + dt_ms
                )
        self._current_bucket = next_bucket
        self._nested_bucket = nested_key
        self._bucket_since = now
        self._seen_buckets.add(next_bucket)

    def _compute_eta(
        self, info: dict | None, done: int | None, total: int | None
    ) -> float | None:
        if done is None or total is None or total <= 0:
            return None
        remaining = total - done
        if remaining <= 0:
            return 0.0
        # 1. Exact per-step durations from patched engine (highest fidelity)
        if isinstance(info, dict):
            timings = info.get("timings")
            if isinstance(timings, dict):
                step_ms = timings.get("step_ms")
                if isinstance(step_ms, list):
                    valid_ms = [
                        float(x)
                        for x in step_ms
                        if isinstance(x, (int, float)) and x > 0
                    ]
                    if valid_ms:
                        avg_s = (sum(valid_ms) / len(valid_ms)) / 1000.0
                        return round(remaining * avg_s, 1)
            # Engine-reported rate is only valid for steps (never bytes/s).
            rate = info.get("rate")
            if (
                info.get("unit") == "steps"
                and isinstance(rate, (int, float))
                and rate > 0
            ):
                return round(remaining / float(rate), 1)
        # 2. Observed step timestamps within THIS sampling pass (never total job time)
        if len(self._step_points) >= 2:
            first_step, first_t = self._step_points[0]
            last_step, last_t = self._step_points[-1]
            delta_steps = last_step - first_step
            delta_t = last_t - first_t
            if delta_steps > 0 and delta_t >= 0.05:
                return round(remaining * (delta_t / delta_steps), 1)
        # 3. Single step completed with known stage_elapsed_ms on unmodified server
        if (
            isinstance(info, dict)
            and info.get("stage") == "sampling"
            and done > 0
            and self._sampling_start_mono is not None
        ):
            stage_ms = info.get("stage_elapsed_ms")
            if isinstance(stage_ms, (int, float)) and stage_ms > 0:
                return round((float(stage_ms) / 1000.0) * (remaining / done), 1)
        return None

    def observe(self, status: str, info) -> dict:
        now = self._clock()
        if isinstance(info, dict) and isinstance(info.get("timings"), dict):
            self._last_engine_timings = dict(info["timings"])

        raw_phase, raw_ratio = _raw_to_phase(status, info)
        raw_stage = info.get("stage") if isinstance(info, dict) else None
        raw_detail = (
            str(info.get("detail"))
            if isinstance(info, dict) and info.get("detail")
            else None
        )
        raw_pass = (
            info.get("pass")
            if isinstance(info, dict) and type(info.get("pass")) is int
            else None
        )
        done = info.get("completed") if isinstance(info, dict) else None
        total = info.get("total") if isinstance(info, dict) else None
        unit = info.get("unit") if isinstance(info, dict) else None

        substage: str | None = None
        detail_completed: int | None = None
        detail_total: int | None = None
        detail_unit: str | None = None

        if raw_phase == "sampling":
            # Detect new sampling pass (e.g. hires pass 2) and reset per-pass step history
            if (
                raw_pass is not None
                and raw_pass > 0
                and self._sampling_pass is not None
                and raw_pass != self._sampling_pass
            ):
                self._step_points.clear()
                self._sampling_start_mono = None
                self._last_step = None
                self._last_total_steps = None
            if raw_pass is not None and raw_pass > 0:
                self._sampling_pass = raw_pass
            elif self._sampling_pass is None:
                self._sampling_pass = 1

            if _valid_pair(done, total):
                if (
                    self._last_step is not None
                    and done < self._last_step
                    and (raw_pass is None or raw_pass == self._sampling_pass)
                ):
                    # Monotonic safeguard inside the same pass
                    done = self._last_step
                self._last_step = done
                self._last_total_steps = total
                if self._sampling_start_mono is None and done == 0:
                    self._sampling_start_mono = now
                if not self._step_points or self._step_points[-1][0] != done:
                    self._step_points.append((done, now))
                self._sampling_active = done < total
                ratio = done * 100 // total if done > 0 else 0
            else:
                self._sampling_active = True
                ratio = (
                    self._last_step * 100 // self._last_total_steps
                    if self._last_step is not None
                    and self._last_total_steps
                    and self._last_step > 0
                    else -1
                )

            if raw_detail in ("preparing", "loading"):
                substage = raw_detail
            self._accumulate(
                now,
                "sampling_ms",
                nested_key=f"nested_{substage}_ms" if substage else None,
            )
            eta_s = self._compute_eta(info, self._last_step, self._last_total_steps)
            return {
                "phase": "sampling",
                "ratio": ratio,
                "step": self._last_step,
                "total_steps": self._last_total_steps,
                "eta_s": eta_s,
                "substage": substage,
                "pass": self._sampling_pass,
                "detail_completed": None,
                "detail_total": None,
                "detail_unit": None,
            }

        # Nested service events (`preparing` / `loading`) during active sampling MUST NOT
        # overwrite the sampling phase or drop the last trustworthy step count.
        if (
            self._sampling_active
            and raw_phase in ("preparing", "loading")
            and (
                self._last_step is None
                or self._last_total_steps is None
                or self._last_step < self._last_total_steps
            )
        ):
            substage = raw_phase
            nested_key = (
                "nested_loading_ms" if raw_phase == "loading" else "nested_preparing_ms"
            )
            self._accumulate(now, "sampling_ms", nested_key=nested_key)
            ratio = (
                self._last_step * 100 // self._last_total_steps
                if self._last_step is not None
                and self._last_total_steps
                and self._last_step > 0
                else (0 if self._last_step == 0 and self._last_total_steps else -1)
            )
            eta_s = self._compute_eta(None, self._last_step, self._last_total_steps)
            return {
                "phase": "sampling",
                "ratio": ratio,
                "step": self._last_step,
                "total_steps": self._last_total_steps,
                "eta_s": eta_s,
                "substage": substage,
                "pass": self._sampling_pass,
                "detail_completed": None,
                "detail_total": None,
                "detail_unit": None,
            }

        # Post-sampling or non-sampling transition closes active sampling state
        if raw_phase in ("decoding", "saving", "prompt", "queued", "waiting") or (
            raw_phase in ("preparing", "loading")
            and self._last_step is not None
            and self._last_total_steps is not None
            and self._last_step >= self._last_total_steps
        ):
            self._sampling_active = False

        if raw_phase == "decoding" and unit == "tiles" and _valid_pair(done, total):
            detail_completed = done
            detail_total = total
            detail_unit = "tiles"
        elif (
            raw_phase == "loading"
            and unit in ("tensors", "bytes")
            and _valid_pair(done, total)
        ):
            detail_completed = done
            detail_total = total
            detail_unit = str(unit)
        elif raw_stage == "tiling" and _valid_pair(done, total):
            detail_completed = done
            detail_total = total
            detail_unit = "tiles"

        self._accumulate(now, self._bucket_for_phase(raw_phase))
        return {
            "phase": raw_phase,
            "ratio": raw_ratio,
            "step": None,
            "total_steps": None,
            "eta_s": None,
            "substage": None,
            "pass": raw_pass if (raw_pass and raw_pass > 0) else None,
            "detail_completed": detail_completed,
            "detail_total": detail_total,
            "detail_unit": detail_unit,
        }

    def finalize(self, final_progress=None, *, engine_ms: int | None = None) -> dict:
        now = self._clock()
        if self._current_bucket is not None and self._bucket_since is not None:
            dt_ms = max(0.0, (now - self._bucket_since) * 1000.0)
            self._bucket_ms[self._current_bucket] = (
                self._bucket_ms.get(self._current_bucket, 0.0) + dt_ms
            )
            if self._nested_bucket is not None:
                self._nested_ms[self._nested_bucket] = (
                    self._nested_ms.get(self._nested_bucket, 0.0) + dt_ms
                )
            self._bucket_since = now

        eng_t = (
            final_progress.get("timings")
            if isinstance(final_progress, dict)
            and isinstance(final_progress.get("timings"), dict)
            else self._last_engine_timings
        )
        if isinstance(eng_t, dict):

            def _opt_int(key: str) -> int | None:
                v = eng_t.get(key)
                return (
                    round(float(v)) if isinstance(v, (int, float)) and v >= 0 else None
                )

            step_list = eng_t.get("step_ms")
            valid_steps = (
                [float(x) for x in step_list if isinstance(x, (int, float)) and x > 0]
                if isinstance(step_list, list)
                else []
            )
            return {
                "source": "engine",
                "engine_queue_ms": _opt_int("waiting_ms"),
                "preparing_ms": _opt_int("preparing_ms"),
                "loading_ms": _opt_int("loading_ms"),
                "prompt_ms": _opt_int("prompt_ms"),
                "sampling_ms": _opt_int("sampling_ms"),
                "decoding_ms": _opt_int("decoding_ms"),
                "saving_ms": _opt_int("encoding_ms"),
                "nested_loading_ms": _opt_int("nested_loading_ms"),
                "nested_preparing_ms": _opt_int("nested_preparing_ms"),
                "steps_completed": _opt_int("sampling_completed") or self._last_step,
                "steps_total": _opt_int("sampling_total") or self._last_total_steps,
                "passes": _opt_int("sampling_pass") or self._sampling_pass,
                "step_avg_ms": round(sum(valid_steps) / len(valid_steps), 1)
                if valid_steps
                else None,
            }

        # Fallback for unmodified external sd-server: report only observed buckets;
        # leave unmeasured stages explicitly None.
        def _polled(key: str) -> int | None:
            if key not in self._seen_buckets:
                return None
            return round(self._bucket_ms.get(key, 0.0))

        step_avg = None
        if len(self._step_points) >= 2:
            ds = self._step_points[-1][0] - self._step_points[0][0]
            dt = self._step_points[-1][1] - self._step_points[0][1]
            if ds > 0 and dt > 0:
                step_avg = round((dt * 1000.0) / ds, 1)

        out = {
            "source": "polled",
            "engine_queue_ms": _polled("engine_queue_ms"),
            "preparing_ms": _polled("preparing_ms"),
            "loading_ms": _polled("loading_ms"),
            "prompt_ms": _polled("prompt_ms"),
            "sampling_ms": _polled("sampling_ms"),
            "decoding_ms": _polled("decoding_ms"),
            "saving_ms": _polled("saving_ms"),
            "nested_loading_ms": round(self._nested_ms["nested_loading_ms"])
            if "nested_loading_ms" in self._nested_ms
            else None,
            "nested_preparing_ms": round(self._nested_ms["nested_preparing_ms"])
            if "nested_preparing_ms" in self._nested_ms
            else None,
            "steps_completed": self._last_step,
            "steps_total": self._last_total_steps,
            "passes": self._sampling_pass,
            "step_avg_ms": step_avg,
        }
        return out


def progress_detail(status, info):
    phase, ratio = progress(status, info)
    if not isinstance(info, dict) or phase != "sampling":
        return phase, ratio, None, None, None
    done, total = info.get("completed"), info.get("total")
    if not _valid_pair(done, total):
        return phase, ratio, None, None, None
    rate = info.get("rate")
    eta_s = None
    remaining = total - done
    if remaining <= 0:
        eta_s = 0.0
    elif info.get("unit") == "steps" and isinstance(rate, (int, float)) and rate > 0:
        eta_s = remaining / float(rate)
    else:
        stage_ms = info.get("stage_elapsed_ms")
        if isinstance(stage_ms, (int, float)) and stage_ms > 0 and done > 0:
            eta_s = (float(stage_ms) / 1000.0) * (remaining / done)
    return phase, ratio, done, total, eta_s


def progress(status, info):
    return _raw_to_phase(status, info)
