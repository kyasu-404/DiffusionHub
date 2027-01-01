"""Execution forecasts. Never learn from benchmarks, mock jobs or recovery."""

import hashlib
import json
from statistics import median


def signature(engine, snap):
    if (
        engine.mode != "managed"
        or not snap.settings
        or not getattr(engine, "build_digest", None)
    ):
        return None
    data = snap.model_dump(exclude={"prompt", "seed", "palette", "target"})
    data["components"] = sorted(snap.components)
    data["settings"].pop("negative_prompt")
    data["runtime"] = [
        engine.build_name,
        engine.build_digest,
        engine.backend,
        engine.residency,
        engine.disable_f16,
        *[
            getattr(engine, name, None)
            for name in ("threads", "max_ram", "max_vram", "vae_tiling", "extra_args")
        ],
    ]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def forecast(store, key, steps):
    if not key or not steps:
        return None
    rows = []
    with store.connect() as db:
        for (raw,) in db.execute("""SELECT timings FROM jobs WHERE status='done'
          AND timings IS NOT NULL ORDER BY rowid DESC LIMIT 1000"""):
            try:
                t = json.loads(raw)
            except ValueError:
                continue
            if (
                not isinstance(t, dict)
                or t.get("cost_key") != key
                or t.get("source") not in ("engine", "polled")
            ):
                continue
            if (
                t.get("steps_completed") != steps
                or t.get("steps_total") != steps
                or t.get("passes") != 1
            ):
                continue
            costs = [
                t.get(k)
                for k in ("execution_ms", "sampling_ms", "decoding_ms", "saving_ms")
            ]
            if not all(type(v) is int and v >= 0 for v in costs) or min(costs[:3]) == 0:
                continue
            rows.append(costs)
            if len(rows) == 15:
                break
    if len(rows) >= 3:
        return [median(col) / 1000 for col in zip(*rows, strict=True)]
    return None


def deadlines(live, stage, start, step, total, phase_eta, now, sample_pass):
    # Step ETAs describe all work since the last completed step, even
    # when intermediate polls report nested weight loading.
    anchor = start
    if stage == "sampling":
        same = (live.get("_stage"), live.get("step"), live.get("pass")) == (
            stage,
            step,
            sample_pass,
        )
        anchor = live.get("_anchor", now) if same else now
    end = anchor + phase_eta if phase_eta else None
    ready = None
    costs = live.get("_costs")
    if costs:
        duration, sampling, decode, save = costs
        if stage == "sampling" and total and sample_pass in (None, 1):
            remaining = total - (step or 0)
            end = end or anchor + sampling * remaining / total
            ready = max(now, end) + decode + save
        elif stage == "decoding":
            end = start + decode
            ready = end + save
        elif stage == "saving":
            end = ready = start + save
        elif stage in ("submitting", "loading", "preparing", "prompt", "waiting"):
            ready = live["startedAt"] + duration
    return {"_anchor": anchor, "stageEndsAt": end, "readyAt": ready}
