"""Regression tests for progress tracking, timing breakdown, dynamic SDXL (WAI v17), and expanded benchmarks."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from tests.local import local_client

from . import benchmark, components, external, main, profiles
from .engine import PROFILES
from .store import Store
from .test_api import post, wait
from .test_external import JOB, PARAMS, server, until  # noqa: F401


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr: dict[str, object] = {}
    if metadata:
        hdr["__metadata__"] = metadata
    for name, (dtype, shape) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 32)


def _write_gguf(path: Path, kv: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv)))
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)) + kb)
        if isinstance(v, int):
            buf.extend(struct.pack("<II", 4, v))
        elif isinstance(v, str):
            vb = v.encode("utf-8")
            buf.extend(struct.pack("<IQ", 8, len(vb)) + vb)
    path.write_bytes(bytes(buf) + b"\x00" * 32)


class _FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# --- 1. ProgressTracker regressions ---


def test_sampling_preparing_sampling_preserves_phase_and_step():
    """Regression: sampling -> preparing -> sampling and sampling -> loading -> sampling
    must never revert user-facing phase to preparing or erase the last trustworthy step."""
    clock = _FakeClock()
    tracker = external.ProgressTracker(clock=clock)

    u0 = tracker.observe("generating", {"stage": "preparing"})
    assert u0["phase"] == "preparing"
    assert u0["step"] is None
    assert u0["eta_s"] is None

    clock.advance(2.0)
    u1 = tracker.observe(
        "generating",
        {"stage": "loading", "completed": 50, "total": 100, "unit": "tensors"},
    )
    assert u1["phase"] == "loading"
    assert u1["detail_completed"] == 50
    assert u1["detail_total"] == 100
    assert u1["detail_unit"] == "tensors"

    clock.advance(1.5)
    u2 = tracker.observe(
        "generating",
        {"stage": "sampling", "pass": 1, "completed": 1, "total": 4, "unit": "steps"},
    )
    assert u2["phase"] == "sampling"
    assert u2["step"] == 1
    assert u2["total_steps"] == 4
    assert u2["ratio"] == 25

    # Service event inside active sampling MUST NOT overwrite sampling or drop step=1!
    clock.advance(10.0)
    u3 = tracker.observe("generating", {"stage": "preparing", "pass": 1})
    assert u3["phase"] == "sampling"
    assert u3["step"] == 1
    assert u3["total_steps"] == 4
    assert u3["substage"] == "preparing"
    assert u3["ratio"] == 25

    # Weight streaming (`loading`) inside active sampling MUST NOT revert to preparing/loading!
    clock.advance(5.0)
    u4 = tracker.observe(
        "generating",
        {"stage": "loading", "completed": 5, "total": 10, "unit": "tensors", "pass": 1},
    )
    assert u4["phase"] == "sampling"
    assert u4["step"] == 1
    assert u4["total_steps"] == 4
    assert u4["substage"] == "loading"

    # Next sampling step arrives cleanly and yields an accurate ETA from step timestamps
    clock.advance(5.0)
    u5 = tracker.observe(
        "generating",
        {"stage": "sampling", "pass": 1, "completed": 2, "total": 4, "unit": "steps"},
    )
    assert u5["phase"] == "sampling"
    assert u5["step"] == 2
    assert u5["total_steps"] == 4
    assert u5["ratio"] == 50
    assert u5["eta_s"] == pytest.approx(40.0, abs=0.2)

    # Tiling during VAE decode maps to decoding with tile progress (not generating!)
    clock.advance(20.0)
    u6 = tracker.observe(
        "generating",
        {"stage": "sampling", "pass": 1, "completed": 4, "total": 4, "unit": "steps"},
    )
    assert u6["step"] == 4
    assert u6["eta_s"] == 0.0

    clock.advance(1.0)
    u7 = tracker.observe(
        "generating",
        {"stage": "tiling", "completed": 10, "total": 49, "unit": "tiles", "pass": 1},
    )
    assert u7["phase"] == "decoding"
    assert u7["detail_completed"] == 10
    assert u7["detail_total"] == 49
    assert u7["detail_unit"] == "tiles"
    assert u7["step"] is None
    assert u7["eta_s"] is None

    clock.advance(15.0)
    u8 = tracker.observe(
        "generating", {"stage": "encoding", "completed": 0, "total": 1}
    )
    assert u8["phase"] == "saving"

    clock.advance(0.3)
    timings = tracker.finalize()
    assert timings["source"] == "polled"
    assert timings["preparing_ms"] == 2000
    assert timings["loading_ms"] == 1500
    assert timings["prompt_ms"] is None  # Explicitly unmeasured on unmodified server
    assert timings["sampling_ms"] == 41000
    assert timings["decoding_ms"] == 15000
    assert timings["saving_ms"] == 300
    # Nested preparing/loading tracked separately, NEVER double-counted into total
    assert timings["nested_preparing_ms"] == 5000
    assert timings["nested_loading_ms"] == 5000


def test_missing_intermediate_first_step_event_and_honest_eta():
    """Regression: when step 1 is missed between polls:
    - Case A: sampling(0/4) -> preparing -> sampling(2/4) computes ETA from step 0..2 duration.
    - Case B: preparing -> sampling(2/4) (step 0 and 1 both missed) shows step 2/4 with NO bogus ETA until step 3."""
    # Case A: step 0 seen, step 1 missed, step 2 seen after 30s -> 15s/step -> 30s ETA
    clock_a = _FakeClock()
    ta = external.ProgressTracker(clock=clock_a)
    ta.observe(
        "generating", {"stage": "sampling", "pass": 1, "completed": 0, "total": 4}
    )
    clock_a.advance(15.0)
    mid = ta.observe("generating", {"stage": "preparing", "pass": 1})
    assert mid["phase"] == "sampling"
    assert mid["step"] == 0
    assert mid["eta_s"] is None
    clock_a.advance(15.0)
    s2 = ta.observe(
        "generating", {"stage": "sampling", "pass": 1, "completed": 2, "total": 4}
    )
    assert s2["step"] == 2
    assert s2["ratio"] == 50
    assert s2["eta_s"] == pytest.approx(30.0, abs=0.2)

    # Case B: both step 0 and step 1 missed -> first sampling observation is 2/4 -> NO fabricated ETA!
    clock_b = _FakeClock()
    tb = external.ProgressTracker(clock=clock_b)
    tb.observe("generating", {"stage": "preparing"})
    clock_b.advance(50.0)
    first_seen = tb.observe(
        "generating", {"stage": "sampling", "pass": 1, "completed": 2, "total": 4}
    )
    assert first_seen["phase"] == "sampling"
    assert first_seen["step"] == 2
    assert first_seen["total_steps"] == 4
    assert first_seen["eta_s"] is None  # Must NOT extrapolate from preparing time!

    clock_b.advance(12.0)
    s3 = tb.observe(
        "generating", {"stage": "sampling", "pass": 1, "completed": 3, "total": 4}
    )
    assert s3["step"] == 3
    assert s3["eta_s"] == pytest.approx(12.0, abs=0.2)


def test_multipass_and_patched_engine_timings():
    """Repeated passes reset step history cleanly and engine timings take precedence."""
    clock = _FakeClock()
    tracker = external.ProgressTracker(clock=clock)

    tracker.observe(
        "generating",
        {
            "stage": "sampling",
            "pass": 1,
            "completed": 2,
            "total": 4,
            "unit": "steps",
            "timings": {"step_ms": [10000.0, 10000.0]},
        },
    )
    clock.advance(1.0)
    p2 = tracker.observe(
        "generating",
        {
            "stage": "sampling",
            "pass": 2,
            "completed": 1,
            "total": 2,
            "unit": "steps",
            "timings": {"step_ms": [6000.0]},
        },
    )
    assert p2["pass"] == 2
    assert p2["step"] == 1
    assert p2["total_steps"] == 2
    assert p2["eta_s"] == pytest.approx(6.0, abs=0.2)

    final_prog = {
        "stage": "encoding",
        "timings": {
            "waiting_ms": 12,
            "preparing_ms": 420,
            "loading_ms": 1850,
            "prompt_ms": 340,
            "sampling_ms": 42300,
            "decoding_ms": 39100,
            "encoding_ms": 210,
            "nested_loading_ms": 4100,
            "nested_preparing_ms": 80,
            "step_ms": [11000.0, 10400.0, 10500.0, 10400.0],
            "sampling_completed": 4,
            "sampling_total": 4,
            "sampling_pass": 2,
        },
    }
    res = tracker.finalize(final_prog)
    assert res["source"] == "engine"
    assert res["prompt_ms"] == 340
    assert res["sampling_ms"] == 42300
    assert res["decoding_ms"] == 39100
    assert res["loading_ms"] == 1850
    assert res["step_avg_ms"] == 10575.0
    assert res["passes"] == 2


def test_store_set_live_clears_stale_values_and_separates_jobs(tmp_path):
    store = Store(tmp_path / "live.sqlite3")
    store.migrate()
    store.set_live("job1", etaSec=45.0, step=2, totalSteps=4)
    assert store.get_live("job1")["etaSec"] == 45.0
    # Passing None MUST clear stale etaSec instead of keeping 45.0
    store.set_live("job1", etaSec=None, step=None)
    assert store.get_live("job1")["etaSec"] is None
    assert store.get_live("job1")["step"] is None
    store.clear_live("job1")
    assert store.get_live("job1") is None


def test_series_separates_queue_wait_from_execution_and_opens_legacy_gallery_records(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "series.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")

    with local_client(main.app) as c:
        ids = post(c, "series-2", prompt="Calm sea", profile="wai", count=2).json()[
            "ids"
        ]
        j1 = wait(c, ids[0], "done")
        j2 = wait(c, ids[1], "done")
        assert j1["timings"] is not None
        assert j2["timings"] is not None
        # Second job waited in queue while first job executed (~3.5s)
        assert j2["timings"]["queue_wait_ms"] >= 2000
        assert j2["timings"]["execution_ms"] == j2["durationMs"]
        assert j2["timings"]["total_ms"] >= j2["timings"]["execution_ms"] + 2000

        # Simulate an old gallery record without `timings` key in metadata -> must open cleanly
        store = main.app.state.store
        with store.connect(write=True) as db:
            row = db.execute(
                "SELECT metadata FROM gallery WHERE id=?", (ids[0],)
            ).fetchone()
            meta = json.loads(row["metadata"])
            meta.pop("timings", None)
            db.execute(
                "UPDATE gallery SET metadata=? WHERE id=?",
                (json.dumps(meta), ids[0]),
            )
            db.execute("UPDATE jobs SET timings=NULL WHERE id=?", (ids[0],))
        gal = c.get("/api/gallery?mode=mock").json()
        assert gal["total"] == 2
        by_id = {it["id"]: it for it in gal["items"]}
        assert by_id[ids[0]].get("timings") is None
        assert by_id[ids[1]]["timings"]["queue_wait_ms"] >= 2000


# --- 2. Dynamic SDXL (WAI v17 with built-in VAE) vs v8 split vs Janku vs Unknown arch ---


def test_dynamic_wai_v17_builtin_vae_preserves_v8_and_janku_and_rejects_unknown_as_sdxl(
    tmp_path,
):
    # Create split WAI v8, split Janku v5, monolithic WAI v17 checkpoint, TAESDXL, DMD2, Lightning, Qwen LoRA, mystery model
    wai_unet = tmp_path / "diffusion_models" / "wai" / "unet.safetensors"
    wai_cl = tmp_path / "text_encoders" / "wai" / "clip_l.safetensors"
    wai_cg = tmp_path / "text_encoders" / "wai" / "clip_g.safetensors"
    wai_vae = tmp_path / "vae" / "wai" / "vae.safetensors"
    janku_unet = tmp_path / "diffusion_models" / "janku" / "unet.safetensors"
    janku_cl = tmp_path / "text_encoders" / "janku" / "clip_l.safetensors"
    janku_cg = tmp_path / "text_encoders" / "janku" / "clip_g.safetensors"
    janku_vae = tmp_path / "vae" / "janku" / "vae.safetensors"
    wai17_ckpt = tmp_path / "checkpoints" / "WAI-Nsfw-Illustrious-17.safetensors"
    taesdxl = tmp_path / "vae_approx" / "taesdxl.safetensors"
    dmd2 = tmp_path / "loras" / "dmd2_sdxl_4step_lora_fp16.safetensors"
    lightning = tmp_path / "loras" / "sdxl_lightning_8step_lora.safetensors"
    qwen_lora = tmp_path / "loras" / "chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors"
    mystery = tmp_path / "diffusion_models" / "mystery_arch_v1.safetensors"

    for p in (wai_unet, janku_unet):
        _write_safetensors(p, {"add_embedding.linear_1.weight": ("F16", [1280, 2816])})
    for p in (wai_cl, janku_cl):
        _write_safetensors(
            p, {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 768])}
        )
    for p in (wai_cg, janku_cg):
        _write_safetensors(
            p, {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 1280])}
        )
    for p in (wai_vae, janku_vae):
        _write_safetensors(p, {"decoder.conv_in.weight": ("F16", [512, 4, 3, 3])})
    _write_safetensors(
        wai17_ckpt,
        {
            "model.diffusion_model.add_embedding.linear_1.weight": (
                "F16",
                [1280, 2816],
            ),
            "conditioner.embedders.0.weight": ("F16", [1, 1]),
            "first_stage_model.decoder.conv_in.weight": ("F16", [512, 4, 3, 3]),
        },
    )
    _write_safetensors(taesdxl, {"decoder.layers.0.weight": ("F32", [64, 4, 3, 3])})
    _write_safetensors(
        dmd2, {"lora_unet_down_blocks_0.lora_down.weight": ("F16", [64, 320])}
    )
    _write_safetensors(
        lightning, {"lora_unet_down_blocks_0.lora_down.weight": ("F16", [64, 320])}
    )
    _write_safetensors(
        qwen_lora,
        {
            "transformer.transformer_blocks.0.attn.to_k.lora.down.weight": (
                "F32",
                [64, 4096],
            )
        },
    )
    _write_safetensors(mystery, {"custom_unknown_layer.weight": ("F16", [64, 64])})

    file_entries = [
        {
            "id": "diffusion_models/wai/unet.safetensors",
            "category": "diffusion_models",
            "path": str(wai_unet),
        },
        {
            "id": "text_encoders/wai/clip_l.safetensors",
            "category": "text_encoders",
            "path": str(wai_cl),
        },
        {
            "id": "text_encoders/wai/clip_g.safetensors",
            "category": "text_encoders",
            "path": str(wai_cg),
        },
        {"id": "vae/wai/vae.safetensors", "category": "vae", "path": str(wai_vae)},
        {
            "id": "diffusion_models/janku/unet.safetensors",
            "category": "diffusion_models",
            "path": str(janku_unet),
        },
        {
            "id": "text_encoders/janku/clip_l.safetensors",
            "category": "text_encoders",
            "path": str(janku_cl),
        },
        {
            "id": "text_encoders/janku/clip_g.safetensors",
            "category": "text_encoders",
            "path": str(janku_cg),
        },
        {"id": "vae/janku/vae.safetensors", "category": "vae", "path": str(janku_vae)},
        {
            "id": "@5d5a3604216002f1/checkpoints/WAI-Nsfw-Illustrious-17.safetensors",
            "category": "checkpoints",
            "path": str(wai17_ckpt),
        },
        {
            "id": "@5d5a3604216002f1/vae_approx/taesdxl.safetensors",
            "category": "vae_approx",
            "path": str(taesdxl),
        },
        {
            "id": "@5d5a3604216002f1/loras/dmd2_sdxl_4step_lora_fp16.safetensors",
            "category": "loras",
            "path": str(dmd2),
        },
        {
            "id": "loras/sdxl_lightning_8step_lora.safetensors",
            "category": "loras",
            "path": str(lightning),
        },
        {
            "id": "loras/chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors",
            "category": "loras",
            "path": str(qwen_lora),
        },
        {
            "id": "diffusion_models/mystery_arch_v1.safetensors",
            "category": "diffusion_models",
            "path": str(mystery),
        },
    ]
    files = {e["id"]: e["category"] for e in file_entries}
    caps = {
        "samplers": ["euler", "euler_a", "lcm"],
        "schedulers": ["discrete", "sgm_uniform"],
        "loras": [
            {"path": "@484b2f2d239d4dab/dmd2_sdxl_4step_lora_fp16.safetensors"},
            {"path": "sdxl_lightning_8step_lora.safetensors"},
            {"path": "chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors"},
        ],
    }
    recipes = {
        "wai-sdxl-flex": {
            "id": "wai-sdxl-flex",
            "name": "WAI Illustrious v8.0",
            "source": "user",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                },
                {"id": "clip_l", "required": True, "categories": ["text_encoders"]},
                {"id": "clip_g", "required": True, "categories": ["text_encoders"]},
                {"id": "vae", "required": False, "categories": ["vae"]},
                {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
            ],
            "required_any": [["vae", "tae"]],
            "models": {
                "diffusion_model": "diffusion_models/wai/unet.safetensors",
                "clip_l": "text_encoders/wai/clip_l.safetensors",
                "clip_g": "text_encoders/wai/clip_g.safetensors",
            },
            "defaults": {"width": 1024, "height": 1024, "steps": 24, "cfg_scale": 5},
        },
        "janku-sdxl-flex": {
            "id": "janku-sdxl-flex",
            "name": "Janku v5",
            "source": "user",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                },
                {"id": "clip_l", "required": True, "categories": ["text_encoders"]},
                {"id": "clip_g", "required": True, "categories": ["text_encoders"]},
                {"id": "vae", "required": False, "categories": ["vae"]},
                {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
            ],
            "required_any": [["vae", "tae"]],
            "models": {
                "diffusion_model": "diffusion_models/janku/unet.safetensors",
                "clip_l": "text_encoders/janku/clip_l.safetensors",
                "clip_g": "text_encoders/janku/clip_g.safetensors",
            },
            "defaults": {"width": 1024, "height": 1024, "steps": 24, "cfg_scale": 5},
        },
        "wai-illustrious-v17": {
            "id": "wai-illustrious-v17",
            "name": "WAI Illustrious v17.0",
            "source": "user",
            "size_multiple": 64,
            "slots": [
                {"id": "model", "required": True, "categories": ["checkpoints"]},
                {"id": "vae", "required": False, "categories": ["vae"]},
                {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
            ],
            "models": {
                "model": "@5d5a3604216002f1/checkpoints/WAI-Nsfw-Illustrious-17.safetensors",
            },
            "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 5},
            "effective_features": {"lora": True, "vae_tiling": True, "clip_skip": True},
        },
        "mystery-custom": {
            "id": "mystery-custom",
            "name": "Mystery Custom Model",
            "source": "user",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                },
            ],
            "models": {
                "diffusion_model": "diffusion_models/mystery_arch_v1.safetensors",
            },
            "defaults": {"width": 512, "height": 512, "steps": 12, "cfg_scale": 4},
        },
    }

    wai_v8 = profiles.template(
        "wai",
        PROFILES["wai"][0],
        recipes["wai-sdxl-flex"],
        files,
        caps,
        {},
        file_entries=file_entries,
        all_recipes=recipes,
        trusted_roots=(tmp_path.resolve(),),
    )
    janku_v5 = profiles.template(
        "janku",
        PROFILES["janku"][0],
        recipes["janku-sdxl-flex"],
        files,
        caps,
        {},
        file_entries=file_entries,
        all_recipes=recipes,
        trusted_roots=(tmp_path.resolve(),),
    )
    infos = {
        e["id"]: components.inspect_component(
            e["id"], e["category"], raw_entry=e, trusted_roots=(tmp_path.resolve(),)
        )
        for e in file_entries
    }
    # Legacy hidden alias "dmd2" auto-picking the checkpoint must NOT shadow explicit user recipe wai-illustrious-v17
    legacy_dmd2 = {
        "recipe": "sdxl-checkpoint",
        "initial": {
            "components": {
                "model": "@5d5a3604216002f1/checkpoints/WAI-Nsfw-Illustrious-17.safetensors"
            }
        },
    }
    extras = components.discover_extra_recipes(
        {"wai": wai_v8, "janku": janku_v5, "dmd2": legacy_dmd2}, recipes, infos
    )
    extra_map = {pid: (name, r) for pid, name, r in extras}
    assert "recipe_wai-illustrious-v17" in extra_map
    assert "recipe_mystery-custom" in extra_map

    # WAI v17 monolithic checkpoint: built-in VAE, NO external vae/clip override, SDXL accelerators + TAESDXL!
    v17_name, v17_recipe = extra_map["recipe_wai-illustrious-v17"]
    v17_tpl = profiles.template(
        "recipe_wai-illustrious-v17",
        v17_name,
        v17_recipe,
        files,
        caps,
        {},
        file_entries=file_entries,
        all_recipes=recipes,
        trusted_roots=(tmp_path.resolve(),),
    )
    assert v17_tpl["architecture"] == "sdxl"
    assert v17_tpl["decoder"]["builtinVae"] is True
    assert v17_tpl["decoder"]["autoSlot"] == "builtin"
    assert (
        v17_tpl["decoder"]["tae"] == "@5d5a3604216002f1/vae_approx/taesdxl.safetensors"
    )
    assert v17_tpl["initial"]["components"] == {
        "model": "@5d5a3604216002f1/checkpoints/WAI-Nsfw-Illustrious-17.safetensors"
    }
    assert "vae" not in v17_tpl["initial"]["components"]
    assert "clip_l" not in v17_tpl["initial"]["components"]
    assert (
        v17_tpl["accelerators"]["dmd2"]
        == "@484b2f2d239d4dab/dmd2_sdxl_4step_lora_fp16.safetensors"
    )
    assert (
        v17_tpl["accelerators"]["lightning"] == "sdxl_lightning_8step_lora.safetensors"
    )
    assert "chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors" not in v17_tpl["loras"]

    # Split WAI v8 and Janku v5 remain intact with their own split components (no builtinVae)
    assert wai_v8["decoder"]["builtinVae"] is False
    assert (
        wai_v8["initial"]["components"]["diffusion_model"]
        == "diffusion_models/wai/unet.safetensors"
    )
    assert janku_v5["decoder"]["builtinVae"] is False
    assert (
        janku_v5["initial"]["components"]["diffusion_model"]
        == "diffusion_models/janku/unet.safetensors"
    )

    # Unknown architecture MUST NOT be treated as SDXL and MUST NOT expose SDXL accelerators!
    mys_name, mys_recipe = extra_map["recipe_mystery-custom"]
    mys_tpl = profiles.template(
        "recipe_mystery-custom",
        mys_name,
        mys_recipe,
        files,
        caps,
        {},
        file_entries=file_entries,
        all_recipes=recipes,
        trusted_roots=(tmp_path.resolve(),),
    )
    assert mys_tpl["architecture"] == "unknown"
    assert mys_tpl["accelerators"] == {}


# --- 3. Expanded benchmark.py coverage (Z-Image, single-file SDXL, execution_path separation) ---


def test_benchmark_zimage_and_single_file_sdxl_cli_args(tmp_path):
    z_diff = tmp_path / "diffusion_models" / "z_image_nsfw_v2-Q8_0.gguf"
    z_llm = tmp_path / "text_encoders" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    z_vae = tmp_path / "vae" / "flux-ae.safetensors"
    ckpt = tmp_path / "checkpoints" / "WAI-Nsfw-Illustrious-17.safetensors"
    taesdxl = tmp_path / "vae_approx" / "taesdxl.safetensors"
    _write_gguf(z_diff, {"general.architecture": "lumina2", "general.file_type": 7})
    _write_gguf(
        z_llm,
        {
            "general.architecture": "qwen3",
            "general.size_label": "4B",
            "qwen3.embedding_length": 2560,
        },
    )
    _write_safetensors(
        z_vae,
        {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3])},
        metadata={"modelspec.architecture": "Flux.1-AE"},
    )
    _write_safetensors(
        ckpt,
        {
            "model.diffusion_model.add_embedding.linear_1.weight": (
                "F16",
                [1280, 2816],
            ),
            "conditioner.embedders.0.weight": ("F16", [1, 1]),
            "first_stage_model.decoder.conv_in.weight": ("F16", [512, 4, 3, 3]),
        },
    )
    _write_safetensors(taesdxl, {"decoder.layers.0.weight": ("F32", [64, 4, 3, 3])})

    # Z-Image CLI resolution with modern --attn-type and --params-backend
    z_req = benchmark.BenchRequest(
        series="sweep",
        profile="zimage",
        sweep_param="zimage_steps",
        width=768,
        height=768,
        steps=8,
        cfg=1.0,
        sampler="euler",
        scheduler="discrete",
    )
    z_eff: dict = {}
    z_args, _ = benchmark._resolve_model_cli_args(
        "zimage",
        tmp_path,
        z_req,
        {"steps": 6, "attn_type": "off,diffusion=flash", "params_backend": "cpu"},
        effective_out=z_eff,
    )
    assert "--diffusion-model" in z_args and str(z_diff) in z_args
    assert "--llm" in z_args and str(z_llm) in z_args
    assert "--vae" in z_args and str(z_vae) in z_args
    assert "--steps" in z_args and z_args[z_args.index("--steps") + 1] == "6"
    assert "--attn-type" in z_args and "off,diffusion=flash" in z_args
    assert "--params-backend" in z_args and "cpu" in z_args
    assert z_eff["execution_path"] == "sd-cli"

    # Single-file SDXL checkpoint resolution (built-in VAE by default, no --clip_l/--clip_g!)
    s_req = benchmark.BenchRequest(
        series="existing",
        profile="recipe_wai-illustrious-v17",
        width=1024,
        height=1024,
        steps=4,
        cfg=1.0,
        components={"model": "checkpoints/WAI-Nsfw-Illustrious-17.safetensors"},
    )
    s_eff: dict = {}
    s_args, _ = benchmark._resolve_model_cli_args(
        "recipe_wai-illustrious-v17", tmp_path, s_req, {}, effective_out=s_eff
    )
    assert "-m" in s_args and str(ckpt) in s_args
    assert "--clip_l" not in s_args and "--clip_g" not in s_args
    assert "--vae" not in s_args and "--taesd" not in s_args
    assert s_eff["decoder"] == "builtin_vae"

    # Same single-file SDXL checkpoint with TAESDXL
    t_eff: dict = {}
    t_args, _ = benchmark._resolve_model_cli_args(
        "recipe_wai-illustrious-v17",
        tmp_path,
        s_req,
        {"vae_type": "taesdxl"},
        effective_out=t_eff,
    )
    assert "--taesd" in t_args and str(taesdxl) in t_args
    assert t_eff["decoder"] == "tae"


def test_benchmark_compare_flags_mixed_cli_vs_server(tmp_path):
    store = Store(tmp_path / "cmp.sqlite3")
    store.migrate()
    runner = benchmark.Runner(store)
    r1 = runner.run_sync(
        benchmark.BenchRequest(
            series="existing", profile="zimage", fast=True, fixture=True
        )
    )
    r2 = runner.run_sync(
        benchmark.BenchRequest(
            series="existing", profile="zimage", fast=True, fixture=True
        )
    )
    with store.connect(write=True) as db:
        m1 = json.loads(
            db.execute(
                "SELECT metadata FROM benchmarks WHERE id=?", (r1["id"],)
            ).fetchone()[0]
        )
        m2 = json.loads(
            db.execute(
                "SELECT metadata FROM benchmarks WHERE id=?", (r2["id"],)
            ).fetchone()[0]
        )
        m1["execution_path"] = "sd-cli"
        m2["execution_path"] = "sd-server"
        db.execute(
            "UPDATE benchmarks SET metadata=? WHERE id=?", (json.dumps(m1), r1["id"])
        )
        db.execute(
            "UPDATE benchmarks SET metadata=? WHERE id=?", (json.dumps(m2), r2["id"])
        )
    cmp = benchmark.compare_benchmarks(runner, r1["id"], r2["id"])
    assert cmp["mixed_execution_paths"] is True
    assert cmp["a"]["execution_path"] == "sd-cli"
    assert cmp["b"]["execution_path"] == "sd-server"
    assert all(stage["speedup"] is None for stage in cmp["stages"].values())
