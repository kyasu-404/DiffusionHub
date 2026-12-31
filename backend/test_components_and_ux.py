"""Tests for metadata-driven model component selection, history cleanup, trash enforcement, duration, and /api/server."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from tests.local import local_client

from . import components, main, profiles
from .engine import PROFILES
from .sdcpp import EngineError
from .test_api import post, wait
from .test_managed import _install_fake_engine


def _write_gguf(path: Path, kv: dict[str, object], pad_bytes: int = 128) -> None:
    """Create a minimal valid GGUF v3 file with given metadata KV pairs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv)))
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        if isinstance(v, bool):
            buf.extend(struct.pack("<I?", 7, v))
        elif isinstance(v, int):
            buf.extend(struct.pack("<II", 4, v))
        elif isinstance(v, str):
            vb = v.encode("utf-8")
            buf.extend(struct.pack("<IQ", 8, len(vb)))
            buf.extend(vb)
        else:
            raise TypeError(f"Unsupported KV type: {type(v)}")
    buf.extend(b"\x00" * pad_bytes)
    path.write_bytes(bytes(buf))


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
    pad_bytes: int = 64,
) -> None:
    """Create a minimal valid safetensors file with tensor metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr: dict[str, object] = {}
    if metadata:
        hdr["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset]}
    raw_hdr = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * pad_bytes)


def test_binary_header_inspection_separates_mmproj_and_architectures(tmp_path):
    # Create synthetic GGUF & safetensors with misleading/renamed filenames to prove header-driven detection!
    mmproj = tmp_path / "text_encoders" / "custom_renamed_projector.gguf"
    _write_gguf(
        mmproj,
        {
            "general.architecture": "clip",
            "general.type": "mmproj",
            "general.file_type": 1,  # FP16
            "clip.has_vision_encoder": True,
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": 4096,
        },
        pad_bytes=2048,
    )
    qwen_vl = tmp_path / "text_encoders" / "enc_vl.gguf"
    _write_gguf(
        qwen_vl,
        {
            "general.architecture": "qwen3vl",
            "general.type": "model",
            "general.file_type": 15,  # Q4_K_M
            "qwen3vl.embedding_length": 4096,
        },
        pad_bytes=4096,
    )
    qwen_4b = tmp_path / "text_encoders" / "enc_4b.gguf"
    _write_gguf(
        qwen_4b,
        {
            "general.architecture": "qwen3",
            "general.type": "model",
            "general.size_label": "4B",
            "general.file_type": 15,  # Q4_K_M
            "qwen3.embedding_length": 2560,
        },
        pad_bytes=3072,
    )
    clip_l = tmp_path / "text_encoders" / "enc_a.safetensors"
    _write_safetensors(
        clip_l,
        {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 768])},
    )
    clip_g = tmp_path / "text_encoders" / "enc_b.safetensors"
    _write_safetensors(
        clip_g,
        {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 1280])},
    )
    qwen_diff = tmp_path / "diffusion_models" / "my_qwen_model.gguf"
    _write_gguf(
        qwen_diff,
        {"general.architecture": "qwen_image21", "general.file_type": 15},
    )
    z_diff = tmp_path / "diffusion_models" / "my_lumina_model.gguf"
    _write_gguf(
        z_diff,
        {"general.architecture": "lumina2", "general.file_type": 7},  # Q8_0
    )
    flux_ae = tmp_path / "vae" / "my_ae.safetensors"
    _write_safetensors(
        flux_ae,
        {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3])},
        metadata={"modelspec.architecture": "Flux.1-AE"},
    )
    sdxl_vae = tmp_path / "vae" / "my_4ch_vae.safetensors"
    _write_safetensors(
        sdxl_vae,
        {"decoder.conv_in.weight": ("F16", [512, 4, 3, 3])},
    )
    qwen_vae = tmp_path / "vae" / "my_q_vae.safetensors"
    _write_safetensors(
        qwen_vae,
        {"conv1.weight": ("BF16", [96, 3, 3, 3, 3])},
        metadata={"modelspec.architecture": "qwen_image_2.1_vae"},
    )
    tae_sdxl = tmp_path / "vae_approx" / "tiny_4.safetensors"
    _write_safetensors(
        tae_sdxl,
        {"decoder.layers.0.weight": ("F32", [64, 4, 3, 3])},
    )
    tae_qwen = tmp_path / "vae_approx" / "tiny_64.safetensors"
    _write_safetensors(
        tae_qwen,
        {"decoder.layers.0.weight": ("F16", [256, 64, 3, 3])},
    )
    lora_qwen = tmp_path / "loras" / "qwen_4step.safetensors"
    _write_safetensors(
        lora_qwen,
        {
            "transformer.transformer_blocks.0.attn.to_k.lora.down.weight": (
                "F32",
                [64, 4096],
            )
        },
    )
    lora_sdxl = tmp_path / "loras" / "sdxl_dmd2_4step.safetensors"
    _write_safetensors(
        lora_sdxl,
        {"lora_unet_down_blocks_0.lora_down.weight": ("F16", [64, 320, 3, 3])},
    )

    file_entries = (
        [
            {
                "id": f"text_encoders/{p.name}",
                "category": "text_encoders",
                "path": str(p),
            }
            for p in (mmproj, qwen_vl, qwen_4b, clip_l, clip_g)
        ]
        + [
            {
                "id": f"diffusion_models/{p.name}",
                "category": "diffusion_models",
                "path": str(p),
            }
            for p in (qwen_diff, z_diff)
        ]
        + [
            {"id": f"vae/{p.name}", "category": "vae", "path": str(p)}
            for p in (flux_ae, sdxl_vae, qwen_vae)
        ]
        + [
            {
                "id": f"@deadbeef/vae_approx/{p.name}",
                "category": "vae_approx",
                "path": str(p),
            }
            for p in (tae_sdxl, tae_qwen)
        ]
        + [
            {"id": f"@deadbeef/loras/{p.name}", "category": "loras", "path": str(p)}
            for p in (lora_qwen, lora_sdxl)
        ]
    )
    files = {e["id"]: e["category"] for e in file_entries}
    caps = {
        "samplers": ["euler", "lcm"],
        "schedulers": ["discrete"],
        "loras": [
            {"path": "qwen_4step.safetensors"},
            {"path": "@11112222/sdxl_dmd2_4step.safetensors"},
        ],
    }

    qwen_recipe = {
        "id": "qwen-image-21",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {
                "id": "llm",
                "required": True,
                "categories": ["text_encoders"],
                "label": "Qwen 3 VL 8B Text Encoder",
            },
            {
                "id": "llm_vision",
                "required": False,
                "categories": ["text_encoders", "clip_vision"],
            },
            {"id": "vae", "required": False, "categories": ["vae"]},
            {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
        ],
        "required_any": [["vae", "tae"]],
    }
    qtpl = profiles.template(
        "qwen",
        PROFILES["qwen"][0],
        qwen_recipe,
        files,
        caps,
        {},
        file_entries=file_entries,
        trusted_roots=(tmp_path.resolve(),),
    )

    # Auto-selected components must match Qwen3VL + mmproj + Qwen VAE + Qwen 4step LoRA
    assert qtpl["initial"]["components"] == {
        "diffusion_model": "diffusion_models/my_qwen_model.gguf",
        "llm": "text_encoders/enc_vl.gguf",
        "llm_vision": "text_encoders/custom_renamed_projector.gguf",
        "vae": "vae/my_q_vae.safetensors",
    }
    assert qtpl["initial"]["loras"] == [
        {"path": "qwen_4step.safetensors", "multiplier": 1.0}
    ]
    # mmproj MUST be rejected from llm slot with explicit mmprojInTextSlot reason!
    llm_slot = next(s for s in qtpl["slots"] if s["id"] == "llm")
    assert llm_slot["choices"] == ["text_encoders/enc_vl.gguf"]
    mmproj_opt = next(
        o
        for o in llm_slot["options"]
        if o["id"] == "text_encoders/custom_renamed_projector.gguf"
    )
    assert mmproj_opt["compatible"] is False
    assert mmproj_opt["reason"] == "mmprojInTextSlot"
    assert mmproj_opt["quantization"] == "FP16"
    assert mmproj_opt["sizeBytes"] > 2000

    # In llm_vision slot, ONLY mmproj is compatible
    vis_slot = next(s for s in qtpl["slots"] if s["id"] == "llm_vision")
    assert vis_slot["choices"] == ["text_encoders/custom_renamed_projector.gguf"]

    # Qwen LoRAs exclude SDXL LoRA by default, but keep it in allLoras/loraOptions
    assert qtpl["loras"] == ["qwen_4step.safetensors"]
    assert "@11112222/sdxl_dmd2_4step.safetensors" in qtpl["allLoras"]
    sdxl_lora_opt = next(
        o
        for o in qtpl["loraOptions"]
        if o["path"] == "@11112222/sdxl_dmd2_4step.safetensors"
    )
    assert sdxl_lora_opt["compatible"] is False
    assert sdxl_lora_opt["reason"] == "wrongLoraArch"
    assert sdxl_lora_opt["quantization"] == "FP16"
    assert sdxl_lora_opt["sizeBytes"] > 0

    # Strict validate rejects mmproj in llm, while allow_incompatible=True allows experimental override
    bad_models = {
        **qtpl["initial"]["components"],
        "llm": "text_encoders/custom_renamed_projector.gguf",
    }
    s_obj = profiles.Settings(**qtpl["initial"]["settings"])
    with pytest.raises(EngineError, match="selection"):
        profiles.validate(
            qtpl,
            s_obj,
            bad_models,
            (profiles.Adapter(path="qwen_4step.safetensors", multiplier=1.0),),
        )
    profiles.validate(
        qtpl,
        s_obj,
        bad_models,
        (profiles.Adapter(path="qwen_4step.safetensors", multiplier=1.0),),
        allow_incompatible=True,
    )

    # Z-Image auto-selects Qwen3-4B (NOT Qwen3VL, NOT mmproj) and FLUX 16-ch AE (NOT 4-ch SDXL or Qwen 3D VAE)
    z_recipe = {
        "id": "z-image-turbo",
        "slots": [
            {
                "id": "diffusion_model",
                "required": True,
                "categories": ["diffusion_models"],
            },
            {
                "id": "llm",
                "required": True,
                "categories": ["text_encoders"],
                "label": "Qwen 3 Text Encoder",
            },
            {"id": "vae", "required": False, "categories": ["vae"]},
            {"id": "tae", "required": False, "categories": ["vae", "vae_approx"]},
        ],
        "required_any": [["vae", "tae"]],
    }
    ztpl = profiles.template(
        "zimage",
        PROFILES["zimage"][0],
        z_recipe,
        files,
        caps,
        {},
        file_entries=file_entries,
        trusted_roots=(tmp_path.resolve(),),
    )
    assert ztpl["initial"]["components"] == {
        "diffusion_model": "diffusion_models/my_lumina_model.gguf",
        "llm": "text_encoders/enc_4b.gguf",
        "vae": "vae/my_ae.safetensors",
    }
    assert next(s for s in ztpl["slots"] if s["id"] == "tae")["choices"] == []
    assert next(s for s in ztpl["slots"] if s["id"] == "llm")["choices"] == [
        "text_encoders/enc_4b.gguf"
    ]


def test_discover_future_flux_model_beyond_builtin_profiles(tmp_path):
    flux_model = tmp_path / "diffusion_models" / "flux1-dev-Q4_K_M.gguf"
    _write_gguf(flux_model, {"general.architecture": "flux", "general.file_type": 15})
    flux_vae = tmp_path / "vae" / "flux-ae.safetensors"
    _write_safetensors(
        flux_vae,
        {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3])},
        metadata={"modelspec.architecture": "Flux.1-AE"},
    )
    clip_l = tmp_path / "text_encoders" / "clip_l.safetensors"
    _write_safetensors(
        clip_l,
        {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 768])},
    )
    t5 = tmp_path / "text_encoders" / "t5xxl_fp16.safetensors"
    _write_safetensors(t5, {"encoder.embed_tokens.weight": ("F16", [32128, 4096])})

    entries = [
        {
            "id": "diffusion_models/flux1-dev-Q4_K_M.gguf",
            "category": "diffusion_models",
            "path": str(flux_model),
        },
        {"id": "vae/flux-ae.safetensors", "category": "vae", "path": str(flux_vae)},
        {
            "id": "text_encoders/clip_l.safetensors",
            "category": "text_encoders",
            "path": str(clip_l),
        },
        {
            "id": "text_encoders/t5xxl_fp16.safetensors",
            "category": "text_encoders",
            "path": str(t5),
        },
    ]
    infos = {
        e["id"]: components.inspect_component(
            e["id"], e["category"], raw_entry=e, trusted_roots=(tmp_path.resolve(),)
        )
        for e in entries
    }
    recipes = {
        "flux1-dev": {
            "id": "flux1-dev",
            "name": "FLUX.1 Dev",
            "slots": [
                {
                    "id": "diffusion_model",
                    "required": True,
                    "categories": ["diffusion_models"],
                },
                {"id": "clip_l", "required": True, "categories": ["text_encoders"]},
                {"id": "t5xxl", "required": True, "categories": ["text_encoders"]},
                {"id": "vae", "required": True, "categories": ["vae"]},
            ],
            "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 1},
        }
    }
    discovered = components.discover_extra_recipes({}, recipes, infos)
    assert len(discovered) == 1
    pid, pname, bound_recipe = discovered[0]
    assert pid.startswith("model_")
    assert "FLUX" in pname.upper()
    tpl = profiles.template(
        pid,
        pname,
        bound_recipe,
        {e["id"]: e["category"] for e in entries},
        {"samplers": ["euler"], "schedulers": ["discrete"], "loras": []},
        {},
        file_entries=entries,
        trusted_roots=(tmp_path.resolve(),),
    )
    assert tpl["architecture"] == "flux"
    assert tpl["initial"]["components"] == {
        "diffusion_model": "diffusion_models/flux1-dev-Q4_K_M.gguf",
        "clip_l": "text_encoders/clip_l.safetensors",
        "t5xxl": "text_encoders/t5xxl_fp16.safetensors",
        "vae": "vae/flux-ae.safetensors",
    }


def test_history_cleanup_trash_blocks_image_and_permanent_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")

    with local_client(main.app) as c:
        # Run two fast mock jobs
        j1 = post(c, "k1", prompt="Mountain sunset", profile="janku").json()["id"]
        j2 = post(c, "k2", prompt="Ocean wave", profile="wai").json()["id"]
        r1 = wait(c, j1, "done")
        wait(c, j2, "done")

        # Duration & steps exposed on queue/job responses
        assert isinstance(r1["durationMs"], int) and r1["durationMs"] >= 0
        q_state = c.get("/api/queue").json()
        q_j1 = next(x for x in q_state["jobs"] if x["id"] == j1)
        assert isinstance(q_j1["durationMs"], int) and q_j1["hasImage"] is True
        assert c.get(f"/api/jobs/{j1}/image").status_code == 200

        # Trashing j1 in gallery MUST block /api/jobs/{j1}/image and flag trashed in queue!
        rev_before = q_state["revision"]
        assert c.patch(f"/api/gallery/{j1}", json={"trash": True}).status_code == 204
        assert c.get(f"/api/jobs/{j1}/image").status_code == 404
        q_after_trash = c.get("/api/queue").json()
        assert q_after_trash["revision"] > rev_before
        q_j1_trashed = next(x for x in q_after_trash["jobs"] if x["id"] == j1)
        assert q_j1_trashed["trashed"] is True
        assert q_j1_trashed["hasImage"] is False

        # Untrashing restores access; deleting a non-trashed image MUST return 409
        assert c.patch(f"/api/gallery/{j1}", json={"trash": False}).status_code == 204
        assert c.get(f"/api/jobs/{j1}/image").status_code == 200
        assert c.delete(f"/api/gallery/{j1}").status_code == 409

        # Permanently deleting a trashed image removes files, DB row, and queue entry!
        assert c.patch(f"/api/gallery/{j1}", json={"trash": True}).status_code == 204
        store = main.app.state.store
        assert store.image(j1).is_file()
        assert c.delete(f"/api/gallery/{j1}").status_code == 204
        assert not store.image(j1).exists()
        assert not store.image(j1).with_suffix(".json").exists()
        assert c.get(f"/api/jobs/{j1}/image").status_code == 404
        assert all(x["id"] != j1 for x in c.get("/api/queue").json()["jobs"])

        # Clearing queue history hides j2 from queue while keeping j2 intact in gallery!
        res_clear = post(c, "k-clear", action="clear_history")
        assert res_clear.status_code == 200
        assert res_clear.json()["cleared"] >= 1
        assert c.get("/api/queue").json()["jobs"] == []
        gal = c.get("/api/gallery?mode=mock").json()
        assert gal["total"] == 1
        assert gal["items"][0]["id"] == j2
        assert gal["items"][0]["imported"] is False

        # Trash j2 and empty trash -> completely gone from disk and gallery
        assert c.patch(f"/api/gallery/{j2}", json={"trash": True}).status_code == 204
        emptied = c.delete("/api/gallery/trash?mode=mock")
        assert emptied.status_code == 200 and emptied.json()["deleted"] == 1
        assert c.get("/api/gallery?mode=mock&trash=true").json()["total"] == 0
        assert not store.image(j2).exists()


def test_server_status_endpoint_mock_and_managed(tmp_path, monkeypatch):
    # 1. Mock mode
    monkeypatch.setattr(main, "DATABASE", tmp_path / "mock.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    with local_client(main.app) as c:
        res = c.get("/api/server")
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "mock"
        assert data["engineHealthy"] is True
        assert data["engines"][0]["name"] == "mock"
        assert len(data["models"]) >= 4
        assert all(m["available"] for m in data["models"])
        assert data["storage"]["data"]["freeBytes"] > 0
        assert (
            data["storage"]["data"]["totalBytes"]
            >= data["storage"]["data"]["freeBytes"]
        )

    # 2. Managed mode with verified builds
    engines = tmp_path / "engines"
    models = tmp_path / "models"
    data_dir = tmp_path / "managed_data"
    models.mkdir()
    data_dir.mkdir()
    _install_fake_engine(engines, "vanilla")
    _install_fake_engine(engines, "vega-current")
    monkeypatch.setattr(main, "DATABASE", data_dir / "database.sqlite3")
    monkeypatch.setattr(main, "MODE", "managed")
    monkeypatch.setenv("DIFFUSIONHUB_DATA", str(data_dir))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINES_DIR", str(engines))
    monkeypatch.setenv("DIFFUSIONHUB_ENGINE", "vega-current")
    monkeypatch.setenv("DIFFUSIONHUB_MODELS_DIR", str(models))
    monkeypatch.setenv("DIFFUSIONHUB_MANAGED_PORT", "0")
    monkeypatch.delenv("DIFFUSIONHUB_PROFILES", raising=False)

    with local_client(main.app) as c:
        res = c.get("/api/server")
        assert res.status_code == 200
        info = res.json()
        assert info["mode"] == "managed"
        assert info["activeEngine"] == "vega-current"
        names = {e["name"]: e for e in info["engines"]}
        assert "vanilla" in names and "vega-current" in names
        assert names["vega-current"]["active"] is True
        assert names["vanilla"]["active"] is False
        assert names["vega-current"]["checksumOk"] is True
        assert info["storage"]["models"] is not None
