import base64
from io import BytesIO

import pytest
from PIL import Image

from . import benchmark as b
from .store import Store


@pytest.fixture
def server(tmp_path):
    image = BytesIO()
    Image.new("RGB", (16, 16)).save(image, "PNG")
    bodies = []

    class Client:
        base = "local"

        def submit(self, body):
            bodies.append(body)
            return "id", 1

        def job(self, _):
            return {
                "status": "completed",
                "result": {
                    "output_format": "png",
                    "images": [
                        {
                            "index": 0,
                            "b64_json": base64.b64encode(image.getvalue()).decode(),
                        }
                    ],
                },
            }

    eng = b.External(Client(), {})
    tpl = {
        "architecture": "qwen_image",
        "recipe": "q",
        "initial": {
            "settings": {"sampler": "", "scheduler": "", "vae_tiling": True},
            "loras": [],
            "components": {"vae": "q.safetensors"},
        },
        "tiling": True,
        "accelerators": {f"qwen_{n}step": f"qwen-{n}step.safetensors" for n in (4, 8)},
    }
    eng._catalog_with_recipes = lambda _: (True, {"qwen": tpl}, {}, {})
    store = Store(tmp_path / "db")
    store.migrate()
    return b.Runner(store, engine_getter=lambda: eng), bodies


@pytest.mark.parametrize("change", [{"width": 768}, {"height": 768}, {"steps": 7}, {}])
def test_identity(server, change):
    runner, bodies = server
    req = b.BenchRequest(profile="qwen", series="sweep", sweep_param="qwen_resolution")
    meta = {}
    for i, params in enumerate([{}, change]):
        result = runner._exec_real_server(
            req, {"id": str(i), "params": params}, {}, meta
        )
    assert len(bodies) == (2 if change else 1)
    if not change:
        assert result["error"] == "identicalVariants"


@pytest.mark.parametrize("param", ["qwen_resolution", "lora_variant"])
def test_requests(server, param):
    runner, bodies = server
    rec = runner.run_sync(
        b.BenchRequest(profile="qwen", series="sweep", sweep_param=param, confirm=True)
    )
    assert rec["status"] == "done"
    if param == "qwen_resolution":
        assert {(r["width"], r["height"]) for r in bodies} == {(1024, 1024), (768, 768)}
    else:
        assert {
            (r["sample_params"]["sample_steps"], r["lora"][0]["path"]) for r in bodies
        } == {(n, f"qwen-{n}step.safetensors") for n in (4, 8)}


def test_cli_modes(tmp_path):
    for name in [
        "diffusion_models/qwen-image.gguf",
        "text_encoders/Qwen3VL.gguf",
        "text_encoders/mmproj-Qwen3VL.gguf",
        "vae/qwen_vae.safetensors",
        "loras/qwen-4step.safetensors",
        "loras/qwen-8step.safetensors",
    ]:
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"test")
    for n, v in zip(
        (4, 8), b.resolve_variants("sweep", "qwen", "lora_variant"), strict=True
    ):
        args, _ = b._resolve_model_cli_args(
            "qwen", tmp_path, b.BenchRequest(profile="qwen"), v["params"]
        )
        assert f"qwen-{n}step" in args[args.index("-p") + 1]
        assert args[args.index("--steps") + 1] == str(n)


def test_unknown():
    with pytest.raises(ValueError):
        b.resolve_variants("sweep", "recipe_unknown")


def test_no_fallback(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/wai-sdxl.safetensors").write_bytes(b"test")
    with pytest.raises(ValueError):
        b._resolve_model_cli_args(
            "recipe_wai-illustrious-v17",
            tmp_path,
            b.BenchRequest(components={"model": "missing"}),
            {},
        )


def test_process_options(server):
    runner, bodies = server
    with pytest.raises(ValueError, match="cliRequired"):
        runner.run_sync(
            b.BenchRequest(
                profile="qwen",
                execution_mode="server",
                series="sweep",
                sweep_param="params_backend",
                confirm=True,
            )
        )
    assert not bodies


def test_preparing(server, monkeypatch):
    monkeypatch.setattr(
        b.ProgressTracker,
        "finalize",
        lambda *_: {"preparing_ms": 99, "nested_loading_ms": 55},
    )
    runner, _ = server
    result = runner._exec_real_server(
        b.BenchRequest(profile="qwen"), {"id": "a"}, {}, {}
    )
    assert result["load_ms"] is None


def test_nested_io(server, monkeypatch):
    runner, _ = server
    eng = runner.engine_getter()
    eng.pid = 123
    original = eng.client.job
    progress = iter(
        [
            {"stage": "sampling", "completed": 1, "total": 4, "detail": "loading"},
            {"stage": "sampling", "completed": 2, "total": 4},
        ]
    )

    def job(key):
        p = next(progress, None)
        return {"status": "generating", "progress": p} if p else original(key)

    eng.client.job = job
    runner.poll_interval_s = 0.005
    counters = iter([100, 110, 110, 120])
    monkeypatch.setattr(
        b.monitor.Sampler,
        "sample",
        lambda self, pid=None: (
            {"procReadBytes": next(counters)} if pid else {"procReadBytes": None}
        ),
    )
    result = runner._exec_real_server(
        b.BenchRequest(profile="qwen"), {"id": "a"}, {}, {}
    )
    raw = result["raw"]
    assert raw["memory"]["io_read_bytes"] == 20
    assert raw["phase_io"]["sampling.loading"]["read_bytes"] == 0
    assert raw["phase_io"]["sampling"]["read_bytes"] == 10
    assert raw["timings"]["nested_loading_ms"] > 0


def test_recipe_catalog_and_wire(server):
    from types import SimpleNamespace

    runner, bodies = server
    engine = runner.engine_getter()
    engine.binary = b.Path("/opt/vega-current/bin/sd-server")
    engine.residency = "disk"
    engine.build_name = "vega-current"
    _, templates, _, recipes = engine._catalog_with_recipes({})
    q = templates["qwen"]
    q["name"] = "Qwen"
    checkpoint = "@abc/checkpoints/wai-v17.safetensors"
    split = {
        "diffusion_model": "wai/unet",
        "clip_l": "l",
        "clip_g": "g",
        "vae": "wai/vae",
    }
    for key, components in [
        ("wai", split),
        ("recipe_wai-illustrious-v17", {"model": checkpoint}),
        ("recipe_custom", {"model": "personal.safetensors"}),
    ]:
        recipes[key] = {"models": components}
        templates[key] = {
            **q,
            "name": key,
            "recipe": key,
            "architecture": "sdxl",
            "initial": {**q["initial"], "components": components},
            "decoder": {
                "builtinVae": "model" in components,
                "tae": "@abc/taesdxl.safetensors",
                "vae": components.get("vae"),
            },
        }
    templates["bad"] = {**q, "architecture": "unknown"}
    templates["missing"] = {**q, "missingComponents": [{"slot": "vae"}]}
    engine._catalog_with_recipes = lambda _: (True, templates, {}, recipes)
    api = b.list_benchmarks(
        SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(bench=runner, engine=engine))
        )
    )
    assert set(api["profiles"]) == {
        "wai",
        "recipe_wai-illustrious-v17",
        "recipe_custom",
        "qwen",
    }
    assert "vae_type" in api["sweeps"]["recipe_custom"]
    with pytest.raises(ValueError, match="unsupportedArchitecture"):
        runner.plan(b.BenchRequest(profile="bad", series="sweep"))
    for key in ("wai", "recipe_wai-illustrious-v17", "recipe_custom"):
        rec = runner.run_sync(
            b.BenchRequest(
                profile=key, series="sweep", sweep_param="vae_type", confirm=True
            )
        )
        assert rec["status"] == "done"
        first, second = bodies[-2:]
        assert first["model"]["models"] == templates[key]["initial"]["components"]
        assert second["model"]["models"]["tae"] == "@abc/taesdxl.safetensors"
        # Explicitly opt out of the split recipe default to prevent server merge.
        if key == "wai":
            assert second["model"]["models"]["vae"] == ""
        else:
            assert "vae" not in second["model"]["models"]
        actual = rec["metadata"]["effective_variants"]["vae_std"]
        assert actual["decoder"] == ("vae" if key == "wai" else "builtin_vae")
        assert actual["params_backend"] == "disk"
        assert actual["binary"] == str(engine.binary)
        assert actual["engine_build"] == "vega-current"


def test_counter_missing():
    assert b._counter_delta({}, {"r": 42}, "r") is None
    assert b._counter_delta({"r": 44}, {"r": 42}, "r") is None


def test_duplicate_before_submit(server, monkeypatch):
    runner, bodies = server
    monkeypatch.setitem(
        b.SWEEP_OPTIONS["qwen"],
        "duplicate",
        {"variants": [{"id": "a", "params": {}}, {"id": "b", "params": {"steps": 4}}]},
    )
    with pytest.raises(ValueError, match="identicalVariants"):
        runner.start(
            b.BenchRequest(
                profile="qwen", series="sweep", sweep_param="duplicate", confirm=True
            )
        )
    assert bodies == [] and runner.list() == []


def test_unbound_checkpoint(server):
    runner, bodies = server
    eng = runner.engine_getter()
    _, templates, _, _ = eng._catalog_with_recipes({})
    tpl = {**templates["qwen"], "architecture": "sdxl", "recipe": "sdxl-checkpoint"}
    tpl["initial"]["components"] = {"model": "first.safetensors"}
    eng._catalog_with_recipes = lambda _: (
        True,
        {"wai": tpl},
        {},
        {"sdxl-checkpoint": {}},
    )
    with pytest.raises(ValueError, match="missingModel:model"):
        runner.start(b.BenchRequest(profile="wai", confirm=True))
    assert bodies == []
