import json
from types import SimpleNamespace

from . import eta
from .engine import Request, Snapshot, configured_snapshot
from .profiles import Settings
from .store import Store, enqueue, finish


def test_forecast(tmp_path):
    store = Store(tmp_path / "database.sqlite3")
    store.migrate()
    engine = SimpleNamespace(
        mode="managed",
        build_name="test",
        build_digest="abc",
        backend="vk",
        residency="disk",
        disable_f16=False,
    )
    opts = Settings(width=1024, height=1024, steps=4, cfg=1)
    req = Request(
        prompt="foo", profile="qwen", settings=opts, components={"vae": "full"}
    )
    raw = configured_snapshot(req, 1, "managed", None)
    snap = Snapshot.model_validate_json(raw)
    key = eta.signature(engine, snap)
    assert key == eta.signature(
        engine, snap.model_copy(update={"prompt": "bar", "seed": 2})
    )
    for change in (
        {"settings": opts.model_copy(update={"width": 768})},
        {"components": (("tae", "tiny"),)},
        {"settings": opts.model_copy(update={"vae_tiling": True})},
    ):
        assert key != eta.signature(engine, snap.model_copy(update=change))
    engine.residency = "auto"
    assert key != eta.signature(engine, snap)
    engine.mode = "external"
    assert eta.signature(engine, snap) is None

    def add(status="done", **kw):
        t = {
            "source": "engine",
            "execution_ms": 425000,
            "sampling_ms": 310000,
            "decoding_ms": 113000,
            "saving_ms": 500,
            "cost_key": key,
            "passes": 1,
            "steps_total": 4,
            "steps_completed": 4,
            **kw,
        }
        with store.connect(write=True) as db:
            job = enqueue(db, [raw])["id"]
            finish(db, job, status)
            db.execute("UPDATE jobs SET timings=? WHERE id=?", (json.dumps(t), job))

    add("cancelled")
    add(source="mock")
    add(steps_completed=3)
    add(decoding_ms=None)
    add(cost_key="old")
    add()
    add(decoding_ms=111000)
    assert eta.forecast(store, key, 4) is None
    add(decoding_ms=114000)
    costs = eta.forecast(store, key, 4)
    assert costs == [425, 310, 113, 0.5]
    live = {"_costs": costs, "_stage": "sampling", "step": 3, "pass": 1, "_anchor": 100}
    estimate = eta.deadlines(live, "sampling", 1, 3, 4, 78, 156, 1)
    assert estimate["stageEndsAt"] == 178 and estimate["readyAt"] == 291.5
    assert eta.deadlines(live, "sampling", 1, 4, 4, 0, 178, 1)["readyAt"] == 291.5
    assert (
        eta.deadlines(live, "decoding", 178, None, None, None, 240, None)["readyAt"]
        == 291.5
    )
    assert eta.deadlines({}, "sampling", 1, 3, 4, 78, 156, 1)["readyAt"] is None
