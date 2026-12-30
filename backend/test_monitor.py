import time

from tests.local import local_client

from . import main, monitor
from .engine import snapshot
from .store import Store, enqueue, finish


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value))


def test_sensors(tmp_path, monkeypatch):
    monkeypatch.delenv("DIFFUSIONHUB_GPU_PCI", raising=False)
    sys = tmp_path / "sys"
    proc = tmp_path / "proc"
    for card, pci, driver in [
        (0, "0000:01:00.0", "i915"),
        (5, "0000:04:00.0", "amdgpu"),
    ]:
        dev = sys / "devices" / pci
        write(dev / "vendor", "0x1002")
        drv = sys / "drivers" / driver
        drv.mkdir(parents=True)
        (dev / "driver").symlink_to(drv)
        node = sys / f"class/drm/card{card}"
        node.mkdir(parents=True)
        (node / "device").symlink_to(dev)
        write(dev / "gpu_busy_percent", 10 * card)
    write(dev / "mem_info_gtt_used", 12345)
    write(dev / "mem_info_vram_total", 34567)
    write(dev / "pp_dpm_mclk", "0: 140Mhz\n1: 1600Mhz *")
    hw = dev / "hwmon/hwmon8"
    write(hw / "name", "amdgpu")
    write(hw / "freq1_input", 1250000000)
    write(hw / "temp1_input", 66000)
    cpu = sys / "class/hwmon/hwmon2"
    write(cpu / "name", "k10temp")
    write(cpu / "temp1_input", 71000)
    sampler = monitor.Sampler(tmp_path, sys, proc)
    first = sampler.sample()
    assert first["pci"] == "0000:04:00.0"
    assert (
        first["gpu"],
        first["gpuTemp"],
        first["cpuTemp"],
        first["gpuMHz"],
        first["memoryMHz"],
    ) == (50, 66, 71, 1250, 1600)
    assert (
        first["gtt"] == 12345 and first["vramTotal"] == 34567 and first["vram"] is None
    )
    assert first["ramUsed"] + first["available"] == first["ramTotal"]
    (hw / "temp1_input").unlink()
    write(dev / "gpu_busy_percent", "unavailable")
    sample = sampler.sample()
    assert sample["gpuTemp"] is None and sample["gpu"] is None
    (dev / "driver").unlink()
    assert sampler.sample()["pci"] is None
    write(proc / "vmstat", "pswpin 3\npswpout 2")
    assert sampler.swap_rates(1)["swapIn"] is None
    write(proc / "vmstat", "pswpin 7\npswpout 4")
    assert sampler.swap_rates(3) == {
        "swapIn": sampler.pagesize * 2,
        "swapOut": sampler.pagesize,
    }
    (proc / "vmstat").unlink()
    assert sampler.swap_rates(4)["swapIn"] is None


def test_history_and_peaks(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    store = Store(main.DATABASE)
    store.migrate()
    c = monitor.Collector(store)
    c.samples.extend([{"at": time.time() - 901}, {"at": time.time()}])
    assert len(c.snapshot(True)) == 1
    with store.connect(write=True) as db:
        key = enqueue(db, [snapshot("a", "wai", 52)])["id"]
        db.execute("UPDATE jobs SET status='running'")
    for n in (10, 50, 5):
        monitor.save_peaks(
            store, key, {"gpu": n, "available": n, "cpuTemp": None, "disk": n}
        )
    with store.connect(write=True) as db:
        finish(db, key, "failed")
    monitor.save_peaks(store, key, {"gpu": 100})
    with local_client(main.app) as client:
        expected = {"available": 5, "gpu": 50, "disk": 5}
        assert client.get("/api/jobs/" + key).json()["peaks"] == expected
        collector = main.app.state.collector
        collector.stop.set()
        collector.wake.set()
        collector.thread.join()
        for _ in range(5):
            assert (
                client.get("/api/monitor?history=true&job=" + key).json()["peaks"]
                == expected
            )
        count = len(collector.samples)
        client.get("/api/monitor")
        assert len(collector.samples) == count


def test_shared_sampler(monkeypatch, tmp_path):
    import threading

    monkeypatch.setattr(main, "DATABASE", tmp_path / "hub.sqlite3")
    monkeypatch.setattr(main, "MODE", "mock")
    monkeypatch.setattr(monitor, "INTERVAL", 60)
    sampled = threading.Event()
    calls = []

    def read_once(self):
        calls.append(threading.current_thread().name)
        sampled.set()
        return {"at": time.time(), "cpu": 20}

    monkeypatch.setattr(monitor.Sampler, "sample", read_once)
    with local_client(main.app) as client:
        assert sampled.wait(3)
        for _ in range(10):
            data = client.get("/api/monitor?history=true").json()["samples"]
            assert data[0]["cpu"] == 20
            assert (
                client.get(
                    "/api/monitor", params={"history": "true", "since": data[0]["at"]}
                ).json()["samples"]
                == []
            )
        assert calls == ["diffusion-monitor"]
