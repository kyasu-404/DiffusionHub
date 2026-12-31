"""One read-only system sampler per locked application instance."""

import json
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread

import psutil

log = logging.getLogger(__name__)
INTERVAL = 2
WINDOW = 900


def text(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def number(path, scale=1):
    try:
        n = int(text(path))
        return n / scale if n >= 0 else None
    except (ValueError, OverflowError):
        return None


def hottest(monitors):
    temps = []
    for hw in monitors:
        for path in hw.glob("temp*_input"):
            t = number(path, 1000)
            if t is not None and t < 200:
                temps.append(t)
    return max(temps, default=None)


def amd(root):
    devices = {}
    for card in root.glob("class/drm/card*"):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        try:
            if (dev / "driver").resolve(strict=True).name != "amdgpu":
                continue
            pci = dev.resolve(strict=True).name
        except (OSError, RuntimeError):
            continue
        if (
            not re.fullmatch(r"[\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7]", pci)
            or text(dev / "vendor").lower() != "0x1002"
        ):
            continue
        devices[pci] = dev
    selected = os.environ.get("DIFFUSIONHUB_GPU_PCI") or min(devices, default=None)
    return (selected, devices[selected]) if selected in devices else (None, None)


def clock(dev, hw, index, kind):
    for sensor in hw:
        value = number(sensor / f"freq{index}_input", 1000000)
        if value is not None:
            return value
    match = re.search(
        r"(?im)^\s*\d+:\s*(\d+)\s*mhz[^\n]*\*", text(dev / ("pp_dpm_" + kind))
    )
    return int(match[1]) if match else None


def gpu(root):
    data = dict.fromkeys(
        (
            "pci",
            "gpu",
            "gtt",
            "gttTotal",
            "vram",
            "vramTotal",
            "gpuTemp",
            "gpuMHz",
            "memoryMHz",
        )
    )
    pci, dev = amd(root)
    if dev is None:
        return data
    data["pci"] = pci
    hw = [p for p in (dev / "hwmon").glob("hwmon*") if text(p / "name") == "amdgpu"]
    busy = number(dev / "gpu_busy_percent")
    data.update(
        gpu=busy if busy is not None and busy <= 100 else None,
        gpuTemp=hottest(hw),
        gpuMHz=clock(dev, hw, 1, "sclk"),
        memoryMHz=clock(dev, hw, 2, "mclk"),
    )
    for name in ("gtt", "vram"):
        for suffix, key in (("used", name), ("total", name + "Total")):
            data[key] = number(dev / f"mem_info_{name}_{suffix}")
    return data


def metric(fn):
    try:
        return fn()
    except (OSError, ValueError, RuntimeError, AttributeError, psutil.Error):
        return None


def memory_psi(proc: Path = Path("/proc")) -> dict:
    """Read Linux Memory PSI (/proc/pressure/memory) when available."""
    out = dict.fromkeys(
        (
            "psiSomeAvg10",
            "psiSomeAvg60",
            "psiSomeTotalUs",
            "psiFullAvg10",
            "psiFullAvg60",
            "psiFullTotalUs",
        )
    )
    raw = text(proc / "pressure" / "memory")
    if not raw:
        return out
    for line in raw.splitlines():
        parts = line.split()
        if not parts or parts[0] not in ("some", "full"):
            continue
        prefix = "psiSome" if parts[0] == "some" else "psiFull"
        kv = dict(item.split("=", 1) for item in parts[1:] if "=" in item)
        try:
            if "avg10" in kv:
                out[prefix + "Avg10"] = float(kv["avg10"])
            if "avg60" in kv:
                out[prefix + "Avg60"] = float(kv["avg60"])
            if "total" in kv:
                out[prefix + "TotalUs"] = int(kv["total"])
        except ValueError:
            continue
    return out


def process_diagnostics(pid: int | None, proc: Path = Path("/proc")) -> dict:
    """Read per-process RSS/PSS/Swap (smaps_rollup), page faults (stat), and disk I/O."""
    out = dict.fromkeys(
        (
            "procRss",
            "procPss",
            "procSwap",
            "procMinFlt",
            "procMajFlt",
            "procReadBytes",
            "procWriteBytes",
        )
    )
    if not pid or pid <= 0:
        return out
    base = proc / str(pid)
    smaps = text(base / "smaps_rollup")
    if smaps:
        for field, key in (
            ("Rss", "procRss"),
            ("Pss", "procPss"),
            ("Swap", "procSwap"),
        ):
            m = re.search(rf"(?m)^{field}:\s+(\d+)\s+kB$", smaps)
            if m:
                out[key] = int(m.group(1)) * 1024
    stat_txt = text(base / "stat")
    if stat_txt and ")" in stat_txt:
        # Fields after comm ')': index 7 is minflt (field 10), index 9 is majflt (field 12)
        after = stat_txt.rsplit(")", 1)[1].split()
        if len(after) > 9:
            try:
                out["procMinFlt"] = int(after[7])
                out["procMajFlt"] = int(after[9])
            except ValueError:
                pass
    io_txt = text(base / "io")
    if io_txt:
        for field, key in (
            ("read_bytes", "procReadBytes"),
            ("write_bytes", "procWriteBytes"),
        ):
            m = re.search(rf"(?m)^{field}:\s+(\d+)$", io_txt)
            if m:
                out[key] = int(m.group(1))
    return out


class Sampler:
    def __init__(self, directory, sys=Path("/sys"), proc=Path("/proc")):
        self.directory = directory
        self.sys = sys
        self.proc = proc
        self.previous = {}
        self.pagesize = os.sysconf("SC_PAGE_SIZE")
        self.cpu_ready = False

    def swap_rates(self, now):
        counts = dict(
            re.findall(r"(?m)^(pswpin|pswpout) (\d+)$", text(self.proc / "vmstat"))
        )
        rates = {}
        for name, key in (("pswpin", "swapIn"), ("pswpout", "swapOut")):
            old = self.previous.pop(name, None)
            rates[key] = None
            if name in counts:
                n = int(counts[name])
                if old and n >= old[1] and now > old[0]:
                    rates[key] = (n - old[1]) * self.pagesize / (now - old[0])
                self.previous[name] = (now, n)
        return rates

    def page_fault_rate(self, now):
        counts = dict(
            re.findall(r"(?m)^(pgmajfault) (\d+)$", text(self.proc / "vmstat"))
        )
        old = self.previous.pop("pgmajfault", None)
        rate = None
        if "pgmajfault" in counts:
            n = int(counts["pgmajfault"])
            if old and n >= old[1] and now > old[0]:
                rate = (n - old[1]) / (now - old[0])
            self.previous["pgmajfault"] = (now, n)
        return {"majFltRate": rate}

    def vmstat_counters(self):
        counts = dict(
            re.findall(
                r"(?m)^(pswpin|pswpout|pgmajfault) (\d+)$", text(self.proc / "vmstat")
            )
        )
        return {k: int(v) for k, v in counts.items()}

    def sample(self, pid: int | None = None):
        ram = metric(psutil.virtual_memory)
        swap = metric(psutil.swap_memory)
        cpu = metric(psutil.cpu_percent)
        hw = [
            p
            for p in self.sys.glob("class/hwmon/hwmon*")
            if text(p / "name") in ("k10temp", "zenpower", "coretemp")
        ]
        data = {
            "at": time.time(),
            "cpu": cpu if self.cpu_ready else None,
            "cpuMHz": metric(lambda: psutil.cpu_freq().current),
            "cpuTemp": hottest(hw),
            "available": ram.available if ram else None,
            "ramTotal": ram.total if ram else None,
            "ramUsed": ram.total - ram.available if ram else None,
            "swap": swap.used if swap else None,
            "swapTotal": swap.total if swap else None,
            "disk": metric(lambda: psutil.disk_usage(self.directory).free),
        }
        self.cpu_ready = cpu is not None
        now = time.monotonic()
        sw = self.swap_rates(now)
        sin, sout = sw["swapIn"], sw["swapOut"]
        sw_act = {
            "swapActivity": (
                None if sin is None and sout is None else (sin or 0.0) + (sout or 0.0)
            )
        }
        out = (
            data
            | sw
            | sw_act
            | self.page_fault_rate(now)
            | gpu(self.sys)
            | memory_psi(self.proc)
        )
        if pid is not None:
            out |= process_diagnostics(pid, self.proc)
        return out


def save_peaks(store, key, data):
    with store.connect(write=True) as db:
        if not db.execute(
            "SELECT 1 FROM jobs WHERE id=? AND status IN ('running','cancelling')",
            (key,),
        ).fetchone():
            return
        row = db.execute(
            "SELECT metrics FROM job_peaks WHERE job_id=?", (key,)
        ).fetchone()
        peaks = json.loads(row[0]) if row else {}
        for name, value in data.items():
            if name in ("at", "pci") or name.endswith("Total") or value is None:
                continue
            choose = min if name in ("available", "disk") else max
            peaks[name] = choose(peaks.get(name, value), value)
        db.execute(
            "INSERT OR REPLACE INTO job_peaks VALUES(?,?)", (key, json.dumps(peaks))
        )


class Collector:
    def __init__(self, store, pid_getter=None):
        self.store = store
        self.pid_getter = pid_getter
        self.sampler = Sampler(store.path.parent)
        self.samples = deque(maxlen=900)
        self.lock = Lock()
        self.stop = Event()
        self.wake = Event()
        self.thread = Thread(target=self.loop, name="diffusion-monitor")

    def snapshot(self, history):
        cutoff = time.time() - WINDOW
        with self.lock:
            values = [v for v in self.samples if v["at"] >= cutoff]
        return values if history else values[-1:]

    def tick(self):
        with self.store.connect() as db:
            job = db.execute(
                "SELECT id FROM jobs WHERE status IN ('running','cancelling')"
            ).fetchone()
        pid = self.pid_getter() if self.pid_getter else None
        sample = self.sampler.sample(pid=pid) if pid else self.sampler.sample()
        with self.lock:
            self.samples.append(sample)
        if job:
            save_peaks(self.store, job[0], sample)

    def loop(self):
        while not self.stop.is_set():
            self.wake.clear()
            try:
                self.tick()
            except Exception:
                log.exception("Monitoring sample unavailable")
            self.wake.wait(INTERVAL)
