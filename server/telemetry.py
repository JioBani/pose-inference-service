import json
import os
import socket
import time
from collections import Counter
from itertools import islice
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def identity() -> dict:
    target = {"target": socket.gethostname()}
    uri = os.getenv("ECS_CONTAINER_METADATA_URI_V4")
    if uri:
        try:
            with urlopen(uri.rstrip("/") + "/task", timeout=1) as response:
                task = json.load(response)
            target.update(
                task=task["TaskARN"].rsplit("/", 1)[-1],
                az=task.get("AvailabilityZone"),
                instance_type=task.get("InstanceType"),
                instance=task.get("ContainerInstanceARN") or task.get("EC2InstanceId"),
            )
        except (OSError, URLError, ValueError, KeyError):
            pass
    return target


class Resources:
    def __init__(self, use_gpu: bool, instance_type=None):
        self.instance_type = instance_type
        self.previous = time.monotonic(), time.process_time()
        self.nvml = self.device = None
        self.init_gpu = use_gpu
        self.next_nvml_attempt = 0

        self.previous_ticks = {}
        self.cpu_bins = {}
        self.machine = None

    def cpu_sample(self, dt, process_pct):
        if not Path("/proc/stat").exists():
            return {}
        if self.machine is None:
            affinity = sorted(os.sched_getaffinity(0))
            quota = Path("/sys/fs/cgroup/cpu.max")
            value = quota.read_text().split() if quota.exists() else []
            self.machine = dict(
                affinity=len(affinity),
                quota_vcpu=float(value[0]) / int(value[1]) if value and value[0] != "max" else None,
                logical_cpus=os.cpu_count(),
                instance_type=self.instance_type,
            )
        allowed = set(sorted(os.sched_getaffinity(0))[:32])
        values = {"process": process_pct}
        ticks = {}
        for line in Path("/proc/stat").read_text().splitlines():
            cols = line.split()
            if (
                not cols
                or not cols[0][3:].isdigit()
                or int(cols[0][3:]) not in allowed
                or not cols[0].startswith("cpu")
            ):
                continue
            nums = list(map(int, cols[1:9]))
            key = cols[0]
            total, idle = sum(nums), sum(nums[3:5])
            ticks[key] = (total, idle)
            if key in self.previous_ticks:
                prev, old = self.previous_ticks[key]
                if total > prev:
                    values[key] = 100 * (1 - (idle - old) / (total - prev))
        hz = os.sysconf("SC_CLK_TCK")
        for file in islice(Path("/proc/self/task").iterdir(), 32):
            try:
                cols = (file / "stat").read_text().rsplit(")", 1)[1].split()
                key = "t" + file.name
                val = int(cols[11]) + int(cols[12])
                ticks[key] = val
                if key in self.previous_ticks:
                    values[key] = 100 * (val - self.previous_ticks[key]) / hz / dt
            except (OSError, IndexError, ValueError):
                continue
        self.previous_ticks = ticks
        for key, pct in values.items():
            if key not in self.cpu_bins and len(self.cpu_bins) >= 65:
                continue
            bins = self.cpu_bins.setdefault(key, Counter())
            bins[max(0, min(1000, int(pct // 10) * 10))] += 1
        return dict(
            machine=self.machine, cpu_pct_hist={k: dict(v) for k, v in self.cpu_bins.items()}
        )

    def initialize_gpu(self):
        if self.init_gpu and time.monotonic() >= self.next_nvml_attempt:
            self.init_gpu = False
            try:
                import pynvml
            except ImportError:
                return
            try:
                pynvml.nvmlInit()
                visible = os.getenv("NVIDIA_VISIBLE_DEVICES", "").split(",")[0]
                device = (
                    pynvml.nvmlDeviceGetHandleByUUID(visible)
                    if visible.startswith("GPU-")
                    else pynvml.nvmlDeviceGetHandleByIndex(0)
                )
            except pynvml.NVMLError:
                self.init_gpu = True
                self.next_nvml_attempt = time.monotonic() + 60
                return
            self.nvml, self.device = pynvml, device

    def sample(self) -> dict:
        self.initialize_gpu()
        now = time.monotonic(), time.process_time()
        cpu = 100 * (now[1] - self.previous[1]) / max(now[0] - self.previous[0], 1e-9)
        dt = max(1e-6, now[0] - self.previous[0])
        self.previous = now
        rss = None
        path = Path("/proc/self/status")
        if path.exists():
            rss = next(
                (
                    int(line.split()[1]) * 1024
                    for line in path.read_text().splitlines()
                    if line.startswith("VmRSS:")
                ),
                None,
            )
        gpu = None
        if self.nvml is not None:
            n = self.nvml
            try:
                gpu = dict(
                    utilization_pct=n.nvmlDeviceGetUtilizationRates(self.device).gpu,
                    memory_bytes=n.nvmlDeviceGetMemoryInfo(self.device).used,
                    temperature_c=n.nvmlDeviceGetTemperature(self.device, n.NVML_TEMPERATURE_GPU),
                )
            except n.NVMLError:
                pass
        return dict(cpu_pct=round(cpu, 2), rss_bytes=rss, gpu=gpu, **self.cpu_sample(dt, cpu))

    def close(self) -> None:
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
