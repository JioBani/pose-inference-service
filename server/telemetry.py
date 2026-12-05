import json
import os
import socket
import time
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
                instance=task.get("ContainerInstanceARN") or task.get("EC2InstanceId"),
            )
        except (OSError, URLError, ValueError, KeyError):
            pass
    return target


class Resources:
    def __init__(self, use_gpu: bool):
        self.previous = time.monotonic(), time.process_time()
        self.nvml = self.device = None
        if use_gpu:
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
                return
            self.nvml, self.device = pynvml, device

    def sample(self) -> dict:
        now = time.monotonic(), time.process_time()
        cpu = 100 * (now[1] - self.previous[1]) / max(now[0] - self.previous[0], 1e-9)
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
        return dict(cpu_pct=round(cpu, 2), rss_bytes=rss, gpu=gpu)

    def close(self) -> None:
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
