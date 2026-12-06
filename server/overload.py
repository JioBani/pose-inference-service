import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import monotonic

from config import choice, flag, integer


@dataclass(frozen=True)
class DetectorPolicy:
    enabled: bool
    forced: str
    window: int
    quiet: int
    enter_ratio: float
    leave_ratio: float
    min_fp32: int
    min_fp16: int

    @classmethod
    def from_env(cls) -> "DetectorPolicy":
        enter = float(os.getenv("DET_FP16_ENTER_RATIO", "1.25"))
        leave = float(os.getenv("DET_FP16_EXIT_RATIO", "0.9"))
        if not (isfinite(enter) and 0 < leave < enter):
            raise ValueError("DET_FP16_EXIT_RATIO must be positive and below DET_FP16_ENTER_RATIO")
        window = integer("DET_FP16_WINDOW_S", 5)
        quiet = integer("DET_FP16_QUIET_S", 10)
        if max(window, quiet) > 300:
            raise ValueError("detector signal windows must be at most 300 seconds")
        return cls(
            flag("OVERLOAD_DET_FP16"),
            choice("FORCE_DET_PRECISION", "", ("", "fp32", "fp16")),
            window,
            quiet,
            enter,
            leave,
            integer("DET_FP16_MIN_FP32_S", 5, 0),
            integer("DET_FP16_MIN_FP16_S", 15, 0),
        )


class DetectorControl:
    def __init__(self, policy: DetectorPolicy, clock: Callable[[], float] = monotonic):
        self.policy = policy
        self.clock = clock
        self.changed = self.last_eviction = clock()
        self.half = False
        self.disabled = False
        self.capacity = 0.0
        self.samples = deque(maxlen=32)
        self.slots = [[-1, 0, 0] for _ in range(max(policy.window, policy.quiet) + 1)]

    def observe(self, *, eviction: bool = False) -> None:
        now = self.clock()
        second = int(now)
        if eviction:
            self.last_eviction = now
        slot = self.slots[second % len(self.slots)]
        if slot[0] != second:
            slot[:] = (second, 0, 0)
        slot[2 if eviction else 1] += 1

    def completed_fp32(self, successes: int, seconds: float) -> None:
        if not self.half and successes and seconds > 0:
            self.samples.append((successes, seconds))
            self.capacity = sum(n for n, _ in self.samples) / sum(t for _, t in self.samples)

    def signal(self, now: float) -> dict:
        end = int(now)
        window = self.policy.window
        received = 0
        evictions = []
        for second in range(end - window, end):
            stamp, count, dropped = self.slots[second % len(self.slots)]
            present = stamp == second and second >= 0
            received += count if present else 0
            evictions.append(dropped if present else 0)
        return dict(
            ingress_rps=received / window,
            evictions_by_second=evictions,
            seconds_since_eviction=now - self.last_eviction,
        )

    def select(self) -> str | None:
        """Return a reason only at an actual batch-boundary transition."""
        if self.disabled:
            return None
        now = self.clock()
        policy = self.policy
        if policy.forced:
            requested = policy.forced == "fp16"
            reason = "forced"
        else:
            if not policy.enabled or not self.capacity:
                return None
            stay = policy.min_fp16 if self.half else policy.min_fp32
            if now - self.changed < stay:
                return None
            signal = self.signal(now)
            rps = signal["ingress_rps"]
            if self.half:
                quiet = now - self.last_eviction >= policy.quiet
                requested = not (quiet or rps < policy.leave_ratio * self.capacity)
                reason = "no_evictions" if quiet else "low_ingress"
            else:
                requested = (
                    all(signal["evictions_by_second"]) and rps >= policy.enter_ratio * self.capacity
                )
                reason = "overload"
        if requested == self.half:
            return None
        self.changed, self.half = now, requested
        return reason

    def disable(self) -> None:
        self.disabled, self.half = True, False
        self.changed = self.clock()
