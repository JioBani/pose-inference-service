"""Batch-boundary precision selection. Only the HTTP event loop updates this state."""

from collections import deque
from math import floor, isfinite

from config import OverloadOptions

ENTRY_QFULL_MS = {1: 250, 4: 150, 8: 75}


class OverloadSwitch:
    def __init__(
        self,
        capacity,
        origin,
        trial=False,
        options=OverloadOptions(),
        *,
        batch_size=1,
        queue_limit=2,
    ):
        self.batch_size = batch_size
        self.queue_limit = queue_limit
        self.entry_qfull_ms = options.entry_qfull_ms or ENTRY_QFULL_MS[batch_size]
        self.fp32_ratio = options.projection_ratio(batch_size)
        self.minimum_samples = 32 if batch_size == 1 else 8
        self.options = options
        self.capacity = capacity
        self.origin = origin
        self.trial = trial
        self.mode = "fp32"
        self.changed = self.last = origin
        self.depth = 0
        self.second = 0
        self.history = deque(maxlen=90 if trial else 19)
        self.samples = {"fp32": {}, "overload": {}}
        self.ema = {"fp32": {}, "overload": {}}
        self.transitions = deque(maxlen=256)
        self.transition_count = 0
        self.dwell = {"fp32": 0.0, "overload": 0.0}
        self.current = self.bucket()

    @staticmethod
    def bucket():
        return dict(arrivals=0, ok=0, evicted=0, empty_s=0.0, full_s=0.0)

    def integrate(self, end):
        duration = end - self.last
        if self.depth == 0:
            self.current["empty_s"] += duration
        elif self.depth == self.queue_limit:
            self.current["full_s"] += duration
        self.last = end

    @property
    def fp32_samples(self):
        return self.samples["fp32"].get(self.batch_size, 0)

    @property
    def t32_ema_s(self):
        return self.ema["fp32"].get(self.batch_size)

    def close_second(self, boundary):
        row = self.current
        rate = None
        if len(self.history) >= 4:
            rate = (sum(self.history[-i]["arrivals"] for i in range(1, 5)) + row["arrivals"]) / 5
        if not self.options.rate_gate and self.fp32_samples >= self.minimum_samples:
            estimate, source = self.t32_ema_s, "ema"
        elif self.capacity:
            estimate, source = 1 / self.capacity, "env"
        elif (
            self.batch_size > 1
            and not self.options.rate_gate
            and self.batch_size in self.ema["overload"]
        ):
            estimate = self.ema["overload"][self.batch_size] * self.fp32_ratio
            source = "overload_ratio"
        else:
            estimate, source = None, None
        self.history.append(
            dict(
                event="queue_second",
                monotonic_s=boundary,
                **row,
                mean_arrival_rps_5s=rate,
                t32_ema_s=self.t32_ema_s,
                fp32_samples=self.fp32_samples,
                u32_source=source,
                projected_image_s=estimate,
                u32=rate * estimate if rate is not None and estimate is not None else None,
            )
        )

    def completed(self, now, service_s, size=1, clean=True):
        if now < self.origin:
            return
        self.count("ok", now)
        if clean and 1 <= size <= self.batch_size and isfinite(service_s) and service_s > 0:
            counts, means = self.samples[self.mode], self.ema[self.mode]
            counts[size] = counts.get(size, 0) + 1
            per_image = service_s / size
            previous = means.get(size, per_image)
            means[size] = previous + (per_image - previous) / 8

    def advance(self, now):
        if now <= self.last:
            return
        second = floor(now - self.origin)
        # After a long idle interval, skip rows older than the retained horizon.
        if second - self.second > self.history.maxlen:
            self.second = second - self.history.maxlen
            self.last = self.origin + self.second
            self.history.clear()
            self.current = self.bucket()
        while self.second < second:
            self.second += 1
            boundary = self.origin + self.second
            self.integrate(boundary)
            self.close_second(boundary)
            self.current = self.bucket()
        self.integrate(now)

    def depth_changed(self, depth, now):
        self.advance(now)
        self.depth = depth

    def count(self, event, now):
        if now >= self.origin:
            self.advance(now)
            self.current[event] += 1

    def precision(self, mode):
        if mode == "fp32":
            return dict(mode=mode, det_precision="fp32", pose_precision="fp32", tf32=False)
        opts = self.options
        return dict(
            mode=mode,
            det_precision=opts.det_precision,
            pose_precision=opts.pose_precision,
            tf32=opts.tf32,
        )

    def select(self, now):
        self.advance(now)
        current = self.mode
        dwell = now - self.changed
        if (
            (self.options.rate_gate and not self.capacity)
            or len(self.history) < 5
            or dwell < (5 if current == "fp32" else 15)
        ):
            return current
        rows = list(self.history)[-5:]
        rate = sum(r["arrivals"] for r in rows) / 5
        if current == "fp32":
            if (self.options.rate_gate and rate < 1.10 * self.capacity) or any(
                r["full_s"] < self.entry_qfull_ms / 1000 for r in rows
            ):
                return current
            mode = "overload"
        else:
            if (self.options.rate_gate and rate >= 0.95 * self.capacity) or any(
                r["empty_s"] < 0.75 for r in rows
            ):
                return current
            if not self.options.rate_gate:
                recent = list(self.history)[-15:]
                if len(recent) != 15 or recent[0]["monotonic_s"] - 1 < self.changed:
                    return current
                estimated_quiet = all(
                    row["u32"] is not None and row["u32"] < 0.95 for row in recent
                )
                idle_probe = self.batch_size > 1 and all(
                    row["u32"] is None and row["empty_s"] >= 0.75 for row in recent
                )
                if not (estimated_quiet or idle_probe):
                    return current
            mode = "fp32"
        self.dwell[current] += dwell
        self.mode, self.changed = mode, now
        self.transition_count += 1
        self.transitions.append(
            dict(
                event="precision_switch",
                monotonic_s=now,
                previous_dwell_s=dwell,
                **self.precision(mode),
            )
        )
        return mode

    def snapshot(self, now):
        self.advance(now)
        dwell = self.dwell.copy()
        dwell[self.mode] += max(0, now - self.changed)
        return dict(
            trial_start=dict(
                event="trial_start",
                monotonic_s=self.origin,
                capacity_rps=self.capacity,
                rate_gate=self.options.rate_gate,
                overload_det_precision=self.options.det_precision,
                overload_pose_precision=self.options.pose_precision,
                overload_tf32=self.options.tf32,
                det_guard_delta=self.options.det_guard_delta,
                batch_size=self.batch_size,
                queue_limit=self.queue_limit,
                minimum_fp32_batches=self.minimum_samples,
                entry_qfull_ms=self.entry_qfull_ms,
                fp32_ratio=self.fp32_ratio,
                **self.precision("fp32"),
            ),
            service_ema_by_size={k: v.copy() for k, v in self.ema.items()},
            samples_by_size={k: v.copy() for k, v in self.samples.items()},
            queue_second=list(self.history),
            precision_switch=list(self.transitions),
            mode=self.mode,
            changed_monotonic_s=self.changed,
            dwell_s=dwell,
            transition_count=self.transition_count,
            transitions_omitted=self.transition_count - len(self.transitions),
        )
