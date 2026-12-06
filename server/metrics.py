import asyncio
import json
import sys
import time
from collections import Counter, defaultdict, deque

import numpy as np
from native_log import NativeLog
from telemetry import Resources, identity


class Metrics:
    def __init__(self, profile: str = "normal", backend: str = "fake", stream=None):
        self.native = NativeLog()
        self.backend = backend
        self.profile = profile
        self.identity = identity()
        self.stream = stream if stream is not None else sys.stdout
        self.resources = Resources(backend == "real")
        self.emitted: deque = deque()
        self.slow: list = []
        self.stages = defaultdict(list)
        self.waits: list = []
        self.loop_lags: list[float] = []
        self.timeouts: Counter = Counter()
        self.error_counts: Counter = Counter()
        self.http_errors: Counter = Counter()
        self.statuses: Counter = Counter()
        self.received = 0
        self.latencies: list[float] = []
        self.rejected: Counter[str] = Counter()
        self.sizes: list[int] = []
        self.cancelled = 0
        self.fp32_b4_seconds = []
        self.errors = 0
        self.last_error: str | None = None
        self.calibration = None
        self.control = None
        self.transition_logs = set()
        self.transition_order = asyncio.Lock()

    def detector_transition(self, mode, reason, sticky, capacity, batch_id):
        changed = time.time()
        signal = self.control.signal(self.control.changed) if self.control else {}

        async def emit():
            async with self.transition_order:
                await self.event(
                    "detector_precision",
                    unix_s=changed,
                    mode=mode,
                    reason=reason,
                    sticky=sticky,
                    batch_id=batch_id,
                    fp32_capacity_rps=capacity,
                    **signal,
                )

        task = asyncio.create_task(emit())
        self.transition_logs.add(task)
        task.add_done_callback(self.transition_logs.discard)

    async def event(self, event: str, **fields) -> None:
        # All emitters share one rolling window, including shutdown and startup errors.
        while len(self.emitted) == 2:
            remaining = self.emitted[0] + 1 - time.monotonic()
            if remaining <= 0:
                self.emitted.popleft()
            else:
                await asyncio.sleep(remaining)
        print(
            json.dumps(dict(**self.identity, event=event, **fields), separators=(",", ":")),
            file=self.stream,
            flush=True,
        )
        self.emitted.append(time.monotonic())

    def error(self, location: str, kind: str) -> None:
        self.error_counts[f"{location}.{kind}"] += 1

    def finished(self, rid: str, status: int, span: dict) -> None:
        ms = round((time.monotonic() - span["start"]) * 1000, 2)
        self.statuses[str(status)] += 1
        if status == 200:
            self.latencies.append(ms)
        if self.profile == "verbose":
            detail = {k: round(v, 2) for k, v in span.items() if k != "start"}
            self.slow.append(dict(ms=ms, request_id=rid[:96], status=status, stages_ms=detail))
            self.slow.sort(key=lambda row: row["ms"], reverse=True)
            del self.slow[3:]

    def summary(self, depth: int) -> dict:
        p50, p95 = (
            np.percentile(self.latencies, [50, 95]).round(2).tolist()
            if self.latencies
            else (None, None)
        )
        reasons = (
            "not_ready",
            "receiving_full",
            "queue_full",
            "evicted",
            "deadline",
            "backend_error",
            "shutdown",
        )
        row = dict(
            target=self.identity["target"],
            backend=self.backend,
            end_unix=time.time(),
            received=self.received,
            cancelled=self.cancelled,
            fp32_b4_samples=len(self.calibration.samples) if self.calibration else 0,
            fp32_b4_ready=bool(self.calibration and self.calibration.ready),
            fp32_capacity_rps=self.calibration.capacity if self.calibration else 0.0,
            fp32_b4=dict(
                batches=len(self.fp32_b4_seconds),
                images=4 * len(self.fp32_b4_seconds),
                inference_s=sum(self.fp32_b4_seconds),
            ),
            success=len(self.latencies),
            rejected=sum(self.rejected.values()),
            rejected_by_reason={r: self.rejected[r] for r in reasons},
            queue=depth,
            batch_mean=sum(self.sizes) / len(self.sizes) if self.sizes else None,
            backend_errors=self.errors,
            last_backend_error=self.last_error,
            p50_ms=p50,
            p95_ms=p95,
        )

        def percentiles(values, levels=(50, 95)):
            samples = (
                np.percentile(values, levels).round(2).tolist() if values else [None] * len(levels)
            )
            return {f"p{level}": value for level, value in zip(levels, samples)}

        row.update(
            native=self.native.snapshot(),
            http_status=dict(self.statuses),
            rejected_all_by_reason=dict(self.rejected + self.http_errors),
            timeouts=dict(self.timeouts),
            queue_wait_ms=percentiles(self.waits),
            loop_lag_ms={
                **percentiles(self.loop_lags, (50, 95, 99)),
                "max": max(self.loop_lags, default=None),
            },
            batch_histogram=dict(Counter(self.sizes)),
            stage_ms={
                k: percentiles(self.stages[k])
                for k in ("decode", "detector", "pose", "postprocess")
            },
            errors_by_location_type=dict(self.error_counts),
            **self.resources.sample(),
        )
        if self.profile == "verbose":
            row["slowest"] = self.slow.copy()
        for samples in (
            self.fp32_b4_seconds,
            self.waits,
            self.loop_lags,
            self.stages,
            self.error_counts,
            self.timeouts,
            self.slow,
            self.statuses,
            self.http_errors,
        ):
            samples.clear()
        self.received = self.cancelled = self.errors = 0
        self.last_error = None
        self.latencies.clear()
        self.rejected.clear()
        self.sizes.clear()
        return row

    async def report(self, queue) -> None:
        interval = 10 if self.profile == "verbose" else 30
        due = time.monotonic() + interval
        while True:
            start = time.monotonic()
            await asyncio.sleep(0.2)
            now = time.monotonic()
            self.loop_lags.append(round(max(0, now - start - 0.2) * 1000, 2))
            if now < due:
                continue
            due = now + interval
            row = self.summary(len(queue.pending))
            row.pop("target")
            await self.event("summary", **row)

    def close(self) -> None:
        self.resources.close()
