"""One opportunistic reference sample, executed by the batch consumer after HTTP delivery."""

import asyncio
import random
from collections import deque
from time import monotonic, time

import numpy as np


def image_errors(main, ref):
    means = []
    for key, dims, decimals, scale in (("keypoints_2d", 2, 2, 1), ("keypoints_3d", 3, 5, 1000)):
        a = np.asarray(main[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        if a.shape != (133, dims) or b.shape != a.shape:
            raise ValueError("shadow coordinate shape")
        error = float(np.linalg.norm(a - np.round(b, decimals), axis=1).mean() * scale)
        if not np.isfinite(error):
            raise ValueError("shadow nonfinite")
        means.append(error)
    return means


class Shadow:
    def __init__(self, config, metrics):
        self.config = config
        self.metrics = metrics
        self.starts = deque()
        self.pending = None
        self.disabled = False
        self.last_busy = float("-inf")
        self.stats = metrics.shadow
        self.stats.update(
            skipped_large=0,
            attempted=0,
            compared=0,
            errors=0,
            above_2d=0,
            above_3d=0,
            above_either=0,
            sum_2d_px=0.0,
            sum_3d_mm=0.0,
            cost_ms=0.0,
            gpu_stream_ms=0.0,
            peak_allocated_bytes=0,
            peak_extra_bytes=0,
        )

    def compare_boxes(self, main, ref, exceeded):
        if not hasattr(main, "box") or not hasattr(ref, "box"):
            return
        left, a = main.box
        right, b = ref.box

        def area(r):
            return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

        inter = area(
            [
                max(left[0], right[0]),
                max(left[1], right[1]),
                min(left[2], right[2]),
                min(left[3], right[3]),
            ]
        )
        union = area(left) + area(right) - inter
        iou = inter / union if union else float(left == right)
        corner = max(abs(x - y) for x, y in zip(left, right, strict=True))
        different = (
            iou < self.config.shadow_box_iou
            or corner > self.config.shadow_box_px
            or ((a is None) != (b is None))
        )
        cell = ("box_diff_" if different else "box_same_") + ("kp_over" if exceeded else "kp_ok")
        self.metrics.slots.add(monotonic(), "shadow." + cell)
        self.stats[cell] = self.stats.get(cell, 0) + 1
        for k, v in (
            ("iou", iou),
            ("corner_px", corner),
            ("score_delta", None if a is None or b is None else abs(a - b)),
        ):
            if v is not None:
                self.stats["sum_" + k] = self.stats.get("sum_" + k, 0) + v
        if exceeded:
            cases = self.stats.setdefault("box_cases", [])
            cases.append(
                dict(
                    seq=self.stats["attempted"],
                    unix=round(time(), 3),
                    size=main.image_size,
                    main=main.box,
                    ref=ref.box,
                )
            )
            del cases[:-20]

    def sample(self):
        return random.random() < self.config.shadow_rate

    def allowed(self, now):
        if self.disabled:
            return False
        while self.starts and self.starts[0] <= now - 60:
            self.starts.popleft()
        limit = self.config.shadow_max_per_min
        if now - self.last_busy < 30:
            limit = min(limit, self.config.shadow_max_per_min_busy)
        return len(self.starts) < limit

    def offer(self, batcher, body, row):
        if (
            not batcher.ready
            or self.pending
            or not self.allowed(monotonic())
            or (self.config.shadow_only_when_idle and (batcher.active or batcher.queue.pending))
        ):
            return
        width, height = getattr(row, "image_size", (0, 0))
        if width * height > getattr(self.config, "shadow_max_pixels", 409_600):
            self.stats["skipped_large"] += 1
            self.metrics.slots.add(monotonic(), "shadow.skipped_large")
            return
        self.pending = (body, row)
        batcher.queue.changed.set()

    async def run(self, engine, timeout):
        body, main = self.pending
        self.pending = None
        start = monotonic()
        if not self.allowed(start):
            return
        self.starts.append(start)
        s = self.stats
        s["attempted"] += 1
        try:
            ref, peak, before, gpu_ms = await asyncio.wait_for(engine.reference(body), timeout)
            if gpu_ms is None:
                self.metrics.error("shadow", "CUDAEventRecord")
            else:
                s["gpu_stream_ms"] += gpu_ms
            a, b = image_errors(main, ref)
            self.compare_boxes(main, ref, a > 3.5 or b > 25)
            s["compared"] += 1
            s["sum_2d_px"] += a
            s["sum_3d_mm"] += b
            s["above_2d"] += int(a > 3.5)
            s["above_3d"] += int(b > 25)
            s["above_either"] += int(a > 3.5 or b > 25)
            for key, value in (
                ("compared", 1),
                ("above_2d", int(a > 3.5)),
                ("above_3d", int(b > 25)),
                ("above_either", int(a > 3.5 or b > 25)),
                ("gpu_us", (gpu_ms or 0) * 1000),
            ):
                self.metrics.slots.add(monotonic(), "shadow." + key, value)
            s["peak_allocated_bytes"] = max(s["peak_allocated_bytes"], peak)
            s["peak_extra_bytes"] = max(s["peak_extra_bytes"], peak - before)
            for key in ("above_2d", "above_3d", "above_either"):
                s[key + "_share"] = s[key] / s["compared"]
        except asyncio.TimeoutError:
            self.disabled = True
            s["errors"] += 1
            s["disabled_after_timeout"] = True
            self.metrics.error("shadow", "TimeoutError")
            if hasattr(engine, "await_reference_release"):
                await engine.await_reference_release()
        except Exception as exc:
            s["errors"] += 1
            self.metrics.error("shadow", type(exc).__name__)
        finally:
            s["cost_ms"] += (monotonic() - start) * 1000
