import asyncio
from collections import deque
from math import ceil, isfinite
from time import monotonic

from admission import Admission, Busy, RetryBudget, retry_budget
from engine import Engine, FatalInferenceError, RealBackend
from metrics import Metrics
from pose_decode import DeviceError, ModelError
from timing import stages


class Batcher:
    def __init__(
        self,
        engine: Engine,
        queue: Admission,
        size: int,
        window: float,
        metrics: Metrics,
        model_timeout: float = 10,
    ):
        self.engine = engine
        self.queue = queue
        self.size = size
        self.window = window
        self.metrics = metrics
        self.state = "starting"
        self.drain_started = None
        self.last_infer = 0.0
        self.http_inflight = 0
        self.durations: deque[tuple[float, float]] = deque(maxlen=32)
        self.model_timeout = model_timeout
        self.shadow = None
        self.overlap = False
        self.active = False
        self.batch_number = 0
        self.predicted_rejections = 0

    @property
    def ready(self) -> bool:
        return self.accepting and self.drain_started is None

    @property
    def accepting(self) -> bool:
        return self.state == "ready"

    async def next_batch(self) -> dict:
        while True:
            self.queue.changed.clear()
            if not self.queue.pending:
                if self.shadow and self.shadow.pending and self.ready:
                    await self.shadow.run(self.engine, self.model_timeout)
                    continue
                await self.queue.changed.wait()
                continue
            oldest = next(iter(self.queue.pending.values()))
            remaining = oldest.arrival + self.window - asyncio.get_running_loop().time()
            if oldest.request_deadline <= monotonic() + max(remaining, 0):
                remaining = 0
            if len(self.queue.pending) < self.size and remaining > 0:
                try:
                    await asyncio.wait_for(self.queue.changed.wait(), remaining)
                except asyncio.TimeoutError:
                    pass
                continue
            selected = self.queue.take(self.size, self.estimate(monotonic()), self.batch_number)
            if selected:
                self.batch_number += 1
                return selected

    def estimate(self, now: float) -> float:
        while self.durations and now - self.durations[0][0] >= 60:
            self.durations.popleft()
        if not self.durations:
            return 0.0
        times = sorted(duration for _, duration in self.durations)
        return min(self.model_timeout, times[ceil(0.95 * len(times)) - 1])

    async def submit(
        self,
        body: bytearray | bytes,
        span: dict | None = None,
        request_deadline: float = float("inf"),
    ):
        if not self.accepting:
            raise Busy("not_ready")
        now = monotonic()
        if self.shadow and len(self.queue.pending) >= self.queue.capacity:
            self.shadow.last_busy = now
        remaining = request_deadline - now
        if remaining <= 0:
            raise Busy("deadline", "admission")
        probe = self.predicted_rejections >= 3
        if self.active and remaining < self.estimate(now) and not probe:
            self.predicted_rejections += 1
            raise Busy("deadline", "admission")
        direct = not self.active and len(self.queue.pending) < self.size
        reply = self.queue.admit(
            body,
            span,
            request_deadline,
            probe=probe,
            direct_batch=self.batch_number if direct else None,
        )
        self.predicted_rejections = 0
        if self.overlap and self.active:
            self.engine.offer_prefetch(body, reply)
        try:
            return await reply
        finally:
            self.queue.reject(reply, "shutdown")

    async def run(self) -> None:
        if self.state != "starting":
            return
        self.state = "ready"
        try:
            while True:
                jobs = await self.next_batch()
                self.metrics.aggregate.batches[min(len(jobs), 32)] += 1
                await self.dispatch(jobs)
        finally:
            self.state = "stopped"
            self.queue.close()

    @staticmethod
    def deliver(reply: asyncio.Future, prediction) -> None:
        if reply.done():
            return
        if isinstance(prediction, DeviceError):
            reply.set_exception(Busy("backend_error"))
        elif isinstance(prediction, Busy):
            reply.set_exception(prediction)
        else:
            reply.set_result(prediction)

    async def dispatch(self, jobs: dict) -> None:
        try:
            sample = {}
            for job in jobs.values():
                wait = (monotonic() - job.arrival) * 1000
                if job.span is not None:
                    job.span["queue"] = wait
            start = monotonic()
            if self.metrics.overload is not None:
                self.engine.batch_precision = self.metrics.overload.select(start)
            self.active = True
            replies = list(jobs)
            loop = asyncio.get_running_loop()

            deadlines = [job.request_deadline for job in jobs.values()]
            timers = [
                loop.call_at(deadline, self.deliver, reply, Busy("deadline", "execution"))
                for reply, deadline in zip(replies, deadlines, strict=True)
                if isfinite(deadline)
            ]

            def publish(index, prediction):
                loop.call_soon_threadsafe(self.deliver, replies[index], prediction)

            budget = retry_budget.set(RetryBudget(deadlines, self.estimate(start), publish))
            token = stages.set(sample)
            try:
                predictions = await self.engine.predict([job.body for job in jobs.values()])
            finally:
                self.active = False
                if not isinstance(self.engine, RealBackend):
                    self.metrics.model_batch(len(jobs), start)
                else:
                    # On a watchdog timeout the worker may still own this sample.
                    for n, stamp, events in (
                        sample.pop("_gpu_runs", []) if "predictions" in locals() else ()
                    ):
                        if events is None:
                            self.metrics.error("timing", "CUDAEventRecord")
                        self.metrics.model_batch(n, stamp, events)
                stages.reset(token)
                retry_budget.reset(budget)
                for timer in timers:
                    timer.cancel()
            # On timeout the executor may still own and mutate this sample.
            split = sample.pop("_oom_split", False)
            eligible = sample.pop("_guard_eligible", 0)
            redetected = sample.pop("_guard_rerun", 0)
            if eligible:
                self.metrics.guard_observe(monotonic(), eligible, redetected)
            for key, ms in sample.items():
                self.metrics.stage_observe(key, ms)
            for job in jobs.values():
                if job.span is not None:
                    job.span.update(sample)
            if len(predictions) != len(jobs):
                raise RuntimeError("model returned a different number of predictions")
        except Exception as exc:
            # Every promise in this batch needs a terminal result, including on fatal exit.
            self.metrics.error("model", type(exc).__name__)
            self.metrics.errors += 1
            self.metrics.last_error = type(exc).__name__
            for reply in jobs:
                if not reply.done():
                    reply.set_exception(Busy("backend_error"))
            if isinstance(exc, FatalInferenceError):
                raise
        else:
            if any(isinstance(row, dict) for row in predictions):
                end = monotonic()
                if self.metrics.overload is not None:
                    self.metrics.overload.completed(
                        end,
                        getattr(self.engine, "last_service_s", end - start),
                        size=len(jobs),
                        clean=not (split or redetected)
                        and all(isinstance(row, dict) for row in predictions),
                    )
                self.durations.append((end, end - start))
                self.metrics.slots.add(end, "cycle_us", (end - start) * 1e6)
                self.metrics.slots.add(end, "cycle_images", len(jobs))
                self.metrics.stage_observe("cycle_per_image", (end - start) * 1000 / len(jobs))
            for reply, prediction in zip(jobs, predictions, strict=True):
                if isinstance(prediction, (DeviceError, ModelError)):
                    kind = type(prediction).__name__
                    self.metrics.error("model", kind)
                    self.metrics.errors += 1
                    self.metrics.last_error = kind
                self.deliver(reply, prediction)
            if getattr(self.engine, "fatal_model_error", False):
                self.metrics.error("supervisor", "FatalInferenceError")
                raise FatalInferenceError(
                    "consecutive model failures"
                ) from self.engine.failure_cause
