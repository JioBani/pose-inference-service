import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import monotonic
from typing import Protocol

import numpy as np
from admission import retry_budget
from pose_decode import (
    DeviceError,
    ModelError,
    SingleImageOOM,
    device_error,
    error_location,
)
from preprocess import cv2, decode
from timing import active_stage, stages

REFERENCE_RECOVERY_S = 2.0


class FatalInferenceError(RuntimeError):
    pass


class Engine(Protocol):
    async def prepare(self) -> None: ...
    async def predict(self, bodies: list) -> list: ...
    def close(self) -> None: ...


class ImageBackend:
    def __init__(self, threads: int):
        cv2.setNumThreads(1)
        self.pool = ThreadPoolExecutor(threads)

    async def decode_batch(self, bodies: list) -> list:
        loop = asyncio.get_running_loop()
        submitted = monotonic()

        def run(body):
            wait = (monotonic() - submitted) * 1000
            return decode(body), wait

        results = await asyncio.gather(
            *(loop.run_in_executor(self.pool, run, body) for body in bodies)
        )
        sample = stages.get()
        if sample is not None and results:
            sample["decode_thread_wait"] = max(wait for _, wait in results)
        return [image for image, _ in results]

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class FakeBackend(ImageBackend):
    def __init__(self, threads: int, startup: float, delay: float):
        super().__init__(threads)
        self.startup = startup
        self.delay = delay

    async def prepare(self) -> None:
        await asyncio.sleep(self.startup)

    async def predict(self, bodies: list) -> list:
        with active_stage("decode"):
            images = await self.decode_batch(bodies)
        await asyncio.sleep(self.delay)
        return [
            dict(keypoints_2d=[[0, 0]] * 133, keypoints_3d=[[0, 0, 0]] * 133)
            if isinstance(image, np.ndarray)
            else image
            for image in images
        ]

    async def reference(self, body):
        rows = await self.predict([body])
        return rows[0], 0, 0, 0.0


class RealBackend(ImageBackend):
    def __init__(self, threads: int, error_limit: int = 3, timeout: float = 10):
        super().__init__(threads)
        self.worker = ThreadPoolExecutor(1)
        self.core = None
        self.batch_precision = None
        self.last_service_s = 0.0
        self.error_limit = error_limit
        self.timeout = timeout
        self.consecutive_errors = 0
        self.failure_cause = None
        self.prefetch = None
        self.prefetch_counts = Counter(hit=0, miss=0)
        self.reference_work = None
        self.graph_config = None

    def offer_prefetch(self, body, reply):
        if self.prefetch is not None:
            return

        submitted = monotonic()
        times = {}
        self.prefetch_times = times

        def prepare():
            try:
                begun = monotonic()
                image = decode(body)
                decoded = monotonic()
                sample = (
                    self.core.prefetch_transform(dict(img=image, img_id=0))
                    if isinstance(image, np.ndarray)
                    else None
                )
                times.update(
                    decode=(decoded - begun) * 1000,
                    preprocess=(monotonic() - decoded) * 1000,
                    decode_thread_wait=(begun - submitted) * 1000,
                )
                return image, sample
            except Exception:
                # Only a selected row may enter the normal error accounting path.
                return None

        future = asyncio.get_running_loop().run_in_executor(self.pool, prepare)
        entry = (body, future)
        self.prefetch = entry

        def discard(_):
            if reply.done() and future.done() and self.prefetch is entry:
                self.prefetch = None

        reply.add_done_callback(discard)
        future.add_done_callback(discard)

    def load(self):
        from pose_core import PoseCore

        start = monotonic()
        core = PoseCore()
        loaded = monotonic()
        warmup = core.predict([np.zeros((480, 640, 3), dtype=np.uint8)])
        if len(warmup) != 1 or not isinstance(warmup[0], dict):
            raise ModelError("warmup returned an invalid prediction")
        self.startup_ms = dict(load=(loaded - start) * 1000, warmup=(monotonic() - loaded) * 1000)
        if self.graph_config is not None:
            from cuda_graphs import prepare_graphs

            try:
                self.graph_report = prepare_graphs(
                    core, self.graph_config, start + self.graph_config.startup_timeout
                )
            except Exception as exc:
                self.graph_report = {"fallback": type(exc).__name__[:32]}
        return core

    async def prepare(self) -> None:
        self.core = await asyncio.get_running_loop().run_in_executor(self.worker, self.load)

    async def predict(self, bodies: list) -> list:
        # A cancelled shadow coroutine cannot cancel a running executor call.
        # The HTTP timers remain active while the reference owns this device.
        if self.reference_work is not None:
            await self.await_reference_release(self.timeout + REFERENCE_RECOVERY_S)
            self.reference_work = None
        try:
            started = monotonic()
            result = await asyncio.wait_for(self._predict(bodies), self.timeout)
            self.last_service_s = monotonic() - started
            return result
        except asyncio.TimeoutError as exc:
            raise FatalInferenceError("inference timeout") from exc

    async def await_reference_release(self, seconds=REFERENCE_RECOVERY_S):
        if self.reference_work is not None and not self.reference_work.done():
            done, _ = await asyncio.wait({self.reference_work}, timeout=seconds)
            if not done:
                raise FatalInferenceError("inference device still occupied after shadow timeout")

    async def _predict(self, bodies: list) -> list:
        from pose_core import prepared_detector, service_predict

        prepared = None
        if self.prefetch is not None:
            body, future = self.prefetch
            if len(bodies) == 1 and bodies[0] is body:
                try:
                    times = self.prefetch_times
                    prepared = await asyncio.shield(future)
                    if prepared is not None and stages.get() is not None:
                        stages.get().update(times)
                finally:
                    if future.done():
                        self.prefetch = None
            elif future.done():
                self.prefetch = None
        self.prefetch_counts["hit" if prepared is not None else "miss"] += 1
        with active_stage("decode"):
            images = [prepared[0]] if prepared is not None else await self.decode_batch(bodies)
        valid = [i for i, image in enumerate(images) if isinstance(image, np.ndarray)]
        if not valid:
            self.record_batch(images, images)
            return images
        device_cause = None
        token = prepared_detector.set(prepared)
        submitted = monotonic()

        precision = self.batch_precision

        def timed_predict(*args):
            if precision is not None:
                self.core.set_precision(precision)
            context = stages.get()
            if context is not None:
                context["worker_wait"] = (monotonic() - submitted) * 1000
            return service_predict(*args)

        try:
            predictions = await asyncio.get_running_loop().run_in_executor(
                self.worker,
                copy_context().run,
                timed_predict,
                self.core.predict,
                [images[i] for i in valid],
                self.core.cuda,
                retry_budget.get(),
                valid,
            )
        except Exception as exc:
            if isinstance(exc, self.core.cuda.OutOfMemoryError) or device_error(exc):
                device_cause = exc
                failure = DeviceError(error_location(exc))
            else:
                failure = ModelError(error_location(exc))
            predictions = [failure] * len(valid)
        finally:
            prepared_detector.reset(token)
        rows = images.copy()
        for index, prediction in zip(valid, predictions, strict=True):
            rows[index] = prediction
        self.record_batch(images, rows, device_cause)
        del device_cause  # A recoverable CUDA traceback references this frame and its images.
        return rows

    async def reference(self, body):
        def run():
            cuda = self.core.cuda
            image = decode(body)
            if not isinstance(image, np.ndarray):
                raise ValueError("reference JPEG decode")
            try:
                before = cuda.memory_allocated()
                cuda.reset_peak_memory_stats()
                start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
                start.record()
            except Exception:
                start = None
            result = self.core.reference(image)
            if start is not None:
                try:
                    end.record()
                    end.synchronize()
                    return (
                        result,
                        int(cuda.max_memory_allocated()),
                        int(before),
                        start.elapsed_time(end),
                    )
                except Exception:
                    pass
            return result, 0, 0, None

        self.reference_work = asyncio.get_running_loop().run_in_executor(self.worker, run)
        self.reference_work.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        return await asyncio.shield(self.reference_work)

    @staticmethod
    def input_pixels(image) -> int:
        return image.shape[0] * image.shape[1] if image.ndim >= 2 else 0

    @property
    def fatal_model_error(self) -> bool:
        return self.consecutive_errors >= self.error_limit

    def record_batch(self, images: list, rows: list, device_cause: Exception | None = None) -> None:
        if any(isinstance(row, dict) for row in rows):
            self.consecutive_errors = 0
            self.failure_cause = None
            return
        for image, row in zip(images, rows, strict=True):
            if isinstance(row, SingleImageOOM) and self.input_pixels(image) >= 24_000_000:
                continue
            if isinstance(row, (DeviceError, ModelError)):
                self.consecutive_errors += 1
                # Keep the original CUDA traceback only when the supervisor will exit.
                self.failure_cause = (
                    device_cause if device_cause and self.fatal_model_error else row
                )
                return

    def close(self) -> None:
        super().close()
        self.worker.shutdown(wait=False, cancel_futures=True)
