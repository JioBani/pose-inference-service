import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import monotonic
from typing import Protocol

import numpy as np
from admission import Busy, retry_budget
from config import flag
from pose_decode import (
    DeviceError,
    InvalidPrediction,
    ModelError,
    SingleImageOOM,
    device_error,
    error_location,
)
from preprocess import Prepared, cv2, decode
from timing import active_stage


class FatalInferenceError(RuntimeError):
    pass


def try_half(core, images):
    core.adaptive_half = True
    try:
        rows = core.predict(images)
        if len(rows) != len(images):
            raise ModelError("FP16 batch size mismatch")
        for row in rows:
            if isinstance(row, Exception):
                raise row
            if not all(np.isfinite(row[key]).all() for key in ("keypoints_2d", "keypoints_3d")):
                raise FloatingPointError("nonfinite prediction")
        return rows, None
    except Exception as exc:
        reason = type(exc).__name__
        oom = isinstance(exc, core.cuda.OutOfMemoryError)
    finally:
        core.adaptive_half = False
    if oom:
        core.cuda.empty_cache()
    return None, reason


class Engine(Protocol):
    async def prepare(self) -> None: ...
    async def predict(self, bodies: list) -> list: ...
    def close(self) -> None: ...


class ImageBackend:
    prefetch = False

    def __init__(self, threads: int):
        cv2.setNumThreads(1)
        self.pool = ThreadPoolExecutor(threads)

    async def decode_batch(self, bodies: list) -> list:
        loop = asyncio.get_running_loop()
        return await asyncio.gather(
            *(loop.run_in_executor(self.pool, decode, body) for body in bodies)
        )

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


class RealBackend(ImageBackend):
    def __init__(self, threads: int, precision: str, error_limit: int = 3, timeout: float = 10):
        super().__init__(threads)
        self.prefetch = flag("PIPELINE_PREFETCH")
        self.precision = precision
        self.worker = ThreadPoolExecutor(1)
        self.core = None
        self.error_limit = error_limit
        self.timeout = timeout
        self.consecutive_errors = 0
        self.failure_cause = None
        self.control = None
        self.on_transition = None

    def load(self):
        from pose_core import PoseCore

        start = monotonic()
        core = PoseCore(self.precision)
        loaded = monotonic()
        warmup = core.predict([np.zeros((480, 640, 3), dtype=np.uint8)])
        if len(warmup) != 1 or not isinstance(warmup[0], dict):
            raise ModelError("warmup returned an invalid prediction")
        self.startup_ms = dict(load=(loaded - start) * 1000, warmup=(monotonic() - loaded) * 1000)
        return core

    async def prepare(self) -> None:
        self.core = await asyncio.get_running_loop().run_in_executor(self.worker, self.load)

    def start_input(self, body: bytes | bytearray) -> asyncio.Future:
        def prepare_one():
            image = decode(body)
            if not isinstance(image, np.ndarray):
                return image
            try:
                return self.core.prepare_images([image])[0]
            except InvalidPrediction as exc:
                return exc
            except (ValueError, RuntimeError, cv2.error) as exc:
                return ModelError(error_location(exc))

        return asyncio.get_running_loop().run_in_executor(self.pool, prepare_one)

    async def predict(self, bodies: list) -> list:
        control = self.control
        start = monotonic()
        if control:
            reason = control.select()
            if reason:
                self.on_transition(
                    "fp16" if control.half else "fp32", reason, False, control.capacity
                )
        use_half = bool(control and control.half)
        try:
            rows = await asyncio.wait_for(self._predict(bodies), self.timeout)
        except asyncio.TimeoutError as exc:
            raise FatalInferenceError("inference timeout") from exc
        if control and not use_half:
            control.completed_fp32(sum(isinstance(row, dict) for row in rows), monotonic() - start)
        return rows

    async def _predict(self, bodies: list) -> list:
        from pose_core import service_predict

        with active_stage("decode"):
            if self.prefetch:
                images = await asyncio.gather(
                    *(b if isinstance(b, asyncio.Future) else self.start_input(b) for b in bodies)
                )
            else:
                images = await self.decode_batch(bodies)
        valid = [i for i, image in enumerate(images) if isinstance(image, (Prepared, np.ndarray))]
        if not valid:
            self.record_batch(images, images)
            return images
        if self.control and self.control.half:
            half_start = monotonic()
            predictions, reason = await asyncio.get_running_loop().run_in_executor(
                self.worker, copy_context().run, try_half, self.core, [images[i] for i in valid]
            )
            if reason is None:
                for index, row in zip(valid, predictions, strict=True):
                    images[index] = row
                self.record_batch(images, images)
                return images
            self.control.disable()
            self.on_transition("fp32", reason, True, self.control.capacity)
            budget = retry_budget.get()
            if budget:
                now = monotonic()
                estimate = max(budget.estimate, now - half_start)
                eligible = []
                for i in valid:
                    remaining = budget.deadlines[i] - now
                    if remaining <= 0 or remaining < estimate:
                        images[i] = Busy("deadline")
                        budget.publish(i, images[i])
                    else:
                        eligible.append(i)
                valid = eligible
                if not valid:
                    self.record_batch(images, images)
                    return images
        device_cause = None
        try:
            predictions = await asyncio.get_running_loop().run_in_executor(
                self.worker,
                copy_context().run,
                service_predict,
                self.core.predict,
                [images[i] for i in valid],
                self.core.cuda,
                retry_budget.get(),
                valid,
            )
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            self.core.cuda.OutOfMemoryError,
        ) as exc:
            if isinstance(exc, self.core.cuda.OutOfMemoryError) or device_error(exc):
                device_cause = exc
                failure = DeviceError(error_location(exc))
            else:
                failure = ModelError(error_location(exc))
            predictions = [failure] * len(valid)
        rows = images.copy()
        for index, prediction in zip(valid, predictions, strict=True):
            rows[index] = prediction
        self.record_batch(images, rows, device_cause)
        del device_cause  # A recoverable CUDA traceback references this frame and its images.
        return rows

    @staticmethod
    def input_pixels(image) -> int:
        pixels = image.image if isinstance(image, Prepared) else image
        return pixels.shape[0] * pixels.shape[1] if pixels.ndim >= 2 else 0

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
