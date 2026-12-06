import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import monotonic
from typing import Protocol

import numpy as np
from admission import retry_budget
from config import flag
from pose_decode import (
    DeviceError,
    InvalidPrediction,
    ModelError,
    SingleImageOOM,
    device_error,
    error_location,
)
from preprocess import cv2, decode
from timing import active_stage


class FatalInferenceError(RuntimeError):
    pass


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
        try:
            return await asyncio.wait_for(self._predict(bodies), self.timeout)
        except asyncio.TimeoutError as exc:
            raise FatalInferenceError("inference timeout") from exc

    async def _predict(self, bodies: list) -> list:
        from pose_core import Prepared, service_predict

        with active_stage("decode"):
            if self.prefetch:
                images = await asyncio.gather(
                    *(b if isinstance(b, asyncio.Future) else self.start_input(b) for b in bodies)
                )
            else:
                images = await self.decode_batch(bodies)
        valid = [i for i, image in enumerate(images) if isinstance(image, (Prepared, np.ndarray))]
        if not valid:
            return self.check_rows(images)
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
            device_failure = isinstance(exc, self.core.cuda.OutOfMemoryError) or device_error(exc)
            if device_failure:
                self.consecutive_errors += 1
                if self.consecutive_errors >= self.error_limit:
                    raise FatalInferenceError("consecutive device failures") from exc
                raise
            predictions = [ModelError(error_location(exc))] * len(valid)
        large_oom = (
            len(valid) == len(images)
            and all(isinstance(p, SingleImageOOM) for p in predictions)
            and all(self.large_input(images[i]) for i in valid)
        )
        for index, prediction in zip(valid, predictions, strict=True):
            images[index] = prediction
        return self.check_rows(images, large_oom)

    @staticmethod
    def large_input(image) -> bool:
        from preprocess import Prepared

        pixels = image.image if isinstance(image, Prepared) else image
        return pixels.ndim >= 2 and pixels.shape[0] * pixels.shape[1] >= 24_000_000

    @property
    def fatal_model_error(self) -> bool:
        return self.consecutive_errors >= self.error_limit

    def check_rows(self, images: list, large_oom: bool = False) -> list:
        if any(isinstance(row, dict) for row in images):
            self.consecutive_errors = 0
            self.failure_cause = None
        elif (
            images
            and not large_oom
            and all(isinstance(row, (DeviceError, ModelError)) for row in images)
        ):
            self.consecutive_errors += 1
            self.failure_cause = images[0]
        return images

    def close(self) -> None:
        super().close()
        self.worker.shutdown(wait=False, cancel_futures=True)
