import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

# OpenCV reads this once when its image codec library is loaded.
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = os.getenv("MAX_IMAGE_PIXELS", "16000000")

import cv2
import numpy as np


class Oversize:
    """An input exceeds the configured decoded image size."""


class FatalInferenceError(RuntimeError):
    """The model needs a fresh process before it can accept another batch."""


def jpeg_size(body):
    if not body.startswith(b"\xff\xd8"):
        return None
    offset = 2
    while offset + 4 <= len(body) and body[offset] == 255:
        offset += 1
        while offset < len(body) and body[offset] == 255:
            offset += 1
        if offset + 3 > len(body):
            break
        marker = body[offset]
        length = int.from_bytes(body[offset + 1:offset + 3], "big")
        if length < 2 or offset + 1 + length > len(body) or marker in (0xDA, 0xD9):
            break
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if length < 8:
                break
            height = int.from_bytes(body[offset + 4:offset + 6], "big")
            width = int.from_bytes(body[offset + 6:offset + 8], "big")
            return width, height
        offset += length + 1
    return None


def decode(body):
    size = jpeg_size(body)
    if size is None or 0 in size:
        return None
    if size[0] * size[1] > int(os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"]):
        return Oversize()
    try:
        return cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


class ImageBackend:
    def __init__(self, threads):
        cv2.setNumThreads(1)
        self.pool = ThreadPoolExecutor(threads)

    async def decode_batch(self, bodies):
        loop = asyncio.get_running_loop()
        return await asyncio.gather(*(loop.run_in_executor(self.pool, decode, b) for b in bodies))

    def close(self):
        self.pool.shutdown()


class FakeBackend(ImageBackend):
    def __init__(self, threads, startup, delay):
        super().__init__(threads)
        self.startup = startup
        self.delay = delay

    async def prepare(self):
        await asyncio.sleep(self.startup)

    async def predict(self, bodies):
        images = await self.decode_batch(bodies)
        await asyncio.sleep(self.delay)
        return [img if not isinstance(img, np.ndarray) else {
            "keypoints_2d": [[0, 0]] * 133,
            "keypoints_3d": [[0, 0, 0]] * 133,
        } for img in images]


class RealBackend(ImageBackend):
    def __init__(self, threads, precision, error_limit=3, timeout=10):
        super().__init__(threads)
        self.precision = precision
        self.worker = ThreadPoolExecutor(1)
        self.core = None
        self.error_limit = error_limit
        self.timeout = timeout
        self.consecutive_errors = 0

    def load(self):
        from pose_core import PoseCore

        core = PoseCore(self.precision)
        core.predict([np.zeros((480, 640, 3), dtype=np.uint8)])
        return core

    async def prepare(self):
        self.core = await asyncio.get_running_loop().run_in_executor(self.worker, self.load)

    async def predict(self, bodies):
        images = await self.decode_batch(bodies)
        valid = [i for i, img in enumerate(images) if isinstance(img, np.ndarray)]
        results = list(images)
        if valid:
            from pose_core import BatchTooLarge, service_predict

            work = asyncio.get_running_loop().run_in_executor(
                self.worker, service_predict, self.core.predict, [images[i] for i in valid], self.core.cuda)
            try:
                predictions = await asyncio.wait_for(work, self.timeout)
            except asyncio.TimeoutError as exc:
                raise FatalInferenceError("inference timeout") from exc
            except BatchTooLarge:
                raise
            except Exception as exc:
                self.consecutive_errors += 1
                if self.consecutive_errors >= self.error_limit:
                    raise FatalInferenceError("consecutive model failures") from exc
                raise
            self.consecutive_errors = 0
            for index, prediction in zip(valid, predictions, strict=True):
                results[index] = prediction
        return results

    def close(self):
        super().close()
        self.worker.shutdown()
