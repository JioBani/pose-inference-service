import os
from dataclasses import dataclass

from config import MAX_PIXELS

# OpenCV reads this once when its image codec library is loaded.
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_PIXELS)
try:
    limit = int(os.environ.get("MAX_IMAGE_PIXELS", MAX_PIXELS))
    if 0 < limit <= 2**63 - 1:
        os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(limit)
except ValueError:
    pass  # Config reports malformed settings before binding the HTTP port.

import cv2  # noqa: E402
import numpy as np  # noqa: E402


class Oversize:
    """An input exceeds the configured decoded image size."""


def jpeg_size(body: bytes | bytearray) -> tuple[int, int] | None:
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
        length = int.from_bytes(body[offset + 1 : offset + 3], "big")
        if length < 2 or offset + 1 + length > len(body) or marker in (0xDA, 0xD9):
            break
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if length < 8:
                break
            height = int.from_bytes(body[offset + 4 : offset + 6], "big")
            width = int.from_bytes(body[offset + 6 : offset + 8], "big")
            return width, height
        offset += length + 1
    return None


def decode(body: bytes | bytearray) -> np.ndarray | Oversize | None:
    size = jpeg_size(body)
    if size is None or 0 in size:
        return None
    if size[0] * size[1] > int(os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"]):
        return Oversize()
    try:
        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None and not body.endswith(b"\xff\xd9"):
            # The file decoder synthesizes a missing JPEG end marker at EOF.
            image = cv2.imdecode(
                np.frombuffer(body + b"\xff\xd9", dtype=np.uint8), cv2.IMREAD_COLOR
            )
        return image
    except cv2.error:
        return None


@dataclass
class Prepared:
    image: np.ndarray
    sample: dict
