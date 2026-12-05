from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

stages: ContextVar[dict[str, float] | None] = ContextVar("batch_stages", default=None)
_NAMES = {
    "det_pipeline": "detector",
    "det_test_step_including_data_preprocessor": "detector",
    "select_boxes": "detector",
    "pose_pipeline": "pose",
    "pose_test_step_including_data_preprocessor": "pose",
    "postprocess": "postprocess",
    "decode": "decode",
}


@contextmanager
def active_stage(name: str) -> Iterator[None]:
    sample = stages.get()
    if sample is None or name not in _NAMES:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        key = _NAMES[name]
        sample[key] = sample.get(key, 0) + (perf_counter() - start) * 1000
