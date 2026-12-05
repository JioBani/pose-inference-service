import os
from dataclasses import dataclass


def integer(name: str, default: int, minimum: int = 1) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(name)
    return value


def choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = os.getenv(name, default)
    if value not in allowed:
        raise ValueError(name)
    return value


def flag(name: str) -> bool:
    value = os.getenv(name, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(name)
    return value in ("1", "true")


@dataclass(frozen=True)
class Config:
    backend: str
    precision: str
    threads: int
    batch: int
    window: float
    capacity: int
    deadline: float
    policy: str
    receiving: int
    body_bytes: int
    log_profile: str
    request_deadline: float
    receive_timeout: float
    model_timeout: float
    startup_timeout: float
    error_limit: int

    @classmethod
    def from_env(cls) -> "Config":
        integer("MAX_IMAGE_PIXELS", 16000000)
        return cls(
            backend=choice("ENGINE", "real", ("real", "mock"))
            if "ENGINE" in os.environ
            else choice("BACKEND", "fake", ("real", "fake")),
            precision=choice("PRECISION", "fp32", ("fp32", "det_fp16", "fp16")),
            threads=integer("CPU_THREADS", 4),
            batch=integer("BATCH_SIZE", 4),
            window=integer("BATCH_WAIT_MS", 4, 0) / 1000,
            capacity=integer("QUEUE_LIMIT", 64),
            deadline=integer("QUEUE_TIMEOUT_MS", 500) / 1000,
            policy=choice("QUEUE_POLICY", "fifo", ("fifo", "lifo")),
            receiving=integer("MAX_RECEIVING", 16),
            body_bytes=integer("MAX_BODY_BYTES", 16 * 1024**2),
            log_profile=choice("LOG_PROFILE", "verbose", ("verbose", "normal")),
            request_deadline=integer("REQUEST_DEADLINE_MS", 10000) / 1000,
            receive_timeout=integer("RECEIVE_TIMEOUT_MS", 10000) / 1000,
            model_timeout=integer("MODEL_TIMEOUT_MS", 10000) / 1000,
            startup_timeout=integer("STARTUP_TIMEOUT_MS", 110000) / 1000,
            error_limit=integer("MODEL_ERROR_LIMIT", 3),
        )


@dataclass(frozen=True)
class ModelOptions:
    layout: str
    det_fastpath: bool
    compare_boxes: bool
    fast_decode: bool
    sync_reduce: bool

    @classmethod
    def from_env(cls) -> "ModelOptions":
        layout = os.getenv("CHANNELS_LAST", "off").lower()
        if layout not in ("off", "det", "pose", "both"):
            raise ValueError("CHANNELS_LAST")
        return cls(
            layout,
            flag("DET_FASTPATH"),
            flag("DET_FASTPATH_COMPARE"),
            flag("POSE_DECODE_FAST"),
            flag("SYNC_REDUCE"),
        )
