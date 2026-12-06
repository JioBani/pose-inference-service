import os
from dataclasses import dataclass

MAX_PIXELS = 108_000_000


def integer(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if not minimum <= value <= 2**63 - 1:
        raise ValueError(name)
    return value


def choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = os.getenv(name, default)
    if value not in allowed:
        raise ValueError(name)
    return value


def flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name, "1" if default else "0").lower()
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
    pixels: int
    body_bytes: int
    log_profile: str
    request_deadline: float
    receive_timeout: float
    model_timeout: float
    startup_timeout: float
    error_limit: int

    @classmethod
    def from_env(cls) -> "Config":
        config = cls(
            backend=choice("ENGINE", "real", ("real", "mock"))
            if "ENGINE" in os.environ
            else choice("BACKEND", "real", ("real", "fake")),
            precision=choice("PRECISION", "fp32", ("fp32", "det_fp16", "fp16")),
            threads=integer("CPU_THREADS", 4),
            batch=integer("BATCH_SIZE", 4),
            window=integer("BATCH_WAIT_MS", 0, 0) / 1000,
            capacity=integer("QUEUE_LIMIT", 4),
            deadline=integer("QUEUE_TIMEOUT_MS", 500) / 1000,
            policy=choice("QUEUE_POLICY", "lifo", ("fifo", "lifo")),
            receiving=integer("MAX_RECEIVING", 16),
            pixels=integer("MAX_IMAGE_PIXELS", MAX_PIXELS),
            body_bytes=integer("MAX_BODY_BYTES", 64 * 1024**2),
            log_profile=choice("LOG_PROFILE", "verbose", ("verbose", "normal")),
            request_deadline=integer("REQUEST_DEADLINE_MS", 10000) / 1000,
            receive_timeout=integer("RECEIVE_TIMEOUT_MS", 10000) / 1000,
            model_timeout=integer("MODEL_TIMEOUT_MS", 10000) / 1000,
            startup_timeout=integer("STARTUP_TIMEOUT_MS", 110000) / 1000,
            error_limit=integer("MODEL_ERROR_LIMIT", 3),
        )

        if config.policy == "lifo" and config.batch > config.capacity:
            raise ValueError("LIFO requires BATCH_SIZE <= QUEUE_LIMIT")
        if config.request_deadline > 10:
            raise ValueError("REQUEST_DEADLINE_MS exceeds 10000")
        return config


@dataclass(frozen=True)
class ModelOptions:
    layout: str
    det_fastpath: bool
    compare_boxes: bool
    fast_decode: bool
    sync_reduce: bool

    @classmethod
    def from_env(cls, precision: str = "fp32") -> "ModelOptions":
        layout = os.getenv("CHANNELS_LAST", "off").lower()
        if layout not in ("off", "det", "pose", "both"):
            raise ValueError("CHANNELS_LAST")
        return cls(
            layout,
            flag(
                "DET_FASTPATH",
                precision == "fp32" and not flag("SYNC_REDUCE") and "DET_CONFIG" not in os.environ,
            ),
            flag("DET_FASTPATH_COMPARE"),
            flag("POSE_DECODE_FAST", precision == "fp32"),
            flag("SYNC_REDUCE"),
        )
