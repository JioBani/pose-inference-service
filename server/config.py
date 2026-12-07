import os
import re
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


def probability(name: str) -> float:
    try:
        value = float(os.getenv(name, "0"))
    except ValueError:
        raise ValueError(name) from None
    if not 0 <= value <= 1:
        raise ValueError(name)
    return value


def group_id() -> str:
    value = os.getenv("GROUP_ID", "default")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", value):
        raise ValueError("GROUP_ID")
    return value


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
    pipeline_overlap: bool = False
    aggregate_interval: int = 30
    shadow_box_iou: float = 0.98
    shadow_box_px: float = 2.0
    shadow_max_pixels: int = 409_600
    shadow_rate: float = 0
    shadow_max_per_min: int = 150
    shadow_max_per_min_busy: int = 25
    shadow_only_when_idle: bool = True

    @classmethod
    def from_env(cls) -> "Config":
        config = cls(
            backend="real"
            if os.getenv("ENGINE") == "real"
            else choice("BACKEND", "real", ("real", "fake")),
            precision=choice("PRECISION", "fp32", ("fp32",)),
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
            pipeline_overlap=flag("PIPELINE_OVERLAP"),
            aggregate_interval=integer("AGGREGATE_INTERVAL_S", 30, 30),
            shadow_box_iou=float(os.getenv("SHADOW_BOX_IOU", "0.98")),
            shadow_box_px=float(os.getenv("SHADOW_BOX_PX", "2")),
            shadow_max_pixels=integer("SHADOW_MAX_PIXELS", 409_600),
            shadow_rate=probability("SHADOW_RATE"),
            shadow_max_per_min=integer("SHADOW_MAX_PER_MIN", 150),
            shadow_max_per_min_busy=integer("SHADOW_MAX_PER_MIN_BUSY", 25, 0),
            shadow_only_when_idle=flag("SHADOW_ONLY_WHEN_IDLE", True),
            error_limit=integer("MODEL_ERROR_LIMIT", 3),
        )

        if not 0 <= config.shadow_box_iou <= 1 or not 0 <= config.shadow_box_px <= 108000000:
            raise ValueError("shadow box thresholds")
        if max(config.shadow_max_per_min, config.shadow_max_per_min_busy) > 600:
            raise ValueError("Shadow caps must be at most 600")
        if config.aggregate_interval > 120:
            raise ValueError("AGGREGATE_INTERVAL_S must be 30..120")
        if config.policy == "lifo" and config.batch > config.capacity:
            raise ValueError("LIFO requires BATCH_SIZE <= QUEUE_LIMIT")
        if config.request_deadline > 10:
            raise ValueError("REQUEST_DEADLINE_MS exceeds 10000")
        return config


@dataclass(frozen=True)
class ModelOptions:
    layout: str
    det_fastpath: bool
    fast_decode: bool
    det_precision: str = "fp32"
    pose_precision: str = "fp32"
    cudnn_allow_tf32: bool = False
    matmul_allow_tf32: bool = False

    @classmethod
    def from_env(cls) -> "ModelOptions":
        layout = os.getenv("CHANNELS_LAST", "off").lower()
        if layout not in ("off", "det", "pose", "both"):
            raise ValueError("CHANNELS_LAST")
        return cls(
            layout,
            flag("DET_FASTPATH", True),
            flag("POSE_DECODE_FAST", True),
            choice("DET_PRECISION", "fp32", ("fp32", "fp16")),
            choice("POSE_PRECISION", "fp32", ("fp32", "fp16")),
            flag("CUDNN_ALLOW_TF32"),
            flag("MATMUL_ALLOW_TF32"),
        )
