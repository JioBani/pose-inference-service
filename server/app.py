import asyncio
import json
import os
import socket
import sys
from dataclasses import asdict
from importlib.util import find_spec

from admission import Admission
from aiohttp import web
from batching import Batcher
from config import Config, ModelOptions, flag, integer
from engine import FakeBackend, RealBackend
from http_routes import Routes
from lifecycle import Lifecycle
from metrics import Metrics
from overload import DetectorControl, DetectorPolicy

METRICS = web.AppKey("metrics", Metrics)


def application(stream=None, capture_native: bool = False) -> web.Application:
    config = Config.from_env()
    model = ModelOptions.from_env(config.precision)
    policy = DetectorPolicy.from_env()
    switching = policy.enabled or bool(policy.forced)
    if policy.enabled and config.policy == "fifo":
        raise ValueError("automatic detector precision requires QUEUE_POLICY=lifo")
    if switching and config.precision != "fp32":
        raise ValueError("adaptive and forced detector precision require PRECISION=fp32")
    if model.det_fastpath and (
        model.sync_reduce or config.precision == "fp16" or "DET_CONFIG" in os.environ
    ):
        raise ValueError("DET_FASTPATH requires the reference FP32 head with SYNC_REDUCE off")
    if model.fast_decode and config.precision == "fp16":
        raise ValueError("POSE_DECODE_FAST requires FP32 pose inference")
    if model.sync_reduce and (config.precision != "fp32" or "DET_CONFIG" in os.environ):
        raise ValueError("SYNC_REDUCE requires the reference FP32 detector")
    settings = {
        **asdict(config),
        **asdict(model),
        "detector_policy": asdict(policy),
        "overload_det_fp16": int(policy.enabled),
        "force_det_precision": policy.forced or None,
        "pose_precision": "fp16" if config.precision == "fp16" else "fp32",
        "port": integer("PORT", 8080),
        "host": os.getenv("HOST", "0.0.0.0"),
        **{
            k: flag(k)
            for k in (
                "PIPELINE_PREFETCH",
                "CUDNN_BENCHMARK",
                "CUDNN_ALLOW_TF32",
                "MATMUL_ALLOW_TF32",
            )
        },
        "GPU_MEM_LIMIT_MB": integer("GPU_MEM_LIMIT_MB", 1)
        if "GPU_MEM_LIMIT_MB" in os.environ
        else None,
    }
    settings.update(
        {
            k: os.environ[k]
            for k in ("DET_CONFIG", "POSE_CONFIG", "DET_WEIGHTS", "POSE_WEIGHTS")
            if k in os.environ
        }
    )
    middlewares = []
    route_type = Routes
    if config.backend == "mock":
        if find_spec("mock_engine") is None:
            raise ValueError("ENGINE=mock requires the mock test image")
        from mock_engine import MockEngine, MockRoutes

        engine = MockEngine(config)
        route_type = MockRoutes
        middlewares.append(engine.transport)
    elif config.backend == "real":
        engine = RealBackend(
            config.threads, config.precision, config.error_limit, config.model_timeout
        )
    else:
        settings.update(
            STARTUP_MS=integer("STARTUP_MS", 0, 0), FAKE_BATCH_MS=integer("FAKE_BATCH_MS", 10, 0)
        )
        engine = FakeBackend(
            config.threads,
            settings["STARTUP_MS"] / 1000,
            settings["FAKE_BATCH_MS"] / 1000,
        )
    prepare = engine.start_input if isinstance(engine, RealBackend) and engine.prefetch else None
    queue = Admission(config.capacity, config.deadline, config.policy, prepare, config.batch)
    metrics = Metrics(config.log_profile, config.backend, stream)
    if isinstance(engine, RealBackend):
        engine.on_fp32_sample = metrics.fp32_b4_seconds.append
        engine.control = metrics.calibration = DetectorControl(policy)
    if isinstance(engine, RealBackend) and switching:
        metrics.control = engine.control
        engine.on_transition = metrics.detector_transition
        queue.on_evict = lambda: engine.control.observe(eviction=True)
    if capture_native:
        metrics.native.capture()
    batcher = Batcher(engine, queue, config.batch, config.window, metrics, config.model_timeout)
    routes = route_type(config, batcher, metrics)
    lifecycle = Lifecycle(config, engine, batcher, metrics, settings)
    app = web.Application(
        client_max_size=config.body_bytes,
        handler_args={"auto_decompress": False},
        middlewares=middlewares,
    )
    app[METRICS] = metrics
    app.router.add_get("/health", routes.health)
    app.router.add_post("/infer", routes.infer)
    app.on_shutdown.append(lifecycle.drain)
    app.cleanup_ctx.append(lifecycle.serve)
    return app


if __name__ == "__main__":
    # Native codecs and model libraries write outside the service log rate limiter.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as stream:
        app = None
        try:
            port = integer("PORT", 8080)
            if port > 65535:
                raise ValueError("PORT exceeds 65535")
            app = application(stream, capture_native=True)
            web.run_app(
                app,
                host=os.getenv("HOST", "0.0.0.0"),
                port=port,
                access_log=None,
                print=None,
                handler_cancellation=True,
            )
        except (ValueError, OSError) as exc:
            event, code = ("config_error", 2) if isinstance(exc, ValueError) else ("bind_error", 1)
            if app is None:
                print(
                    json.dumps(dict(target=socket.gethostname(), event=event, cause=str(exc))),
                    file=stream,
                    flush=True,
                )
            else:
                asyncio.run(app[METRICS].event(event, cause=str(exc)))
            sys.exit(code)
