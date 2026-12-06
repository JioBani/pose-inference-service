import asyncio
import json
import os
import socket
import sys
from dataclasses import asdict

from admission import Admission
from aiohttp import web
from batching import Batcher
from config import Config, ModelOptions, flag, integer
from engine import Engine, FakeBackend, RealBackend
from http_routes import Routes
from lifecycle import Lifecycle
from metrics import Metrics

METRICS = web.AppKey("metrics", Metrics)


def startup_settings(config: Config) -> dict:
    return {
        **asdict(config),
        **asdict(ModelOptions.from_env()),
        "port": integer("PORT", 8080),
        "host": os.getenv("HOST", "0.0.0.0"),
        "CUDNN_BENCHMARK": flag("CUDNN_BENCHMARK"),
        "GPU_MEM_LIMIT_MB": integer("GPU_MEM_LIMIT_MB", 1)
        if "GPU_MEM_LIMIT_MB" in os.environ
        else None,
    }


def application(stream=None, capture_native: bool = False) -> web.Application:
    if os.getenv("ENGINE", "real") != "real":
        raise ValueError("ENGINE requires the mock test image")
    config = Config.from_env()
    settings = startup_settings(config)
    if config.backend == "real":
        engine = RealBackend(config.threads, config.error_limit, config.model_timeout)
    else:
        settings.update(
            STARTUP_MS=integer("STARTUP_MS", 0, 0), FAKE_BATCH_MS=integer("FAKE_BATCH_MS", 10, 0)
        )
        engine = FakeBackend(
            config.threads,
            settings["STARTUP_MS"] / 1000,
            settings["FAKE_BATCH_MS"] / 1000,
        )
    queue = Admission(config.capacity, config.deadline, config.policy)
    return service(config, engine, queue, settings, stream, capture_native)


def service(
    config: Config,
    engine: Engine,
    queue: Admission,
    settings: dict,
    stream,
    capture_native: bool,
    route_type: type[Routes] = Routes,
    middlewares=(),
) -> web.Application:
    metrics = Metrics(config.log_profile, config.backend, stream)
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


def main(factory=application):
    # Native codecs and model libraries write outside the service log rate limiter.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as stream:
        app = None
        try:
            port = integer("PORT", 8080)
            if port > 65535:
                raise ValueError("PORT exceeds 65535")
            app = factory(stream, capture_native=True)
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


if __name__ == "__main__":
    main()
