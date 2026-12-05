import json
import os
import socket
import sys
from importlib.util import find_spec

from admission import Admission
from aiohttp import web
from batching import Batcher
from config import Config, integer
from engine import FakeBackend, RealBackend
from http_routes import Routes
from lifecycle import Lifecycle
from metrics import Metrics


def application(stream=None, capture_native: bool = False) -> web.Application:
    config = Config.from_env()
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
        engine = FakeBackend(
            config.threads,
            integer("STARTUP_MS", 0, 0) / 1000,
            integer("FAKE_BATCH_MS", 10, 0) / 1000,
        )
    prepare = engine.start_input if isinstance(engine, RealBackend) and engine.prefetch else None
    queue = Admission(config.capacity, config.deadline, config.policy, prepare, config.batch)
    metrics = Metrics(config.log_profile, config.backend == "real", stream)
    if capture_native:
        metrics.native.capture()
    batcher = Batcher(engine, queue, config.batch, config.window, metrics, config.model_timeout)
    routes = route_type(config, batcher, metrics)
    lifecycle = Lifecycle(config, engine, batcher, metrics)
    app = web.Application(
        client_max_size=config.body_bytes,
        handler_args={"auto_decompress": False},
        middlewares=middlewares,
    )
    app.router.add_get("/health", routes.health)
    app.router.add_post("/infer", routes.infer)
    app.on_shutdown.append(lifecycle.drain)
    app.cleanup_ctx.append(lifecycle.serve)
    return app


if __name__ == "__main__":
    # Native codecs and model libraries write outside the service log rate limiter.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as stream:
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
            print(
                json.dumps(dict(target=socket.gethostname(), event=event, cause=str(exc))),
                file=stream,
                flush=True,
            )
            sys.exit(code)
