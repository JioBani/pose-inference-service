import asyncio
import json
import os
import signal
import socket
import sys
from dataclasses import asdict

from admission import Admission
from aiohttp import web
from batching import Batcher
from config import Config, ModelOptions, flag, group_id, integer
from engine import Engine, FakeBackend, RealBackend
from http_routes import Routes
from lifecycle import Lifecycle
from metrics import Metrics
from overload_switch import OverloadSwitch

METRICS = web.AppKey("metrics", Metrics)
LIFECYCLE = web.AppKey("lifecycle", Lifecycle)


def startup_settings(config: Config) -> dict:
    return {
        **asdict(config),
        "group_id": group_id(),
        **asdict(ModelOptions.from_env()),
        "overlap_stages": "jpeg_decode+det_transform"
        if config.pipeline_overlap and config.backend == "real" and config.batch == 1
        else "off",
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
        if config.cuda_graphs:
            engine.graph_config = config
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
    metrics = Metrics(config.log_profile, config.backend, stream, config.aggregate_interval)
    queue.observe_depth = metrics.queue_changed
    if capture_native:
        metrics.native.capture()
    batcher = Batcher(engine, queue, config.batch, config.window, metrics, config.model_timeout)
    batcher.overlap = (
        config.pipeline_overlap and config.batch == 1 and isinstance(engine, RealBackend)
    )
    if config.overload_switch:
        origin = config.overload_trial_start
        metrics.overload = OverloadSwitch(
            config.overload_capacity_rps,
            metrics.aggregate.start if origin is None else origin,
            trial=origin is not None,
            options=config.overload_options,
            batch_size=config.batch,
            queue_limit=config.capacity,
        )
        queue.observe_eviction = metrics.overload.count
    if batcher.overlap:
        metrics.prefetch_counts = engine.prefetch_counts
    if config.shadow_rate:
        from shadow import Shadow

        batcher.shadow = Shadow(config, metrics)
    routes = route_type(config, batcher, metrics)
    lifecycle = Lifecycle(config, engine, batcher, metrics, settings)
    app = web.Application(
        client_max_size=config.body_bytes,
        handler_args={"auto_decompress": False},
        middlewares=middlewares,
    )
    app[METRICS] = metrics
    app[LIFECYCLE] = lifecycle
    app.router.add_get("/health", routes.health)
    app.router.add_post("/infer", routes.infer)
    app.on_shutdown.append(lifecycle.drain)
    app.cleanup_ctx.append(lifecycle.serve)
    return app


async def serve_http(app: web.Application, host: str, port: int):
    lifecycle = app[LIFECYCLE]
    loop = asyncio.get_running_loop()
    # Keep the listener open while health checks converge. aiohttp's default
    # signal handler closes it before invoking the application's shutdown hook.
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True, shutdown_timeout=1)
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: loop.call_soon_threadsafe(lifecycle.sigterm))
    try:
        await runner.setup()
        try:
            try:
                await web.TCPSite(runner, host, port).start()
            except OSError:
                lifecycle.bind_failed = True
                raise
            await lifecycle.wait_for_stop()
        finally:
            await runner.cleanup()
        if lifecycle.batcher.state == "failed":
            await asyncio.Future()
        # Native executor threads (e.g. interrupted model preparation) can
        # outlive their cancelled futures. The final log is flushed by cleanup.
        os._exit(0)
    finally:
        signal.signal(signal.SIGTERM, previous)


def main(factory=application):
    # Native codecs and model libraries write outside the service log rate limiter.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as stream:
        app = None
        try:
            port = integer("PORT", 8080)
            if port > 65535:
                raise ValueError("PORT exceeds 65535")
            app = factory(stream, capture_native=True)
            asyncio.run(serve_http(app, os.getenv("HOST", "0.0.0.0"), port))
        except (ValueError, OSError) as exc:
            event, code = ("config_error", 2) if isinstance(exc, ValueError) else ("bind_error", 1)
            if app is None:
                try:
                    label = group_id()
                except ValueError:
                    label = "invalid"
                print(
                    json.dumps(
                        dict(
                            target=socket.gethostname(), group_id=label, event=event, cause=str(exc)
                        )
                    ),
                    file=stream,
                    flush=True,
                )
            else:
                asyncio.run(app[METRICS].event(event, cause=str(exc)))
                app[METRICS].close()
            sys.exit(code)


if __name__ == "__main__":
    main()
