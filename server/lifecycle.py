import asyncio
import os
import threading
from contextlib import suppress
from time import monotonic

from aiohttp import web
from batching import Batcher
from config import Config
from engine import Engine
from metrics import Metrics


class Lifecycle:
    def __init__(
        self, config: Config, engine: Engine, batcher: Batcher, metrics: Metrics, settings: dict
    ):
        self.settings = settings
        self.config = config
        self.engine = engine
        self.batcher = batcher
        self.metrics = metrics

    async def supervise(self) -> None:
        start = monotonic()
        warning = (
            {"warning": "BACKEND=fake serves synthetic predictions"}
            if self.config.backend == "fake"
            else {}
        )
        self.metrics.event("starting", health=503, settings=self.settings, **warning)
        try:
            await asyncio.wait_for(self.engine.prepare(), self.config.startup_timeout)
            if self.batcher.state != "starting":
                return
            self.metrics.event(
                "ready",
                health=200,
                startup_ms=round((monotonic() - start) * 1000, 2),
                stages_ms=getattr(self.engine, "startup_ms", {}),
            )
            await self.batcher.run()
        except Exception as exc:
            self.batcher.state = "failed"
            self.metrics.event(
                "fail_stop",
                health=503,
                cause=type(exc).__name__,
                detail=str(exc)[:160],
                native=self.metrics.native.snapshot(recent=True),
            )
            # A stuck native model call cannot participate in graceful interpreter shutdown.
            threading.Timer(1, os._exit, args=(1,)).start()

    async def drain(self, app: web.Application) -> None:
        self.batcher.state = "draining"
        self.metrics.event("draining", health=503, pending=len(self.batcher.queue.pending))

    async def serve(self, app: web.Application):
        tasks = [
            asyncio.create_task(self.supervise()),
            asyncio.create_task(self.metrics.report(self.batcher.queue)),
        ]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with suppress(asyncio.CancelledError):
                    await task
            self.engine.close()
            self.metrics.event("stopped", native=self.metrics.native.snapshot(recent=True))
            self.metrics.close()
