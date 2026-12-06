import asyncio
import os
import threading
import traceback
from contextlib import suppress
from time import monotonic

from aiohttp import web
from batching import Batcher
from config import Config
from engine import Engine
from metrics import Metrics


def failure_trace(exc: BaseException) -> list[dict]:
    chain = []
    while exc is not None and len(chain) < 3:
        frames = traceback.extract_tb(exc.__traceback__, limit=-6)
        chain.append(
            dict(
                type=type(exc).__name__,
                detail=str(exc)[:256],
                frames=[f"{frame.filename}:{frame.lineno} {frame.name}" for frame in frames],
            )
        )
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return chain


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
        await self.metrics.event("starting", health=503, settings=self.settings, **warning)
        try:
            await asyncio.wait_for(self.engine.prepare(), self.config.startup_timeout)
            if self.batcher.state != "starting":
                return
            await self.metrics.event(
                "ready",
                health=200,
                startup_ms=round((monotonic() - start) * 1000, 2),
                stages_ms=getattr(self.engine, "startup_ms", {}),
            )
            await self.batcher.run()
        except Exception as exc:
            self.batcher.state = "failed"
            try:
                if self.metrics.transition_logs:
                    await asyncio.gather(*self.metrics.transition_logs)
                await self.metrics.event(
                    "fail_stop",
                    health=503,
                    cause=type(exc).__name__,
                    detail=str(exc)[:160],
                    trace=failure_trace(exc),
                    native=self.metrics.native.snapshot(recent=True),
                )
            finally:
                # A stuck native call cannot participate in graceful interpreter shutdown.
                threading.Timer(1, os._exit, args=(1,)).start()

    async def drain(self, app: web.Application) -> None:
        if self.batcher.state == "failed":
            return
        self.batcher.state = "draining"
        await self.metrics.event("draining", health=503, pending=len(self.batcher.queue.pending))

    async def serve(self, app: web.Application):
        supervisor = asyncio.create_task(self.supervise())
        reporter = asyncio.create_task(self.metrics.report(self.batcher.queue))
        try:
            yield
        finally:
            reporter.cancel()
            if self.batcher.state != "failed":
                supervisor.cancel()
            for task in (supervisor, reporter):
                with suppress(asyncio.CancelledError):
                    await task
            self.engine.close()
            if self.metrics.transition_logs:
                await asyncio.gather(*self.metrics.transition_logs)
            await self.metrics.event("stopped", native=self.metrics.native.snapshot(recent=True))
            self.metrics.close()
