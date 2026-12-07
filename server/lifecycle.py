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

DRAIN_IDLE_S = 12
DRAIN_LIMIT_S = 23


def failure_trace(exc: BaseException) -> list[dict]:
    chain = []
    while exc is not None and len(chain) < 3:
        frames = traceback.extract_tb(exc.__traceback__, limit=-6)
        chain.append(
            dict(
                type=type(exc).__name__,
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
        self.terminate = asyncio.Event()
        self.drain_reason = None
        self.bind_failed = False

    def sigterm(self) -> None:
        if self.batcher.state == "failed" or self.terminate.is_set():
            return
        self.batcher.drain_started = monotonic()
        self.metrics.sigterm_unix = self.batcher.drain_started + self.metrics.slots.shift
        self.terminate.set()

    def drain_result(self, now: float) -> str | None:
        batch = self.batcher
        if now - batch.drain_started >= DRAIN_LIMIT_S:
            return "deadline"
        if (
            not batch.http_inflight
            and not batch.active
            and not batch.queue.pending
            and now - max(batch.last_infer, batch.drain_started) >= DRAIN_IDLE_S
        ):
            return "idle"
        return None

    async def wait_for_stop(self) -> None:
        await self.terminate.wait()
        await self.metrics.event(
            "draining",
            health=503,
            idle_s=DRAIN_IDLE_S,
            deadline_s=DRAIN_LIMIT_S,
            pending=len(self.batcher.queue.pending),
        )
        if self.metrics.identity["group_id"] in ("G1", "G2", "G3", "G4"):
            await self.metrics.publish_safely(len(self.batcher.queue.pending), drain_copy=True)
        while self.batcher.state != "failed":
            self.drain_reason = self.drain_result(monotonic())
            if self.drain_reason:
                return
            await asyncio.sleep(0.1)
        # The fatal supervisor owns exit(1), including when TERM arrived first.
        await asyncio.Future()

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
            if self.batcher.drain_started is None:
                ready_event = asyncio.create_task(
                    self.metrics.event(
                        "ready",
                        emit_if=lambda: self.batcher.ready,
                        health=200,
                        startup_ms=round((monotonic() - start) * 1000, 2),
                        stages_ms=getattr(self.engine, "startup_ms", {}),
                        **(
                            {"cuda_graphs": self.engine.graph_report}
                            if hasattr(self.engine, "graph_report")
                            else {}
                        ),
                    )
                )
            else:
                ready_event = None
            try:
                await self.batcher.run()
            finally:
                if ready_event:
                    ready_event.cancel()
                    with suppress(asyncio.CancelledError):
                        await ready_event
        except Exception as exc:
            self.batcher.state = "failed"
            # A fatal device error owns exit even while a TERM log is rate-limited.
            threading.Timer(1, os._exit, args=(1,)).start()
            await self.metrics.event(
                "fail_stop",
                health=503,
                cause=type(exc).__name__,
                trace=failure_trace(exc),
                native=self.metrics.native.snapshot(recent=True),
            )

    async def drain(self, app: web.Application) -> None:
        if self.batcher.state == "failed":
            return
        self.batcher.state = "closing"
        if not self.terminate.is_set() and not self.bind_failed:
            await self.metrics.event(
                "draining", health=503, pending=len(self.batcher.queue.pending)
            )

    async def serve(self, app: web.Application):
        supervisor = asyncio.create_task(self.supervise())
        reporter = asyncio.create_task(self.metrics.report(self.batcher.queue))
        try:
            yield
        finally:
            reporter.cancel()
            if self.batcher.state != "failed":
                supervisor.cancel()
            # A child may suppress cancellation while completing a timed await.
            # Share one cleanup allowance before closing the engine and flushing.
            done, pending = await asyncio.wait({supervisor, reporter}, timeout=2)
            for task in pending:
                if task is not supervisor or self.batcher.state != "failed":
                    task.cancel()
            for task in done:
                if not task.cancelled():
                    task.exception()
            self.engine.close()
            if self.bind_failed:
                # main owns the final bind_error record and closes the writer.
                return
            if self.batcher.state == "failed":
                self.metrics.close()
                return
            await self.metrics.event(
                "stopped",
                native=self.metrics.native.snapshot(recent=True),
                drain_reason=self.drain_reason,
            )
            await self.metrics.publish(len(self.batcher.queue.pending), final=True)
            if not self.terminate.is_set():
                self.metrics.close()
