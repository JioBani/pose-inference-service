import asyncio
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


class Busy(Exception):
    def __init__(self, reason: str, stage: str = "queue"):
        super().__init__(reason)
        self.reason = reason
        self.stage = stage


@dataclass(frozen=True)
class RetryBudget:
    deadlines: list[float]
    estimate: float
    publish: Callable[[int, object], None]


retry_budget: ContextVar[RetryBudget | None] = ContextVar("retry_budget", default=None)


class Receivers:
    def __init__(self, limit: int):
        self.limit = limit
        self.active = 0

    @contextmanager
    def slot(self) -> Iterator[None]:
        if self.active >= self.limit:
            raise Busy("receiving_full")
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1


@dataclass
class Job:
    body: bytearray | bytes | asyncio.Future
    arrival: float
    timer: asyncio.TimerHandle
    span: dict | None
    request_deadline: float
    probe: bool
    direct_batch: int | None


class Admission:
    def __init__(
        self,
        capacity: int,
        deadline: float,
        policy: str,
        prepare: Callable | None = None,
        prefetch_limit: int = 0,
    ):
        self.capacity = capacity
        self.deadline = deadline
        self.prepare = prepare
        self.prefetch_limit = prefetch_limit
        self.preparing: set[asyncio.Future] = set()
        self.newest = policy == "lifo"
        self.pending: OrderedDict[asyncio.Future, Job] = OrderedDict()
        self.changed = asyncio.Event()
        self.on_evict = None

    def reject(self, future: asyncio.Future, reason: str) -> None:
        job = self.pending.pop(future, None)
        if job:
            job.timer.cancel()
            if not future.done():
                future.set_exception(Busy(reason))

    def admit(
        self,
        body: bytes | bytearray,
        span: dict | None = None,
        request_deadline: float = float("inf"),
        probe: bool = False,
        direct_batch: int | None = None,
    ) -> asyncio.Future:
        if len(self.pending) >= self.capacity:
            if not self.newest:
                raise Busy("queue_full")
            self.reject(next(iter(self.pending)), "evicted")
            if self.on_evict is not None:
                self.on_evict()
        loop = asyncio.get_running_loop()
        arrival = loop.time()
        if (
            self.prepare
            and len(self.preparing) < self.prefetch_limit
            and sum(isinstance(job.body, asyncio.Future) for job in self.pending.values())
            < self.prefetch_limit
        ):
            body = self.prepare(body)
            self.preparing.add(body)
            body.add_done_callback(self.preparing.discard)
        reply = loop.create_future()
        timer = loop.call_at(
            min(arrival + self.deadline, request_deadline), self.reject, reply, "deadline"
        )
        self.pending[reply] = Job(body, arrival, timer, span, request_deadline, probe, direct_batch)
        self.changed.set()
        return reply

    def take(self, count: int, estimate: float = 0, batch_number: int = 0) -> dict:
        selected = {}
        now = asyncio.get_running_loop().time
        while self.pending and len(selected) < count:
            reply, job = self.pending.popitem(last=self.newest)
            job.timer.cancel()
            if reply.done():
                continue
            direct = job.direct_batch == batch_number
            latest_start = job.request_deadline - (0 if direct or job.probe else estimate)
            if now() >= min(job.arrival + self.deadline, latest_start):
                reply.set_exception(Busy("deadline"))
            else:
                selected[reply] = job
        return selected

    def close(self) -> None:
        for reply in list(self.pending):
            self.reject(reply, "shutdown")
