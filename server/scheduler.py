import asyncio
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass

from backend import FatalInferenceError


class Busy(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Job:
    body: bytes
    arrival: float
    timer: asyncio.TimerHandle


class Scheduler:
    def __init__(self, backend, batch, window, capacity, deadline, policy):
        self.backend = backend
        self.batch = batch
        self.window = window
        self.capacity = capacity
        self.deadline = deadline
        self.newest = policy == "lifo"
        self.pending = OrderedDict()
        self.changed = asyncio.Event()
        self.ready = False
        self.batch_sizes = []
        self.errors = 0
        self.last_error_type = None

    def reject(self, future, reason):
        job = self.pending.pop(future, None)
        if job:
            job.timer.cancel()
            if not future.done():
                future.set_exception(Busy(reason))

    async def submit(self, body, arrival):
        loop = asyncio.get_running_loop()
        if not self.ready:
            raise Busy("not_ready")
        if loop.time() >= arrival + self.deadline:
            raise Busy("deadline")
        if len(self.pending) >= self.capacity:
            if not self.newest:
                raise Busy("queue_full")
            self.reject(next(iter(self.pending)), "evicted")
        result = loop.create_future()
        timer = loop.call_at(arrival + self.deadline, self.reject, result, "deadline")
        self.pending[result] = Job(body, arrival, timer)
        self.changed.set()
        try:
            return await result
        finally:
            self.pending.pop(result, None)
            timer.cancel()

    async def run(self):
        loop = asyncio.get_running_loop()
        await self.backend.prepare()
        self.ready = True
        try:
            while True:
                self.changed.clear()
                if not self.pending:
                    await self.changed.wait()
                    continue
                oldest = next(iter(self.pending.values()))
                remaining = oldest.arrival + self.window - loop.time()
                if len(self.pending) < self.batch and remaining > 0:
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self.changed.wait(), remaining)
                    continue
                jobs = {}
                while self.pending and len(jobs) < self.batch:
                    future, job = self.pending.popitem(last=self.newest)
                    job.timer.cancel()
                    if future.done():
                        continue
                    if loop.time() >= job.arrival + self.deadline:
                        future.set_exception(Busy("deadline"))
                    else:
                        jobs[future] = job.body
                if not jobs:
                    continue
                self.batch_sizes.append(len(jobs))
                try:
                    results = await self.backend.predict(list(jobs.values()))
                    if len(results) != len(jobs):
                        raise ValueError("backend result count")
                except Exception as exc:
                    self.errors += 1
                    self.last_error_type = type(exc).__name__
                    for future in jobs:
                        if not future.done():
                            future.set_exception(Busy("backend_error"))
                    if isinstance(exc, FatalInferenceError):
                        raise
                    continue
                for future, value in zip(jobs, results):
                    if not future.done():
                        future.set_result(value)
        finally:
            self.ready = False
            for future in list(self.pending):
                self.reject(future, "shutdown")
