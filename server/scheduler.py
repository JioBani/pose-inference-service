from admission import Admission, Busy
from batching import Batcher
from metrics import Metrics

__all__ = ["Scheduler", "Busy"]


class Scheduler(Batcher):
    def __init__(self, backend, batch, window, capacity, deadline, policy):
        prepare = backend.start_input if getattr(backend, "prefetch", False) else None
        super().__init__(
            backend, Admission(capacity, deadline, policy, prepare, batch), batch, window, Metrics()
        )

    @Batcher.ready.setter
    def ready(self, value: bool) -> None:
        self.state = "ready" if value else "starting"

    async def submit(self, body, arrival=None):
        return await super().submit(body)

    async def run(self):
        await self.engine.prepare()
        await super().run()
