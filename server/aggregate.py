"""Bounded counters owned by the HTTP event loop. All durations use monotonic time."""

from bisect import bisect_left
from collections import Counter
from math import ceil

# At most 9.1% relative bucket width above 1 ms, through 65536 ms.
BOUNDS = tuple(2 ** (n / 8) for n in range(129))


class Histogram:
    def __init__(self):
        self.bins = [0] * (len(BOUNDS) + 1)

    def add(self, ms):
        self.bins[bisect_left(BOUNDS, ms)] += 1

    def percentiles(self):
        total = sum(self.bins)
        if not total:
            return [None] * 3
        result = []
        thresholds = [ceil(total * p / 100) for p in (50, 95, 99)]
        count = 0
        for i, frequency in enumerate(self.bins):
            count += frequency
            while len(result) < 3 and count >= thresholds[len(result)]:
                result.append(round(BOUNDS[i], 2) if i < len(BOUNDS) else ">65536")
        return result


class Aggregate:
    def __init__(self, start, unix):
        self.start = start
        self.unix = unix
        self.width = 30
        self.offset = None
        self.counts = []
        self.overall = Histogram()
        self.recent = Histogram()
        self.previous = Histogram()
        self.latency_slot = 0
        self.depth = self.maximum = 0
        self.changed = start
        self.area = 0.0
        self.batches = Counter()

    def arrival(self, now):
        slot = int((now - self.start) // self.width)
        if self.offset is None:
            self.offset = slot
        while slot - self.offset >= 96:
            if self.offset % 2:
                self.counts.insert(0, 0)
            self.counts = [sum(self.counts[i : i + 2]) for i in range(0, len(self.counts), 2)]
            self.offset //= 2
            slot //= 2
            self.width *= 2
        missing = slot - self.offset + 1 - len(self.counts)
        if missing > 0:
            self.counts.extend([0] * missing)
        self.counts[-1] += 1

    def rotate_latency(self, slot):
        if slot > self.latency_slot:
            self.previous = self.recent if slot == self.latency_slot + 1 else Histogram()
            self.recent = Histogram()
            self.latency_slot = slot

    def finish(self, now, ms):
        self.rotate_latency(int((now - self.start) // 30))
        self.overall.add(ms)
        self.recent.add(ms)

    def queue_changed(self, depth, now):
        self.area += self.depth * (now - self.changed)
        self.depth = depth
        self.maximum = max(self.maximum, depth)
        self.changed = now

    def snapshot(self, now, depth, final=False):
        elapsed = now - self.start
        self.rotate_latency(int(elapsed // 30))
        self.queue_changed(depth, now)
        current = final or self.latency_slot == 0
        return dict(
            start_unix=self.unix,
            elapsed_ms=round(elapsed * 1000),
            slot_s=self.width,
            first_slot=self.offset,
            requests_by_slot=self.counts.copy(),
            p_ms=self.overall.percentiles(),
            recent_slot=self.latency_slot - int(not current),
            recent_p_ms=(self.recent if current else self.previous).percentiles(),
            queue=depth,
            queue_max=self.maximum,
            queue_mean=round(self.area / elapsed, 3) if elapsed else 0,
            batch_histogram=dict(self.batches),
        )
