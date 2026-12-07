"""Fixed UTC slot grid, aligned using a monotonic clock after startup."""

from bisect import bisect_left, bisect_right
from collections import Counter

from aggregate import BOUNDS, Histogram

PHASE_ENDS = (120, 420, 960, 1260, 1560, 1860, 2220)
STATUS_CLASSES = ("s200", "s4xx", "s503", "sother")


def guard_summary(eligible, rerun, unix, columns):
    """Each sparse UTC row is [slot, eligible images, FP32 reruns, rerun fraction]."""
    per_slot = [
        [utc, n, r, r / n]
        for utc, n, r in zip(
            unix, columns.get("guard.eligible", ()), columns.get("guard.rerun", ())
        )
        if n
    ]
    return dict(
        eligible=eligible, rerun=rerun, f=rerun / eligible if eligible else None, slots=per_slot
    )


def phase_index(utc, origin):
    if origin is None:
        return None
    offset = int(utc) + 15 - origin
    index = bisect_right(PHASE_ENDS, offset)
    return index if offset >= 0 and index < len(PHASE_ENDS) else None


def latency_stats(bins):
    histogram = Histogram()
    for index, count in bins.items():
        histogram.bins[int(index)] = count
    p50, p95, p99 = histogram.percentiles()
    return dict(n=sum(bins.values()), p50_ms=p50, p95_ms=p95, p99_ms=p99)


def phase_bins(slots, origin):
    phases = [Counter() for _ in PHASE_ENDS]
    for utc, bins in slots.items():
        index = phase_index(utc, origin)
        if index is not None:
            phases[index].update(bins)
    return phases


class SlotHistory:
    def __init__(self, start, unix):
        self.shift = unix - start
        self.rows = {}
        self.hist = {}
        self.ok_hist = {}
        self.ok_total = Counter()
        self.first_arrival = None
        self.dropped = 0
        self.newest = -1
        self.depth = 0
        self.changed = start

    def key(self, now):
        return int((now + self.shift) // 30) * 30

    def row(self, key):
        if key not in self.rows:
            if key < self.newest - 30 * 95:
                return None
            self.newest = max(key, self.newest)
            for old in list(self.rows):
                if old < self.newest - 30 * 95:
                    self.rows.pop(old)
                    self.hist.pop(old, None)
                    self.ok_hist.pop(old, None)
                    self.dropped += 1
            self.rows[key] = Counter()
        return self.rows[key]

    def add(self, now, key, value=1):
        utc = self.key(now)
        if key == "arrivals" and self.first_arrival is None:
            self.first_arrival = utc
        r = self.row(utc)
        if r is not None:
            r[key] += value

    def finish(self, now, ms, status, reason):
        key = self.key(now)
        r = self.row(key)
        if status == 200:
            bucket = bisect_left(BOUNDS, ms)
            self.ok_total[bucket] += 1
            if r is not None:
                if key not in self.ok_hist:
                    self.ok_hist[key] = Counter()
                self.ok_hist[key][bucket] += 1
        if r is None:
            return
        cls = (
            "s200"
            if status == 200
            else "s503"
            if status == 503
            else "s4xx"
            if 400 <= status < 500
            else "sother"
        )
        r[cls] += 1
        r["http" + str(status)] += 1
        if status == 503:
            r["r." + (reason or "other")] += 1
        if status == 408:
            r["upload_timeout"] += 1
        if key not in self.hist:
            self.hist[key] = Histogram()
        self.hist[key].add(ms)

    def queue(self, now, depth):
        if self.depth:
            end = now
            begin = max(self.changed, end - 96 * 30)
            while begin < end:
                key = self.key(begin)
                stop = min(end, key + 30 - self.shift)
                if stop <= begin:
                    break
                r = self.row(key)
                if r is not None:
                    r["queue_ms"] += (stop - begin) * 1000 * self.depth
                    r["queue_max"] = max(r["queue_max"], self.depth)
                begin = stop
        self.depth = depth
        self.changed = now
        if depth:
            r = self.row(self.key(now))
            r["queue_max"] = max(r["queue_max"], depth)

    def snapshot(self):
        keys = sorted(self.rows)
        names = sorted({n for r in self.rows.values() for n in r})
        cols = {n: [round(self.rows[k][n]) for k in keys] for n in names}
        if self.hist:
            ps = {k: h.percentiles() for k, h in self.hist.items()}
            for i, name in enumerate(("p50_ms", "p95_ms", "p99_ms")):
                cols[name] = [ps[k][i] if k in ps else None for k in keys]
        return dict(unix=keys, columns=cols, expired=self.dropped)
