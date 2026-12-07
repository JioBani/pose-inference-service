import base64
import io
import json
import random
import unittest
import zlib

from metrics import AGGREGATE_BYTES, Metrics
from slot_history import SlotHistory


class SlotTests(unittest.TestCase):
    def test_boundary_and_queue_integral(self):
        h = SlotHistory(10, 120)
        h.add(39.999, "arrivals")
        h.queue(38, 2)
        h.queue(42, 0)
        h.finish(40, 80, 503, "deadline.execution")
        h.finish(41, 8, 408, None)
        row = h.snapshot()
        self.assertEqual(row["unix"], [120, 150])
        c = row["columns"]
        for k in ("arrivals",):
            self.assertEqual(c[k], [1, 0])
        for k in ("s503", "r.deadline.execution", "s4xx", "upload_timeout"):
            self.assertEqual(c[k], [0, 1])
        self.assertEqual(c["queue_ms"], [4000, 4000])
        self.assertIsNone(c["p95_ms"][0])

    def test_expired_slots_do_not_reduce_lifetime_success_sample_count(self):
        from slot_history import latency_stats

        slots = SlotHistory(0, 0)
        slots.add(0, "arrivals")
        slots.finish(1, 8, 200, None)
        slots.finish(3000, 64, 200, None)
        slots.finish(3000, 1, 503, "deadline")
        self.assertEqual(list(slots.ok_hist), [3000])
        self.assertEqual(slots.first_arrival, 0)
        self.assertEqual(latency_stats(slots.ok_total), dict(n=2, p50_ms=8, p95_ms=64, p99_ms=64))

    def test_snapshot_parts_are_lossless_and_bounded(self):
        m = Metrics(stream=io.StringIO())
        rng = random.Random(42)
        for i in range(74):
            for field in ("arrivals", "s200", "r.deadline.queue", "gpu_us.b1", "shadow.gpu_us"):
                m.slots.add(m.aggregate.start + i * 30, field, rng.randrange(1000000))
        fields = m.summary(0)
        lines = m.lines("aggregate", fields.copy())
        self.assertGreater(len(lines), 1)
        self.assertLessEqual(max(len(s.encode()) + 1 for s in lines), AGGREGATE_BYTES)
        parts = [json.loads(s) for s in lines]
        self.assertEqual([p["part"] for p in parts], list(range(1, len(parts) + 1)))
        data = base64.b64decode("".join(p["zlib64"] for p in parts))
        self.assertEqual(json.loads(zlib.decompress(data))["slot30"], fields["slot30"])
