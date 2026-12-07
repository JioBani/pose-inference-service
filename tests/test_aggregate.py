import unittest

from aggregate import Aggregate, Histogram


class AggregateTests(unittest.TestCase):
    def test_history_retains_idle_slots_and_compacts_without_losing_counts(self):
        aggregate = Aggregate(100, 1000)
        for i in range(150):
            aggregate.arrival(100 + 30 * i)
        row = aggregate.snapshot(100 + 30 * 151, 0)
        self.assertEqual(row["slot_s"], 60)
        self.assertEqual(row["requests_by_slot"], [2] * 75)
        self.assertEqual(row["start_unix"], 1000)

    def test_recent_latency_at_boundary_and_empty_slots(self):
        aggregate = Aggregate(0, 1000)
        aggregate.finish(1, 2)
        aggregate.finish(31, 1000)
        self.assertEqual(aggregate.snapshot(60, 0)["recent_p_ms"], [1024] * 3)
        self.assertEqual(aggregate.snapshot(91, 0)["recent_p_ms"], [None] * 3)
        self.assertEqual(aggregate.snapshot(91, 0)["p_ms"], [2, 1024, 1024])

    def test_empty_histogram(self):
        self.assertEqual(Histogram().percentiles(), [None] * 3)


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_run_final_snapshot_is_bounded_and_replayable(self):
        import base64
        import io
        import json
        import random
        import zlib

        from metrics import AGGREGATE_BYTES, Metrics

        sink = io.StringIO()
        metrics = Metrics(stream=sink)
        rng = random.Random(12)
        counts = [rng.randrange(24000) for _ in range(74)]
        metrics.aggregate.offset = 0
        metrics.aggregate.counts = counts.copy()
        metrics.aggregate.batches.update({n: rng.randrange(9000) for n in range(1, 33)})
        for n in range(24):
            metrics.error("model", ("Error" + str(n)) * 8)
        await metrics.event("aggregate", **metrics.summary(0, final=True))
        raw = sink.getvalue().encode()
        self.assertLessEqual(len(raw), AGGREGATE_BYTES)
        row = json.loads(raw)
        if "zlib64" in row:
            row = json.loads(zlib.decompress(base64.b64decode(row["zlib64"])))
        self.assertTrue(row["final"])
        self.assertEqual(row["received"], sum(counts))
        self.assertEqual(row["requests_by_slot"], counts)

    def test_queue_time_integral(self):
        a = Aggregate(0, 0)
        a.queue_changed(4, 1)
        a.queue_changed(1, 3)
        self.assertEqual(a.snapshot(4, 1)["queue_mean"], 2.25)
        self.assertEqual(a.maximum, 4)

    async def test_graceful_cleanup_last_line_contains_drained_totals(self):
        import asyncio
        import io
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, Mock

        from lifecycle import Lifecycle
        from metrics import Metrics

        sink = io.StringIO()
        metrics = Metrics(stream=sink)
        metrics.aggregate.arrival(metrics.aggregate.start)
        metrics.finished("private", 200, {"start": metrics.aggregate.start})
        batcher = SimpleNamespace(state="starting", queue=SimpleNamespace(pending={}))
        lifecycle = Lifecycle(None, Mock(), batcher, metrics, {})
        lifecycle.supervise = AsyncMock(side_effect=lambda: None)
        ctx = lifecycle.serve(None)
        await anext(ctx)
        await asyncio.sleep(0)
        await lifecycle.drain(None)
        with self.assertRaises(StopAsyncIteration):
            await anext(ctx)
        rows = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([row["event"] for row in rows], ["draining", "stopped", "aggregate"])
        self.assertEqual(rows[-1]["http_status"], {"200": 1})
        self.assertTrue(rows[-1]["final"])

    def test_report_interval_limits(self):
        import os
        from unittest.mock import patch

        from config import Config

        for valid in (30, 60, 120):
            with patch.dict(os.environ, {"AGGREGATE_INTERVAL_S": str(valid)}):
                self.assertEqual(Config.from_env().aggregate_interval, valid)
        for invalid in (0, 29, 121):
            with patch.dict(os.environ, {"AGGREGATE_INTERVAL_S": str(invalid)}):
                with self.assertRaises(ValueError):
                    Config.from_env()

    async def test_periodic_cadence_with_mock_clock(self):
        import asyncio
        import io
        from types import SimpleNamespace
        from unittest.mock import patch

        from metrics import Metrics

        metrics = Metrics(stream=io.StringIO(), interval=30)
        start = metrics.aggregate.start
        tick = start
        seen = []

        async def advance(seconds):
            nonlocal tick
            tick += seconds

        async def observe(event, **fields):
            seen.append((event, round(tick - start), fields["final"]))
            if len(seen) == 2:
                raise asyncio.CancelledError

        with (
            patch("metrics.asyncio.sleep", side_effect=advance),
            patch("metrics.time", monotonic=lambda: tick, time=lambda: 0),
            patch.object(metrics, "event", side_effect=observe),
            patch.object(
                metrics.resources, "sample", return_value={"gpu": {"utilization_pct": 50}}
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            await metrics.report(SimpleNamespace(pending={}))
        self.assertEqual(seen, [("aggregate", 30, False), ("aggregate", 60, False)])
        self.assertEqual(metrics.gpu_busy_ms, 30000)
