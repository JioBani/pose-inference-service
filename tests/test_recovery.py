import asyncio
import io
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from admission import Admission, Busy, RetryBudget
from batching import Batcher
from engine import FatalInferenceError, RealBackend
from lifecycle import Lifecycle
from metrics import Metrics
from pose_core import service_predict
from pose_decode import DeviceError, ModelError, SingleImageOOM
from timing import active_stage


class SplitTests(unittest.TestCase):
    def test_splits_only_failing_groups(self):
        for maximum, expected in (
            (2, [(0, 1, 2, 3), (0, 1), (2, 3)]),
            (1, [(0, 1, 2, 3), (0, 1), (0,), (1,), (2, 3), (2,), (3,)]),
        ):
            with self.subTest(maximum=maximum):
                calls = []
                cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock())

                def predict(items):
                    calls.append(tuple(items))
                    if len(items) > maximum:
                        raise MemoryError("injected")
                    return items

                self.assertEqual(service_predict(predict, list(range(4)), cuda), list(range(4)))
                self.assertEqual(calls, expected)
                self.assertEqual(cuda.empty_cache.call_count, sum(len(g) > maximum for g in calls))

    def test_second_half_oom_keeps_first_half_and_sibling(self):
        calls = []

        def predict(items):
            calls.append(tuple(items))
            if 2 in items:
                raise MemoryError("injected allocation failure")
            return items

        cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock())
        a, b, failure, d = service_predict(predict, list(range(4)), cuda)
        self.assertEqual((a, b, d), (0, 1, 3))
        self.assertIsInstance(failure, SingleImageOOM)
        self.assertIn("predict:", str(failure))
        self.assertEqual(calls, [(0, 1, 2, 3), (0, 1), (2, 3), (2,), (3,)])

    def test_retry_budget_filters_each_row_before_each_attempt(self):
        now = [100.0]
        calls, published = [], []

        def predict(images):
            calls.append(list(images))
            now[0] += 1.36
            if len(images) > 1:
                raise MemoryError("oom")
            return list(images)

        budget = RetryBudget([102, 110, 110, 104], 0.5, lambda i, row: published.append((i, row)))
        cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock())
        with patch("pose_core.monotonic", side_effect=lambda: now[0]):
            rows = service_predict(predict, list(range(4)), cuda, budget)
        self.assertEqual(calls, [[0, 1, 2, 3], [1], [2]])
        self.assertEqual([rows[i] for i in (1, 2)], [1, 2])
        self.assertTrue(
            all(isinstance(rows[i], Busy) and rows[i].reason == "deadline" for i in (0, 3))
        )
        self.assertEqual([i for i, _ in published], [0, 1, 3, 2])


class SupervisorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = RealBackend(1, error_limit=2)
        self.addCleanup(self.engine.close)
        self.engine.prepare = AsyncMock()
        self.engine.core = SimpleNamespace(
            cuda=SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock())
        )
        self.engine.decode_batch = AsyncMock(
            side_effect=lambda bodies: [np.array(b) for b in bodies]
        )
        self.stream = io.StringIO()
        self.batcher = Batcher(
            self.engine, Admission(4, 1, "fifo"), 4, 0, Metrics(stream=self.stream)
        )

    async def dispatch(self, values):
        replies = [self.batcher.queue.admit(value) for value in values]
        jobs = self.batcher.queue.take(4)
        await self.batcher.dispatch(jobs)
        return await asyncio.gather(*replies, return_exceptions=True)

    async def test_mixed_failure_streak_and_fatal_log(self):
        def predict(images):
            if any(int(i) == 2 for i in images):
                raise MemoryError("fixture OOM")
            return [dict(id=int(i)) for i in images]

        self.engine.core.predict = predict
        for _ in range(3):
            rows = await self.dispatch(range(4))
            self.assertEqual([rows[i]["id"] for i in (0, 1, 3)], [0, 1, 3])
            self.assertEqual(rows[2].reason, "backend_error")
            self.assertEqual(self.engine.consecutive_errors, 0)
        await self.dispatch([2, 2, 2, 2])
        self.assertEqual(self.engine.consecutive_errors, 1)
        await self.dispatch(range(4))
        self.assertEqual(self.engine.consecutive_errors, 0)
        await self.dispatch([2])
        replies = [self.batcher.queue.admit(2) for _ in range(4)]
        lifecycle = Lifecycle(
            SimpleNamespace(backend="real", startup_timeout=1),
            self.engine,
            self.batcher,
            self.batcher.metrics,
            {},
        )
        with patch("lifecycle.threading.Timer") as timer:
            await lifecycle.supervise()
        timer.assert_called_once_with(1, unittest.mock.ANY, args=(1,))
        timer.return_value.start.assert_called_once()
        self.assertFalse(self.batcher.ready)
        answers = await asyncio.gather(*replies, return_exceptions=True)
        self.assertTrue(
            all(isinstance(row, Busy) and row.reason == "backend_error" for row in answers)
        )
        fatal = json.loads(self.stream.getvalue().splitlines()[-1])
        self.assertEqual((fatal["event"], fatal["health"]), ("fail_stop", 503))
        self.assertEqual(
            [entry["type"] for entry in fatal["trace"]], ["FatalInferenceError", "SingleImageOOM"]
        )
        self.assertTrue(any("dispatch" in f for f in fatal["trace"][0]["frames"]))
        self.assertNotIn("detail", fatal["trace"][1])

    async def test_large_only_oom_does_not_increment_streak(self):
        self.engine.core.predict = Mock(side_effect=MemoryError("allocation"))
        small = np.zeros((2, 2, 3), dtype=np.uint8)
        phone = np.broadcast_to(np.uint8(0), (4000, 6000, 3))
        for image in (phone, phone.transpose(1, 0, 2)):
            with patch.object(
                self.engine, "decode_batch", AsyncMock(side_effect=lambda _, image=image: [image])
            ):
                for _ in range(3):
                    rows = await self.engine.predict([b"jpeg"])
                    self.assertIsInstance(rows[0], SingleImageOOM)
                    self.assertEqual(self.engine.consecutive_errors, 0)
        with patch.object(self.engine, "decode_batch", AsyncMock(return_value=[phone, small])):
            await self.engine.predict([b"a", b"b"])
            self.assertEqual(self.engine.consecutive_errors, 1)
        self.assertEqual(self.engine.core.cuda.empty_cache.call_count, 9)

    async def test_invalid_image_with_large_oom_leaves_existing_streak_unchanged(self):
        self.engine.core.predict = Mock(side_effect=MemoryError("allocation"))
        self.engine.consecutive_errors = 1
        phone = np.broadcast_to(np.uint8(0), (4000, 6000, 3))
        self.engine.decode_batch = AsyncMock(return_value=[None, phone])
        for _ in range(3):
            invalid, oversized_failure = await self.engine.predict([b"bad jpeg", b"large jpeg"])
            self.assertIsNone(invalid)
            self.assertIsInstance(oversized_failure, SingleImageOOM)
            self.assertEqual(self.engine.consecutive_errors, 1)

    async def test_whole_group_cuda_failure_keeps_invalid_row_and_fatal_cause(self):
        driver_error = RuntimeError("CUDA driver error")
        self.engine.core.predict = Mock(side_effect=driver_error)
        self.engine.decode_batch = AsyncMock(return_value=[None, np.zeros((2, 2, 3), np.uint8)])
        for expected in (1, 2):
            invalid, failure = await self.engine.predict([b"bad", b"valid"])
            self.assertIsNone(invalid)
            self.assertIsInstance(failure, DeviceError)
            self.assertEqual(self.engine.consecutive_errors, expected)
        self.assertIs(self.engine.failure_cause, driver_error)
        self.assertIsNotNone(driver_error.__traceback__)

    async def test_model_failure_counts_at_any_size(self):
        self.engine.core.predict = Mock(side_effect=ValueError("invalid model output"))
        for shape, expected in (((4000, 6000, 3), 1), ((10, 10, 3), 2)):
            with patch("engine.decode", return_value=np.broadcast_to(np.uint8(0), shape)):
                (failure,) = await self.engine.predict([b"valid"])
            self.assertIsInstance(failure, ModelError)
            self.assertEqual(self.engine.consecutive_errors, expected)

    async def test_main_watchdog_excludes_reference_occupancy(self):
        loop = asyncio.get_running_loop()
        self.engine.timeout = 0.025
        self.engine.reference_work = loop.create_future()
        loop.call_later(0.09, self.engine.reference_work.set_result, None)
        self.engine._predict = AsyncMock(return_value=[{}])
        self.assertEqual(await self.engine.predict([0]), [{}])

        async def stall(_):
            await asyncio.sleep(2)

        self.engine._predict = stall
        with self.assertRaises(FatalInferenceError):
            await self.engine.predict([0])

    async def test_permanent_reference_occupancy_is_fatal(self):
        self.engine.reference_work = asyncio.get_running_loop().create_future()
        with self.assertRaisesRegex(FatalInferenceError, "occupied"):
            await self.engine.await_reference_release(0.015)
        self.engine.reference_work.cancel()

    async def test_timeout_ignores_unfinished_stage_metrics(self):
        release = threading.Event()
        entered = threading.Event()
        finished = threading.Event()

        def predict(images):
            with active_stage("pose_pipeline"):
                entered.set()
                release.wait(2)
            finished.set()
            return [dict(id=0)]

        class UnavailableMetrics(dict):
            def __getitem__(self, key):
                raise RuntimeError("unfinished sample")

        self.engine.core.predict = predict
        self.engine.timeout = 0.2
        self.batcher.metrics.stage_ms = UnavailableMetrics()
        reply = self.batcher.queue.admit(0)
        try:
            with self.assertRaisesRegex(FatalInferenceError, "inference timeout"):
                await self.batcher.dispatch(self.batcher.queue.take(1))
            self.assertTrue(entered.is_set())
            self.assertFalse(finished.is_set())
            with self.assertRaisesRegex(Busy, "backend_error"):
                await reply
        finally:
            release.set()
            await asyncio.to_thread(finished.wait, 2)
