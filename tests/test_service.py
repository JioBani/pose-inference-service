import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app
import cv2
import numpy as np
from admission import Admission, Busy, Receivers
from aiohttp.test_utils import TestClient, TestServer
from app import application
from batching import Batcher
from engine import RealBackend
from metrics import Metrics
from pose_decode import InvalidPrediction, ModelError, pose_row
from preprocess import decode


def jpeg(value=1):
    return cv2.imencode(".jpg", np.full((12, 12, 3), value, np.uint8))[1].tobytes()


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_and_lifo_overflow(self):
        for policy, reason in (("fifo", "queue_full"), ("lifo", "evicted")):
            queue = Admission(2, 1, policy)
            first, second = [queue.admit(body) for body in (b"a", b"b")]
            if policy == "fifo":
                with self.assertRaises(Busy) as failure:
                    queue.admit(b"c")
                expected = [b"a", b"b"]
            else:
                queue.admit(b"c")
                with self.assertRaises(Busy) as failure:
                    await first
                expected = [b"c", b"b"]
            self.assertEqual(failure.exception.reason, reason)
            selected = await Batcher(None, queue, 2, 0, Metrics()).next_batch()
            self.assertEqual([job.body for job in selected.values()], expected)
            for reply in selected:
                reply.cancel()

    async def test_partial_batch_and_expiry(self):
        queue = Admission(2, 0.03, "fifo")
        reply = queue.admit(b"x")
        self.assertEqual(
            list(await Batcher(None, queue, 2, 0.005, Metrics()).next_batch()), [reply]
        )
        reply.cancel()
        pending = queue.admit(b"x")
        with self.assertRaisesRegex(Busy, "deadline"):
            await pending
        self.assertFalse(queue.pending)

    def test_receiving_slot_released_on_error(self):
        receivers = Receivers(1)
        with self.assertRaisesRegex(Busy, "receiving_full"), receivers.slot(), receivers.slot():
            pass
        self.assertEqual(receivers.active, 0)


class CodecTests(unittest.TestCase):
    def test_missing_eoi_matches_file_decoder(self):
        raw = cv2.imencode(
            ".jpg", np.random.default_rng(123).integers(0, 256, (37, 61, 3), dtype=np.uint8)
        )[1].tobytes()
        with tempfile.TemporaryDirectory() as path:
            target = Path(path) / "frame.jpg"
            for body in (raw, raw[:-2]):
                target.write_bytes(body)
                np.testing.assert_array_equal(decode(body), cv2.imread(str(target)))


class CpuModel:
    class cuda:
        OutOfMemoryError = MemoryError

    def predict(self, images):
        rows = []
        for image in images:
            mark = int(image[0, 0, 0])
            if mark == 42:
                rows.append(InvalidPrediction("nonfinite coordinate"))
                continue
            rows.append({"keypoints_2d": [[mark, 1]] * 133, "keypoints_3d": [[mark, 1, 2]] * 133})
        return rows


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_reports_backend_in_both_states(self):
        from http_routes import Routes

        for backend in ("real", "fake", "mock"):
            for ready in (False, True):
                routes = Routes(
                    SimpleNamespace(backend=backend, receiving=1),
                    SimpleNamespace(ready=ready),
                    Mock(),
                )
                response = await routes.health(Mock())
                self.assertEqual(response.status, 200 if ready else 503)
                self.assertEqual(response.headers["X-Backend"], backend)
                self.assertFalse(response.body)

    async def client(self, **env):
        settings = {"BACKEND": "fake", "BATCH_WAIT_MS": "2", "FAKE_BATCH_MS": "1", **env}
        context = patch.dict(os.environ, settings)
        context.start()
        self.addCleanup(context.stop)
        client = TestClient(TestServer(application(io.StringIO())))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        for _ in range(100):
            if (await client.get("/health")).status == 200:
                return client
            await asyncio.sleep(0.005)
        self.fail("warm-up did not finish")

    async def send(self, client, body, rid="sample"):
        return await client.post("/infer", data=body, headers={"X-Request-Id": rid})

    async def test_overload_counts_infer_and_success_on_real_http_routing(self):
        client = await self.client(
            OVERLOAD_SWITCH="1",
            OVERLOAD_CAPACITY_RPS="12",
            BATCH_SIZE="1",
            QUEUE_LIMIT="2",
            BATCH_WAIT_MS="0",
        )
        body = jpeg()
        self.assertEqual((await self.send(client, body)).status, 200)
        self.assertEqual((await client.post("/infer", data=body)).status, 400)
        self.assertEqual((await client.get("/health")).status, 200)
        metrics = client.app[app.METRICS]
        policy = metrics.overload
        self.assertEqual(sum(x["arrivals"] for x in policy.history) + policy.current["arrivals"], 2)
        self.assertEqual(sum(x["ok"] for x in policy.history) + policy.current["ok"], 1)
        self.assertEqual(metrics.summary(0)["overload"]["mode"], "fp32")

    async def test_slow_upload_starts_queue_deadline_after_read(self):
        client = await self.client(QUEUE_TIMEOUT_MS="500")

        async def slow():
            body = jpeg()
            yield body[:12]
            await asyncio.sleep(0.65)
            yield body[12:]

        self.assertEqual((await self.send(client, slow())).status, 200)

    async def test_upload_timeout_releases_receiver(self):
        client = await self.client(RECEIVE_TIMEOUT_MS="30", MAX_RECEIVING="1")

        async def slow():
            yield b"x"
            await asyncio.sleep(0.12)
            yield b"y"

        self.assertEqual((await self.send(client, slow())).status, 408)
        self.assertEqual(client.app[app.METRICS].timeouts["receive"], 1)
        self.assertEqual((await self.send(client, jpeg())).status, 200)

    async def test_idle_worker_recovers_after_slow_sample(self):
        client = await self.client(REQUEST_DEADLINE_MS="50", BATCH_SIZE="1")
        batcher = next(
            r.handler.__self__.batcher for r in client.app.router.routes() if r.method == "POST"
        )
        loop = asyncio.get_running_loop()
        clock = Mock(return_value=loop.time())
        elapsed = iter((0.100, 0.001))

        async def predict(bodies):
            clock.return_value += next(elapsed)
            return [{"ok": True} for _ in bodies]

        with (
            patch.object(loop, "time", clock),
            patch("http_routes.monotonic", clock),
            patch("batching.monotonic", clock),
            patch.object(batcher.engine, "predict", side_effect=predict) as engine,
        ):
            response = await self.send(client, jpeg())
            self.assertEqual(
                (response.status, response.headers["X-Rejection-Reason"]), (503, "deadline")
            )
            self.assertAlmostEqual(batcher.estimate(clock()), 0.100)
            response = await self.send(client, jpeg())
            self.assertEqual(response.status, 200)
            self.assertEqual(engine.await_count, 2)
            self.assertAlmostEqual(batcher.durations[-1][1], 0.001)

    async def test_queued_request_rechecks_budget_before_inference(self):
        client = await self.client(REQUEST_DEADLINE_MS="135", BATCH_SIZE="1")
        batcher = next(
            r.handler.__self__.batcher for r in client.app.router.routes() if r.method == "POST"
        )
        loop = asyncio.get_running_loop()
        clock = Mock(return_value=loop.time())
        entered, release = asyncio.Event(), asyncio.Event()
        batcher.durations.append((clock(), 0.090))

        async def predict(bodies):
            entered.set()
            await release.wait()
            return [{"ok": True} for _ in bodies]

        with (
            patch.object(loop, "time", clock),
            patch("http_routes.monotonic", clock),
            patch("batching.monotonic", clock),
            patch.object(batcher.engine, "predict", side_effect=predict) as engine,
        ):
            front = asyncio.create_task(self.send(client, jpeg(), "front"))
            await entered.wait()
            batcher.queue.changed.clear()
            queued = asyncio.create_task(self.send(client, jpeg(), "queued"))
            admitted = asyncio.create_task(batcher.queue.changed.wait())
            try:
                await asyncio.wait((admitted, queued), return_when=asyncio.FIRST_COMPLETED)
                self.assertFalse(queued.done(), "queued request should pass initial admission")
                (job,) = batcher.queue.pending.values()
                self.assertAlmostEqual(job.request_deadline - clock(), 0.135)
                # The front batch consumes 90 ms only after the second request enters the queue.
                clock.return_value += 0.090
                self.assertAlmostEqual(job.request_deadline - clock(), 0.045)
            finally:
                admitted.cancel()
                release.set()
                first, reply = await asyncio.gather(front, queued)
            self.assertEqual(first.status, 200)
            self.assertEqual(reply.status, 503)
            self.assertEqual(reply.headers.get("X-Rejection-Reason"), "deadline")
            engine.assert_awaited_once()

    async def test_lifo_direct_exemption_expires_after_overtake(self):
        class TimedEngine:
            async def predict(self, bodies):
                await asyncio.sleep(0.09)
                return [dict(ok=True) for body in bodies]

        batcher = Batcher(TimedEngine(), Admission(2, 1, "lifo"), 1, 0, Metrics())
        worker = asyncio.create_task(batcher.run())
        try:
            await asyncio.sleep(0)
            now = time.monotonic()
            short = asyncio.create_task(batcher.submit(b"first", request_deadline=now + 0.135))
            long = asyncio.create_task(batcher.submit(b"second", request_deadline=now + 0.5))
            self.assertEqual(await long, {"ok": True})
            with self.assertRaisesRegex(Busy, "deadline"):
                await short
            self.assertEqual(len(batcher.durations), 1)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def test_predictive_rejections_expire_and_probe(self):
        queue = Admission(4, 1, "fifo")
        b = Batcher(None, queue, 1, 0, Metrics(), model_timeout=0.3)
        b.state = "ready"
        b.active = True
        now = time.monotonic()
        b.durations.extend([(now - 61, 2.0), (now, 0.9)])
        self.assertEqual(b.estimate(now), 0.3)
        self.assertEqual(len(b.durations), 1)
        for _ in range(3):
            with self.assertRaisesRegex(Busy, "deadline"):
                await b.submit(b"x", request_deadline=now + 0.1)
        probe = asyncio.create_task(b.submit(b"x", request_deadline=now + 0.1))
        await asyncio.sleep(0)
        for reply in queue.take(1, estimate=0.3):
            reply.set_result("probed")
        self.assertEqual(await probe, "probed")
        self.assertEqual(b.estimate(now + 60), 0)

    async def test_mixed_batch_retains_ids_and_matches_answers(self):
        with patch("pose_core.PoseCore", CpuModel):
            client = await self.client(
                BACKEND="real", BATCH_SIZE="4", BATCH_WAIT_MS="20", MODEL_ERROR_LIMIT="1"
            )
            for _ in range(3):
                replies = await asyncio.gather(
                    *(self.send(client, jpeg(i), str(i)) for i in (3, 42, 9, 17))
                )
                for i, reply in zip((3, 42, 9, 17), replies):
                    if i == 42:
                        self.assertEqual(
                            (reply.status, reply.headers["X-Rejection-Reason"]),
                            (422, "invalid_prediction"),
                        )
                    else:
                        self.assertEqual(reply.status, 200)
                        self.assertEqual(
                            await reply.json(),
                            {
                                "request_id": str(i),
                                "keypoints_2d": [[i, 1]] * 133,
                                "keypoints_3d": [[i, 1, 2]] * 133,
                            },
                        )
                self.assertEqual((await client.get("/health")).status, 200)

    async def test_subgroup_failures_preserve_http_coordinates_and_health(self):
        class Failing(CpuModel):
            class cuda:
                OutOfMemoryError = MemoryError
                empty_cache = staticmethod(lambda: None)

            mode = "b2"
            batch_ids = ()

            def predict(self, images):
                marks = [int(im[0, 0, 0]) for im in images]
                if len(marks) == 4:
                    type(self).batch_ids = tuple(marks)
                    raise MemoryError("split batch")
                if not self.batch_ids:
                    return super().predict(images)
                *_, sibling, failing = self.batch_ids
                if failing in marks and len(marks) == 2 and self.mode != "b2":
                    raise MemoryError("injected")
                if failing in marks:
                    raise ValueError("injected row shape")
                if marks == [sibling] and self.mode == "mixed":
                    raise MemoryError("injected leaf")
                return super().predict(images)

        with patch("pose_core.PoseCore", Failing):
            client = await self.client(
                BACKEND="real",
                BATCH_SIZE="4",
                BATCH_WAIT_MS="1000",
                QUEUE_TIMEOUT_MS="2000",
                MODEL_ERROR_LIMIT="1",
                QUEUE_POLICY="fifo",
            )
            for mode, request_ids, statuses in (
                ("b2", (3, 0, 2, 1), (200, 200, 500, 500)),
                ("b1", (1, 3, 0, 2), (200, 200, 200, 500)),
                ("mixed", (2, 1, 3, 0), (200, 200, 503, 500)),
            ):
                Failing.mode = mode
                Failing.batch_ids = ()
                replies = await asyncio.gather(
                    *(self.send(client, jpeg(i), str(i)) for i in request_ids)
                )
                self.assertCountEqual(Failing.batch_ids, request_ids)
                expected = dict(zip(Failing.batch_ids, statuses, strict=True))
                for i, resp in zip(request_ids, replies, strict=True):
                    self.assertEqual(resp.status, expected[i], f"{mode}: request {i}")
                    if resp.status == 200:
                        self.assertEqual(
                            await resp.json(),
                            {
                                "request_id": str(i),
                                "keypoints_2d": [[i, 1]] * 133,
                                "keypoints_3d": [[i, 1, 2]] * 133,
                            },
                        )
                self.assertEqual((await client.get("/health")).status, 200)

    async def test_device_failure_matrix(self):
        from admission import RetryBudget
        from pose_core import service_predict

        # A marker in each decoded JPEG selects its outcome, independent of FIFO/LIFO order.
        ok, oom, late, model_error, large_oom, large_error, invalid, driver = range(1, 9)

        class FailingModel(CpuModel):
            class cuda:
                OutOfMemoryError = MemoryError
                empty_cache = staticmethod(lambda: None)

            def predict(self, images):
                if all(im[0, 0, 0] == driver for im in images):
                    raise RuntimeError("CUDA driver error")
                if len(images) > 1:
                    raise MemoryError("split fixture")
                mark = int(images[0][0, 0, 0])
                if mark in (oom, large_oom):
                    raise MemoryError("fixture OOM")
                if mark in (model_error, large_error):
                    raise ValueError("fixture model error")
                return super().predict(images)

        def decode_size(body):
            image = decode(body)
            if image is not None and image[0, 0, 0] in (large_oom, large_error, driver):
                return np.broadcast_to(image[0, 0], (4000, 6000, 3))
            return image

        def expire_marked(predict, images, cuda, budget, indices):
            deadlines = list(budget.deadlines)
            for i, image in zip(indices, images, strict=True):
                if image[0, 0, 0] == late:
                    deadlines[i] = 0
            return service_predict(
                predict,
                images,
                cuda,
                RetryBudget(deadlines, budget.estimate, budget.publish),
                indices,
            )

        async def finished(batcher):
            while batcher.active:
                await asyncio.sleep(0.001)

        status_by_mark = {
            ok: 200,
            oom: 503,
            late: 503,
            model_error: 500,
            large_oom: 503,
            large_error: 500,
            driver: 503,
            invalid: 400,
        }
        for marks, initial, streaks in (
            ((oom, oom, late, late), 0, (1, 2, 3)),
            ((invalid, oom, oom, oom), 0, (1, 2, 3)),
            ((invalid, late, oom, late), 0, (1, 2, 3)),
            ((late, model_error, late, late), 0, (1, 2, 3)),
            ((large_oom,), 1, (1, 1, 1)),
            ((invalid, large_oom), 1, (1, 1, 1)),
            ((large_error, large_oom, invalid, late), 0, (1, 2, 3)),
            ((driver,) * 4, 0, (1, 2, 3)),
            ((invalid, invalid), 1, (1, 1, 1)),
            ((late, invalid, late), 1, (1, 1, 1)),
            ((ok, invalid, oom, late), 2, (0, 0, 0)),
        ):
            with (
                self.subTest(marks=marks),
                patch("pose_core.PoseCore", FailingModel),
                patch("engine.decode", decode_size),
                patch("pose_core.service_predict", expire_marked),
                patch("lifecycle.threading.Timer") as exit_timer,
            ):
                client = await self.client(
                    BACKEND="real",
                    BATCH_SIZE=str(len(marks)),
                    BATCH_WAIT_MS="1000",
                    QUEUE_TIMEOUT_MS="2000",
                    MODEL_ERROR_LIMIT="3",
                )
                routes = next(
                    r.handler.__self__ for r in client.app.router.routes() if r.method == "POST"
                )
                engine = routes.batcher.engine
                engine.consecutive_errors = initial
                for expected in streaks:
                    replies = await asyncio.gather(
                        *(
                            self.send(client, b"bad jpeg" if m == invalid else jpeg(m), str(i))
                            for i, m in enumerate(marks)
                        )
                    )
                    for mark, reply in zip(marks, replies, strict=True):
                        self.assertEqual(reply.status, status_by_mark[mark])
                        if reply.status == 503:
                            self.assertEqual(
                                reply.headers["X-Rejection-Reason"],
                                "deadline" if mark == late else "backend_error",
                            )
                    # Split retries can publish individual responses before batch accounting.
                    await asyncio.wait_for(finished(routes.batcher), 2)
                    self.assertEqual(engine.consecutive_errors, expected)
                    self.assertEqual(
                        (await client.get("/health")).status, 503 if expected == 3 else 200
                    )
                await client.close()
                if streaks[-1] == 3:
                    exit_timer.assert_called_once_with(1, unittest.mock.ANY, args=(1,))
                    exit_timer.return_value.start.assert_called_once()
                else:
                    exit_timer.assert_not_called()

    async def test_retry_crossing_ten_seconds_cannot_return_http_success(self):
        now = [time.monotonic()]
        first_received = threading.Event()

        class SlowRetry(CpuModel):
            late_mark = None

            class cuda:
                OutOfMemoryError = MemoryError
                empty_cache = staticmethod(lambda: None)

            def predict(self, images):
                if len(images) > 1:
                    self.late_mark = int(images[-1][0, 0, 0])
                    now[0] += 1
                    raise MemoryError("retry separately")
                if int(images[0][0, 0, 0]) == self.late_mark:
                    if not first_received.wait(2):
                        raise AssertionError("First subgroup was not delivered")
                    now[0] += 10
                return super().predict(images)

        with patch("pose_core.PoseCore", SlowRetry):
            client = await self.client(
                BACKEND="real",
                BATCH_SIZE="2",
                QUEUE_POLICY="fifo",
                BATCH_WAIT_MS="1000",
                QUEUE_TIMEOUT_MS="2000",
            )
            with (
                patch("pose_core.monotonic", side_effect=lambda: now[0]),
                patch("http_routes.monotonic", side_effect=lambda: now[0]),
            ):
                requests = {
                    asyncio.create_task(self.send(client, jpeg(i), str(i))): str(i) for i in (2, 1)
                }
                try:
                    done, pending = await asyncio.wait(
                        requests, return_when=asyncio.FIRST_COMPLETED
                    )
                    (first_task,) = done
                    first = first_task.result()
                    self.assertEqual(first.status, 200)
                    self.assertEqual((await first.json())["request_id"], requests[first_task])
                finally:
                    first_received.set()
                (late_task,) = pending
                late = await late_task
            self.assertEqual((late.status, late.headers["X-Rejection-Reason"]), (503, "deadline"))
            self.assertEqual(await late.read(), b"")

    async def test_response_prepare_checks_absolute_deadline_after_serialization(self):
        from http_routes import PredictionResponse

        client = await self.client()
        prepare = PredictionResponse.prepare

        async def at_boundary(response, request):
            with patch("http_routes.monotonic", return_value=response.deadline):
                return await prepare(response, request)

        with patch.object(PredictionResponse, "prepare", at_boundary):
            response = await self.send(client, jpeg())
        self.assertEqual(
            (response.status, response.headers["X-Rejection-Reason"]), (503, "deadline")
        )
        self.assertEqual(await response.read(), b"")
        self.assertNotEqual(response.headers.get("Content-Type"), "application/json")
        self.assertEqual(response.headers["X-Rejection-Detail"], "deadline.response_prepare")
        self.assertEqual(client.app[app.METRICS].timeouts["response_prepare"], 1)

    async def test_internal_batch_error_counted_once_without_retry(self):
        engine = RealBackend(1, error_limit=2)
        self.addCleanup(engine.close)
        engine.core = CpuModel()
        with patch.object(
            engine.core, "predict", side_effect=ValueError("Pose batch size mismatch")
        ) as predict:
            for count in (1, 2):
                rows = await engine.predict([jpeg(), jpeg()])
                self.assertTrue(all(isinstance(row, ModelError) for row in rows))
                self.assertEqual(predict.call_count, count)
                self.assertEqual(engine.fatal_model_error, count == 2)

    async def test_malformed_output_row_leaves_peers_valid(self):
        valid = SimpleNamespace(
            pred_instances=SimpleNamespace(
                transformed_keypoints=np.ones((133, 2)), keypoints=np.ones((133, 3))
            )
        )
        missing = SimpleNamespace(pred_instances=SimpleNamespace())
        invalid = SimpleNamespace(
            pred_instances=SimpleNamespace(
                transformed_keypoints=np.full((133, 2), np.nan), keypoints=np.ones((133, 3))
            )
        )
        self.assertIsInstance(pose_row(valid), dict)
        self.assertIsInstance(pose_row(missing), ModelError)
        self.assertIsInstance(pose_row(invalid), InvalidPrediction)
        with patch("pose_core.PoseCore", CpuModel):
            client = await self.client(BACKEND="real", BATCH_SIZE="3", BATCH_WAIT_MS="25")
            loop = asyncio.get_running_loop()
            outputs = [pose_row(valid), pose_row(missing), pose_row(invalid)]
            # Keep the collection window open until the three HTTP uploads finish.
            with (
                patch.object(loop, "time", return_value=loop.time()),
                patch.object(
                    CpuModel,
                    "predict",
                    side_effect=lambda images: [outputs[int(image[0, 0, 0])] for image in images],
                ) as predict,
            ):
                replies = await asyncio.gather(
                    *(self.send(client, jpeg(i), str(i)) for i in range(3))
                )
                self.assertEqual([r.status for r in replies], [200, 500, 422])
                self.assertEqual(predict.call_count, 1)
                metrics = client.app[app.METRICS]
                self.assertEqual((metrics.errors, metrics.last_error), (1, "ModelError"))

    async def test_cancelled_receiver_releases_slot_and_is_counted(self):
        from aiohttp.test_utils import make_mocked_request
        from http_routes import Routes

        cfg = SimpleNamespace(receiving=1, body_bytes=4096, request_deadline=10, receive_timeout=5)
        metrics = Metrics(stream=io.StringIO())
        routes = Routes(cfg, SimpleNamespace(ready=True, accepting=True, http_inflight=0), metrics)
        reading = asyncio.Event()

        async def block(request):
            reading.set()
            await asyncio.Future()

        request = make_mocked_request("POST", "/infer", headers={"X-Request-Id": "cancel"})
        with patch.object(routes, "read_body", block):
            task = asyncio.create_task(routes.infer(request))
            await asyncio.wait_for(reading.wait(), timeout=1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(routes.receivers.active, 0)
        self.assertEqual(metrics.summary(0)["cancelled"], 1)
        self.assertEqual(metrics.summary(0)["cancelled"], 1)

    async def test_all_input_error_counters(self):
        client = await self.client(MAX_BODY_BYTES="1024")
        routes = next(r.handler.__self__ for r in client.app.router.routes() if r.method == "POST")
        self.assertEqual((await self.send(client, b"x")).status, 400)
        self.assertEqual((await self.send(client, b"x" * 1025)).status, 413)
        self.assertEqual(
            (
                await client.post(
                    "/infer", data=b"x", headers={"X-Request-Id": "x", "Content-Encoding": "gzip"}
                )
            ).status,
            415,
        )
        self.assertEqual((await client.post("/infer", data=b"x")).status, 400)
        summary = routes.metrics.summary(0)
        self.assertEqual(summary["http_status"], {"400": 2, "413": 1, "415": 1})
        self.assertEqual(sum(summary["rejected_all_by_reason"].values()), 4)


class LoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_failure_summary_and_shutdown_share_rolling_log_budget(self):
        timestamps = []

        class Sink(io.StringIO):
            def write(self, line):
                if line.strip():
                    timestamps.append(time.monotonic())
                return super().write(line)

        metrics = Metrics(stream=Sink())
        self.addCleanup(metrics.close)
        for name in ("starting", "ready", "fail_stop", "summary", "draining", "stopped"):
            await metrics.event(name)
        self.assertEqual(len(timestamps), 6)
        for start, third in zip(timestamps, timestamps[2:]):
            self.assertGreaterEqual(third - start, 1)

    def test_engine_identity_in_both_summary_profiles(self):
        for profile in ("verbose", "normal"):
            for backend in ("fake", "real", "mock"):
                with patch("metrics.Resources"):
                    self.assertEqual(Metrics(profile, backend).summary(0)["backend"], backend)

    async def test_rate_profiles_and_native_dump(self):
        sink = io.StringIO()
        metrics = Metrics("verbose", stream=sink)
        await metrics.event("starting")
        await metrics.event("ready")
        metrics.native.observe("stderr", "CUDA runtime warning 12")
        metrics.native.observe("stderr", "CUDA runtime warning 15")
        await metrics.event("fail_stop", native=metrics.native.snapshot(recent=True))
        lines = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([row["event"] for row in lines], ["starting", "ready", "fail_stop"])
        self.assertTrue(all("target" in line for line in lines))
        native = lines[-1]["native"]
        self.assertEqual(native["counts"], {"stderr.cuda": 2})
        self.assertNotIn("first", native)
        for i in range(5):
            metrics.finished("private-id", 200, {"start": time.monotonic() - i})
        summary = metrics.summary(0)
        self.assertEqual(summary["http_status"], {"200": 5})
        self.assertNotIn("private-id", json.dumps(summary))


class StartupTests(unittest.TestCase):
    def run_app(self, **settings):
        return subprocess.run(
            [sys.executable, "-B", str(Path(app.__file__).resolve())],
            env={**os.environ, "BACKEND": "fake", "HOST": "127.0.0.1", **settings},
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_invalid_config_exits_two_with_one_line(self):
        proc = self.run_app(LOG_PROFILE="typo")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(len((proc.stdout + proc.stderr).splitlines()), 1)
        self.assertEqual(json.loads(proc.stdout)["event"], "config_error")

    def test_deployment_defaults(self):
        from config import Config, ModelOptions

        with patch.dict(os.environ, {}, clear=True):
            config = Config.from_env()
            self.assertEqual(
                (config.policy, config.capacity, config.batch, config.window), ("lifo", 4, 4, 0)
            )
            self.assertEqual(
                (config.pixels, config.body_bytes, config.receiving), (108_000_000, 64 << 20, 16)
            )
            self.assertEqual(config.backend, "real")
            self.assertEqual(config.log_profile, "verbose")
            self.assertTrue(ModelOptions.from_env().det_fastpath)
            self.assertTrue(ModelOptions.from_env().fast_decode)
            with patch.dict(os.environ, PIPELINE_PREFETCH="ignored"):
                self.assertNotIn("PIPELINE_PREFETCH", app.startup_settings(Config.from_env()))

    def test_invalid_settings_report_key_before_start(self):
        for env, name in (
            ({"QUEUE_LIMIT": "2"}, "QUEUE_LIMIT"),
            ({"REQUEST_DEADLINE_MS": "10001"}, "REQUEST_DEADLINE_MS"),
            ({"MAX_IMAGE_PIXELS": "oops"}, "MAX_IMAGE_PIXELS"),
            ({"DET_FASTPATH": "yes"}, "DET_FASTPATH"),
            ({"GPU_MEM_LIMIT_MB": "-1"}, "GPU_MEM_LIMIT_MB"),
        ):
            with self.subTest(env=env):
                proc = self.run_app(**env)
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(len((proc.stdout + proc.stderr).splitlines()), 1)
                self.assertIn(name, json.loads(proc.stdout)["cause"])

    def test_production_rejects_missing_mock_engine(self):
        proc = self.run_app(ENGINE="mock", PYTHONPATH=str(Path(app.__file__).resolve().parent))
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(len((proc.stdout + proc.stderr).splitlines()), 1)
        self.assertIn("mock test image", json.loads(proc.stdout)["cause"])

    def test_bind_error_preserved_without_ready_after_drain(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            proc = self.run_app(PORT=str(listener.getsockname()[1]), STARTUP_MS="100")
        self.assertEqual(proc.returncode, 1)
        logs = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(logs[-1]["event"], "bind_error")
        self.assertRegex(logs[-1]["cause"].lower(), r"address already in use|winerror 10048")
        self.assertNotIn("ready", [row["event"] for row in logs])
