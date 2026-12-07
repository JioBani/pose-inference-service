import asyncio
import base64
import hashlib
import io
import json
import os
import random
import unittest
import zlib
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestClient, TestServer
from app import LIFECYCLE, application
from engine import FatalInferenceError
from metrics import Metrics


def logical_rows(text):
    records = []
    physical = iter(json.loads(line) for line in text.splitlines())
    for first in physical:
        if first["event"] != "aggregate" or "zlib64" not in first:
            records.append(first)
            continue
        data = first["zlib64"]
        if "part" in first:
            assert first["part"] == 1 and first["parts"] >= 1
            for i in range(2, first["parts"] + 1):
                part = next(physical)
                assert (part["event"], part["snapshot_id"], part["part"], part["parts"]) == (
                    "aggregate",
                    first["snapshot_id"],
                    i,
                    first["parts"],
                )
                data += part["zlib64"]
            assert hashlib.sha256(data.encode("ascii")).hexdigest()[:16] == first["snapshot_id"]
        payload = json.loads(zlib.decompress(base64.b64decode(data, validate=True)))
        records.append({**payload, "event": "aggregate"})
    return records


class ListenerTests(unittest.IsolatedAsyncioTestCase):
    def test_final_snapshot_in_multiple_physical_lines(self):
        metrics = Metrics(stream=io.StringIO())
        self.addCleanup(metrics.close)
        fields = dict(
            final=True, http_status={"200": 3}, sample=random.Random(9).randbytes(6000).hex()
        )
        parts = metrics.lines("aggregate", fields.copy())
        self.assertGreater(len(parts), 1)
        self.assertEqual(logical_rows("\n".join(parts)), [{**fields, "event": "aggregate"}])

    async def test_runner_flushes_before_exiting_zero_on_term_during_warmup(self):
        from app import serve_http

        sink = io.StringIO()
        with patch.dict(os.environ, {"BACKEND": "fake", "STARTUP_MS": "100000"}):
            app = application(sink)
        signal_seen = asyncio.Event()
        callbacks = []

        def register(_signum, cb):
            callbacks.append(cb)
            signal_seen.set()

        def exit_process(code):
            self.assertEqual(code, 0)
            rows = logical_rows(sink.getvalue())
            self.assertNotIn("ready", [r["event"] for r in rows])
            self.assertEqual(rows[-2]["drain_reason"], "deadline")
            self.assertEqual((rows[-1]["event"], rows[-1]["final"]), ("aggregate", True))

        with (
            patch("app.signal.signal", side_effect=register),
            patch("app.os._exit", side_effect=exit_process) as exit_mock,
            patch("lifecycle.DRAIN_LIMIT_S", 0),
        ):
            server = asyncio.create_task(serve_http(app, "127.0.0.1", 0))
            await asyncio.wait_for(signal_seen.wait(), 1)
            callbacks[0]()
            await asyncio.wait_for(server, 5)
            exit_mock.assert_called_once_with(0)


class GracefulTests(unittest.IsolatedAsyncioTestCase):
    async def wait_until(self, predicate):
        async def wait():
            while not predicate():
                await asyncio.sleep(0.001)

        await asyncio.wait_for(wait(), 2)

    async def asyncSetUp(self):
        self.sink = io.StringIO()
        self.env = patch.dict(os.environ, {"BACKEND": "fake", "FAKE_BATCH_MS": "0"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = TestClient(TestServer(application(self.sink)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.life = self.client.app[LIFECYCLE]
        await self.wait_until(lambda: self.life.batcher.ready)

    async def send(self, rid):
        return await self.client.post("/infer", data=b"jpeg", headers={"X-Request-Id": rid})

    async def test_term_keeps_running_queued_and_new_requests_until_final(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def predict(bodies):
            entered.set()
            await release.wait()
            return [{"keypoints_2d": [], "keypoints_3d": []} for _ in bodies]

        self.life.engine.predict = predict
        first = asyncio.create_task(self.send("active"))
        await asyncio.wait_for(entered.wait(), 1)
        queued = asyncio.create_task(self.send("queued"))
        await self.wait_until(lambda: self.life.batcher.queue.pending)
        self.life.sigterm()
        stamp = self.life.batcher.drain_started
        self.life.sigterm()
        self.assertEqual(self.life.batcher.drain_started, stamp)
        self.assertEqual((await self.client.get("/health")).status, 503)
        arriving = asyncio.create_task(self.send("new"))
        await self.wait_until(lambda: len(self.life.batcher.queue.pending) == 2)
        release.set()
        responses = await asyncio.gather(first, queued, arriving)
        self.assertEqual([r.status for r in responses], [200, 200, 200])
        self.assertEqual(
            [(await r.json())["request_id"] for r in responses], ["active", "queued", "new"]
        )
        with patch("lifecycle.monotonic", return_value=self.life.batcher.last_infer + 12):
            await self.life.wait_for_stop()
        await self.client.close()
        rows = logical_rows(self.sink.getvalue())
        self.assertEqual([r["event"] for r in rows][-3:], ["draining", "stopped", "aggregate"])
        self.assertEqual(rows[-2]["drain_reason"], "idle")
        self.assertTrue(rows[-1]["final"])
        self.assertEqual(rows[-1]["http_status"], {"200": 3})

    async def test_idle_counts_arrivals_and_all_work_or_deadline(self):
        b = self.life.batcher
        self.life.sigterm()
        start = b.drain_started
        b.last_infer = start + 2
        self.assertIsNone(self.life.drain_result(start + 13.9))
        self.assertEqual(self.life.drain_result(start + 14), "idle")
        for attr, value in (("http_inflight", 1), ("active", True)):
            with patch.object(b, attr, value):
                self.assertIsNone(self.life.drain_result(start + 22))
                self.assertEqual(self.life.drain_result(start + 23), "deadline")
        with patch.dict(b.queue.pending, {"job": object()}):
            self.assertIsNone(self.life.drain_result(start + 22))

    async def test_drain_copy_error_preserves_idle_drain(self):
        self.life.sigterm()
        m = self.life.metrics
        with (
            patch.dict(m.identity, group_id="G1"),
            patch.object(m, "publish", AsyncMock(side_effect=ValueError("snapshot"))),
            patch("lifecycle.monotonic", return_value=self.life.batcher.drain_started + 13),
        ):
            await asyncio.wait_for(self.life.wait_for_stop(), 2)
        self.assertEqual(self.life.drain_reason, "idle")
        self.assertEqual(m.error_counts["aggregate.ValueError"], 1)

    async def test_failure_during_drain_takes_exit_one_and_blocks_admission(self):
        async def fail(_):
            raise FatalInferenceError("injected")

        self.life.engine.predict = fail
        with patch("lifecycle.threading.Timer") as timer:
            self.life.sigterm()
            waiter = asyncio.create_task(self.life.wait_for_stop())
            response = await self.send("failed")
            self.assertEqual(response.status, 503)
            self.assertEqual((await self.client.get("/health")).status, 503)
            self.assertEqual((await self.send("later")).headers["X-Rejection-Reason"], "not_ready")
            self.life.sigterm()
            timer.assert_called_once_with(1, os._exit, args=(1,))
            timer.return_value.start.assert_called_once()
            self.assertFalse(waiter.done())
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter
            await self.client.close()
        self.assertNotIn('"final":true', self.sink.getvalue())

    async def test_term_after_failure_does_not_start_grace_period(self):
        self.life.batcher.state = "failed"
        self.life.sigterm()
        self.assertFalse(self.life.terminate.is_set())
        self.assertIsNone(self.life.batcher.drain_started)
        # This test set the state directly; the real supervisor exits itself.
        self.life.batcher.state = "ready"
