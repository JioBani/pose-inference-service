import asyncio
import io
import json
import os
import unittest
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from admission import Admission, Busy, RetryBudget, retry_budget
from detector import feature_precision
from engine import RealBackend
from metrics import Metrics
from overload import DetectorControl, DetectorPolicy
from pose_decode import DeviceError
from test_service import CpuModel, jpeg


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.policy = DetectorPolicy(True, "", 5, 1.10, 0.95, 5, 15)
        self.c = DetectorControl(self.policy, lambda: self.now)
        for _ in range(32):
            self.c.completed_fp32(4, 0.4)

    def traffic(self, rps, evicted):
        for _ in range(rps):
            self.c.observe()
        if evicted:
            self.c.observe(eviction=True)
        self.now += 1
        return self.c.select()

    def test_requires_both_entry_signals_and_five_complete_seconds(self):
        for _ in range(6):
            self.assertIsNone(self.traffic(20, False))
            self.assertIsNone(self.traffic(0, True))
        for _ in range(4):
            self.assertIsNone(self.traffic(10, True))
        self.assertIsNone(self.traffic(10, True))
        self.assertEqual(self.traffic(25, True), "overload")
        self.assertTrue(self.c.half)
        self.c.completed_fp32(100, 0.01)
        self.assertAlmostEqual(self.c.capacity, 10)

    def test_calibration_and_transition_boundaries(self):
        self.c = DetectorControl(self.policy, lambda: self.now)
        for _ in range(31):
            self.c.completed_fp32(4, 0.02)
        self.c.completed_fp32(1, 1)
        for _ in range(8):
            self.assertIsNone(self.traffic(230, True))
        self.c.completed_fp32(4, 0.02)
        # Reset traffic history before the 1.035C cell.
        self.now += 6
        for _ in range(10):
            self.assertIsNone(self.traffic(207, True))
        for _ in range(5):
            self.traffic(230, True)
        self.assertTrue(self.c.half)
        for _ in range(20):
            self.assertIsNone(self.traffic(220, False))
        for _ in range(5):
            self.traffic(191, False)
        self.assertTrue(self.c.half)
        for _ in range(5):
            self.traffic(189, False)
        self.assertFalse(self.c.half)

    def test_low_rate_exit_while_evictions_continue(self):
        for _ in range(15):
            self.traffic(20, True)
        for _ in range(5):
            reason = self.traffic(8, True)
        self.assertEqual(reason, "low_ingress")
        self.assertFalse(self.c.half)

    def test_eviction_is_counted_only_for_lifo_overflow(self):
        async def run(policy):
            q = Admission(1, 1, policy)
            q.on_evict = Mock()
            first = q.admit(b"x")
            try:
                second = q.admit(b"y")
            except Exception:
                second = None
            if first.done():
                first.exception()
            for future in (first, second):
                if future:
                    future.cancel()
            return q.on_evict.call_count

        self.assertEqual(asyncio.run(run("fifo")), 0)
        self.assertEqual(asyncio.run(run("lifo")), 1)

    def test_auto_requires_lifo(self):
        from app import application

        with patch.dict(os.environ, {"QUEUE_POLICY": "fifo", "OVERLOAD_DET_FP16": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "requires QUEUE_POLICY=lifo"):
                application()

    def test_force_and_sticky_precedence(self):
        self.c = DetectorControl(
            replace(self.policy, enabled=False, forced="fp16"), lambda: self.now
        )
        self.assertEqual(self.c.select(), "forced")
        self.c.disable()
        self.now += 100
        self.assertIsNone(self.c.select())
        self.assertFalse(self.c.half)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(DetectorPolicy.from_env().enabled)
        with patch.dict(os.environ, {"DET_FP16_ENTER_RATIO": "nan"}):
            with self.assertRaises(ValueError):
                DetectorPolicy.from_env()


class EngineTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def http_model(self, model, **settings):
        from aiohttp.test_utils import TestClient, TestServer
        from app import application

        stream = io.StringIO()
        env = dict(
            BACKEND="real",
            PRECISION="fp32",
            BATCH_SIZE="1",
            BATCH_WAIT_MS="0",
            FORCE_DET_PRECISION="fp16",
            PIPELINE_PREFETCH="0",
            MODEL_ERROR_LIMIT="3",
        )
        with patch.dict(os.environ, env | settings), patch("pose_core.PoseCore", model):
            async with TestClient(TestServer(application(stream))) as client:

                async def ready():
                    while (await client.get("/health")).status != 200:
                        await asyncio.sleep(0.005)

                await asyncio.wait_for(ready(), 3)
                routes = next(
                    r.handler.__self__ for r in client.app.router.routes() if r.method == "POST"
                )
                yield client, routes.batcher.engine, stream

    async def test_http_half_fault_matrix(self):
        faults = (
            "oom",
            "cuda_error",
            "cache_error",
            "nonfinite",
            "python",
            "row_error",
            "wrong_count",
        )
        for fault in faults:
            for fp32_fails in (False, True):
                with (
                    self.subTest(fault=fault, fp32_fails=fp32_fails),
                    patch("lifecycle.threading.Timer") as exit_timer,
                ):
                    modes = []
                    cache = Mock(
                        side_effect=RuntimeError("CUDA cleanup failed")
                        if fault == "cache_error"
                        else None
                    )

                    class Probe(CpuModel):
                        cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=cache)

                        def predict(self, images):
                            if not np.any(images[0]):
                                return super().predict(images)  # Warm-up.
                            half = getattr(self, "adaptive_half", False)
                            modes.append(half)
                            if half:
                                if fault in ("oom", "cache_error"):
                                    raise MemoryError("allocation")
                                if fault == "cuda_error":
                                    raise RuntimeError("CUDA driver error")
                                if fault == "python":
                                    raise KeyError("missing feature")
                                if fault == "row_error":
                                    return [ValueError("model output")]
                                if fault == "wrong_count":
                                    return []
                                return [dict(keypoints_2d=[[np.nan, 1]], keypoints_3d=[[1, 1, 2]])]
                            if fp32_fails:
                                if fault == "python":
                                    raise KeyError("missing FP32 feature")
                                raise RuntimeError("CUDA driver error after retry")
                            return super().predict(images)

                    async with self.http_model(Probe) as (client, engine, stream):
                        for n in (1, 2, 3):
                            reply = await client.post(
                                "/infer", data=jpeg(17), headers={"X-Request-Id": str(n)}
                            )
                            if fp32_fails:
                                self.assertEqual(reply.status, 500 if fault == "python" else 503)
                                self.assertEqual(
                                    reply.headers["X-Rejection-Reason"],
                                    "internal_model_error"
                                    if fault == "python"
                                    else "backend_error",
                                )
                            else:
                                self.assertEqual(reply.status, 200)
                                self.assertEqual(reply.headers["X-Detector-Precision"], "fp32")
                                self.assertEqual(reply.headers["X-Inference-Batch"], str(n))
                                self.assertEqual((await reply.json())["request_id"], str(n))
                            self.assertTrue(engine.control.disabled)
                            self.assertFalse(engine.control.half)
                            self.assertEqual(engine.consecutive_errors, n if fp32_fails else 0)
                            self.assertEqual(
                                (await client.get("/health")).status,
                                503 if fp32_fails and n == 3 else 200,
                            )
                    self.assertEqual(modes, [True, False, False, False])
                    self.assertEqual(cache.call_count, int(fault in ("oom", "cache_error")))
                    self.assertEqual(exit_timer.called, fp32_fails)
                    if fp32_fails:
                        self.assertEqual(exit_timer.call_args.kwargs["args"], (1,))
                    transitions = [
                        r
                        for r in map(json.loads, stream.getvalue().splitlines())
                        if r["event"] == "detector_precision"
                    ]
                    self.assertEqual(
                        [(r["mode"], r["sticky"], r["batch_id"]) for r in transitions],
                        [("fp16", False, 1), ("fp32", True, 1)],
                    )
                    if fault == "cache_error":
                        self.assertIn("empty_cache:RuntimeError", transitions[-1]["reason"])

    async def test_capacity_samples_exclude_splits_and_partial_batches(self):
        class Split(CpuModel):
            cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None)
            split = False

            def predict(self, images):
                if self.split and len(images) == 4:
                    raise MemoryError("split test")
                return super().predict(images)

        engine = RealBackend(1, "fp32")
        self.addCleanup(engine.close)
        engine.core = Split("fp32")
        samples = []
        engine.on_fp32_sample = samples.append
        bodies = [jpeg(17)] * 4
        for group in (bodies[:1], bodies):
            await engine.predict(group)
        engine.core.split = True
        rows = await engine.predict(bodies)
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(samples), 1)
        self.assertGreater(samples[0], 0)
        metrics = Metrics()
        self.addCleanup(metrics.close)
        metrics.calibration = DetectorControl(DetectorPolicy.from_env())
        for _ in range(32):
            metrics.fp32_b4_seconds.append(samples[0])
            metrics.calibration.completed_fp32(4, samples[0])
        measured = metrics.summary(0)
        self.assertEqual(measured["fp32_b4"]["images"], 128)
        self.assertTrue(measured["fp32_b4_ready"])
        self.assertEqual(measured["fp32_b4_samples"], 32)
        self.assertAlmostEqual(
            measured["fp32_capacity_rps"], 128 / measured["fp32_b4"]["inference_s"]
        )
        self.assertEqual(metrics.summary(0)["fp32_b4"]["batches"], 0)

    async def test_split_retry_response_headers(self):
        class Split(CpuModel):
            cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock())

            def predict(self, images):
                if len(images) > 1:
                    raise MemoryError("split")
                return super().predict(images)

        async with self.http_model(
            Split, BATCH_SIZE="2", BATCH_WAIT_MS="500", QUEUE_TIMEOUT_MS="2000"
        ) as (client, engine, _):
            replies = await asyncio.gather(
                *(
                    client.post("/infer", data=jpeg(n), headers={"X-Request-Id": str(n)})
                    for n in (17, 18)
                )
            )
            for n, reply in zip((17, 18), replies):
                self.assertEqual(reply.status, 200)
                self.assertEqual(reply.headers["X-Detector-Precision"], "fp32")
                self.assertEqual(reply.headers["X-Inference-Batch"], "1")
                self.assertEqual(
                    await reply.json(),
                    dict(
                        request_id=str(n),
                        keypoints_2d=[[n, 1]] * 133,
                        keypoints_3d=[[n, 1, 2]] * 133,
                    ),
                )
            self.assertTrue(engine.control.disabled)
            self.assertEqual(Split.cuda.empty_cache.call_count, 2)

    async def test_automatic_http_headers_follow_each_completed_batch(self):
        async with self.http_model(CpuModel, FORCE_DET_PRECISION="", OVERLOAD_DET_FP16="1") as (
            client,
            engine,
            _,
        ):
            now = 0
            engine.control = DetectorControl(engine.control.policy, lambda: now)

            async def check(expected):
                reply = await client.post("/infer", data=jpeg(17), headers={"X-Request-Id": "auto"})
                self.assertEqual(
                    (reply.status, reply.headers["X-Detector-Precision"]), (200, expected)
                )

            await check("fp32")
            for _ in range(32):
                engine.control.completed_fp32(4, 10)
            for _ in range(5):
                for _ in range(5):
                    engine.control.observe()
                engine.control.observe(eviction=True)
                now += 1
            await check("fp16")
            now += 15
            await check("fp32")

    async def test_forced_http_keeps_fast_paths_and_reports_startup_mode(self):
        from aiohttp.test_utils import TestClient, TestServer
        from app import application

        modes = []

        class Probe(CpuModel):
            def predict(self, images):
                modes.append(getattr(self, "adaptive_half", False))
                return super().predict(images)

        stream = io.StringIO()
        with (
            patch.dict(
                os.environ,
                dict(
                    BACKEND="real",
                    PRECISION="fp32",
                    OVERLOAD_DET_FP16="1",
                    FORCE_DET_PRECISION="fp16",
                    DET_FASTPATH="1",
                    POSE_DECODE_FAST="1",
                ),
            ),
            patch("pose_core.PoseCore", Probe),
        ):
            client = TestClient(TestServer(application(stream)))
            await client.start_server()
            try:
                while (await client.get("/health")).status != 200:
                    await asyncio.sleep(0.005)
                r = await client.post("/infer", data=jpeg(17), headers={"X-Request-Id": "forced"})
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers["X-Detector-Precision"], "fp16")
                self.assertEqual(r.headers["X-Inference-Batch"], "1")
                self.assertEqual((await r.json())["keypoints_2d"], [[17, 1]] * 133)
                self.assertEqual((await client.get("/health")).status, 200)
            finally:
                await client.close()
        self.assertEqual(modes, [False, True])
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        settings = next(rec["settings"] for rec in records if rec["event"] == "starting")
        self.assertEqual(
            (
                settings["overload_det_fp16"],
                settings["force_det_precision"],
                settings["pose_precision"],
            ),
            (1, "fp16", "fp32"),
        )
        self.assertTrue(settings["det_fastpath"] and settings["fast_decode"])
        self.assertEqual(
            [rec["mode"] for rec in records if rec["event"] == "detector_precision"], ["fp16"]
        )

    async def test_half_failure_retries_one_batch_and_stays_fp32(self):
        for fault in ("throw", "nonfinite", "oom"):
            with self.subTest(fault=fault):
                engine = RealBackend(1, "fp32")
                self.addCleanup(engine.close)
                engine.prefetch = False
                engine.core = CpuModel("fp32")
                engine.core.cuda = SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock())
                engine.core.adaptive_half = False
                engine.control = DetectorControl(
                    DetectorPolicy(False, "fp16", 5, 1.10, 0.95, 5, 15)
                )
                engine.on_transition = Mock()
                engine.decode_batch = AsyncMock(
                    side_effect=lambda rows: [np.array([[[n]]]) for n in rows]
                )
                original = engine.core.predict
                modes = []

                def predict(images):
                    modes.append(engine.core.adaptive_half)
                    if engine.core.adaptive_half:
                        if fault == "throw":
                            raise ValueError("injected")
                        if fault == "oom":
                            raise MemoryError("injected")
                        return [
                            dict(keypoints_2d=[[np.nan, 1]], keypoints_3d=[[0, 0, 0]])
                            for _ in images
                        ]
                    return original(images)

                engine.core.predict = predict
                for _ in range(2):
                    rows = await engine.predict([1, 2])
                    self.assertEqual([r["keypoints_2d"][0] for r in rows], [[1, 1], [2, 1]])
                self.assertEqual(modes, [True, False, False])
                self.assertEqual(engine.core.cuda.empty_cache.call_count, int(fault == "oom"))
                self.assertTrue(engine.control.disabled)
                self.assertEqual(engine.consecutive_errors, 0)
                self.assertEqual(
                    [call.args[0] for call in engine.on_transition.call_args_list], ["fp16", "fp32"]
                )
                self.assertTrue(engine.on_transition.call_args.args[2])

    async def test_fp32_retry_driver_error_counts_once(self):
        engine = RealBackend(1, "fp32", error_limit=1)
        self.addCleanup(engine.close)
        engine.prefetch = False
        engine.core = CpuModel("fp32")
        engine.core.predict = Mock(
            side_effect=[ValueError("half failure"), RuntimeError("CUDA device error")]
        )
        engine.control = DetectorControl(DetectorPolicy(False, "fp16", 5, 1.10, 0.95, 5, 15))
        engine.on_transition = Mock()
        engine.decode_batch = AsyncMock(return_value=[np.zeros((1, 1, 3))])
        (failure,) = await engine.predict([b"x"])
        self.assertIsInstance(failure, DeviceError)
        self.assertTrue(engine.fatal_model_error)
        self.assertEqual(engine.consecutive_errors, 1)

    async def test_sticky_retry_preserves_per_request_deadline_and_order(self):
        engine = RealBackend(1, "fp32")
        self.addCleanup(engine.close)
        engine.prefetch = False
        engine.core = CpuModel("fp32")
        engine.core.predict = Mock(side_effect=[ValueError("half error"), [{"ok": 2}]])
        engine.control = DetectorControl(DetectorPolicy(False, "fp16", 5, 1.10, 0.95, 5, 15))
        engine.on_transition = Mock()
        images = [np.array([[[1]]]), np.array([[[2]]])]
        engine.decode_batch = AsyncMock(return_value=images)
        published = []
        token = retry_budget.set(
            RetryBudget([100.01, 105], 0.1, lambda i, r: published.append((i, r)))
        )
        try:
            with patch("engine.monotonic", return_value=100):
                rejected, success = await engine.predict([b"a", b"b"])
        finally:
            retry_budget.reset(token)
        self.assertIsInstance(rejected, Busy)
        self.assertEqual(
            (rejected.reason, success, published), ("deadline", {"ok": 2}, [(0, rejected)])
        )
        self.assertEqual(len(engine.core.predict.call_args.args[0]), 1)
        self.assertIs(engine.core.predict.call_args.args[0][0], images[1])

    async def test_transition_logs_share_rate_limit(self):
        stream = io.StringIO()
        metrics = Metrics(stream=stream)
        await metrics.event("starting")
        await metrics.event("ready")
        before = asyncio.get_running_loop().time()
        metrics.detector_transition("fp16", "overload", False, 10, 1)
        metrics.detector_transition("fp32", "ValueError", True, 10, 1)
        await asyncio.gather(*metrics.transition_logs)
        self.assertGreaterEqual(asyncio.get_running_loop().time() - before, 0.95)
        events = [json.loads(s) for s in stream.getvalue().splitlines()]
        self.assertEqual(
            [e["event"] for e in events],
            ["starting", "ready", "detector_precision", "detector_precision"],
        )
        self.assertTrue(events[-1]["sticky"])

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_fast_head_receives_fp32_levels_outside_autocast(self):
        import torch

        active = False

        @contextmanager
        def cast(device, dtype, cache_enabled):
            nonlocal active
            self.assertEqual((device, dtype), ("cuda", torch.float16))
            self.assertFalse(cache_enabled)
            active = True
            try:
                yield
            finally:
                active = False

        half = True
        x = torch.tensor([1.25])

        def backbone_neck(v):
            return tuple(
                (v * scale).to(torch.float16 if active else torch.float32) for scale in (1, 2, 3)
            )

        with patch.object(torch, "autocast", cast):
            forward = feature_precision(backbone_neck, lambda: half, lambda: half)
            for half in (True, False):
                levels = forward(x)
                self.assertFalse(active)
                self.assertIsInstance(levels, tuple)
                self.assertEqual([t.dtype for t in levels], [torch.float32] * 3)
                self.assertEqual([t.item() for t in levels], [1.25, 2.5, 3.75])
            half = True
            with self.assertRaises(FloatingPointError):
                forward(torch.tensor([float("inf")]))

    @unittest.skipUnless(
        find_spec("torch") and find_spec("mmengine"), "requires torch and mmengine"
    )
    def test_reference_fastpath_consumes_half_features_as_fp32(self):
        import torch
        from config import ModelOptions
        from mmengine.config import ConfigDict
        from pose_core import PoseCore

        def priors(shapes, dtype, device):
            self.assertEqual(dtype, torch.float32)
            return [torch.zeros((h * w, 2), dtype=dtype, device=device) for h, w in shapes]

        head = SimpleNamespace(
            use_sigmoid_cls=True,
            predict_by_feat=Mock(side_effect=AssertionError("unexpected fallback")),
            test_cfg=ConfigDict(
                nms=dict(type="nms"), nms_pre=10, max_per_img=10, score_thr=0.01, min_bbox_size=0
            ),
            prior_generator=SimpleNamespace(grid_priors=priors),
            bbox_coder=SimpleNamespace(decode=lambda anchor, offsets, max_shape: offsets),
        )
        core = PoseCore.__new__(PoseCore)
        core.detector = SimpleNamespace(bbox_head=head)
        core.sync_reduce = False
        core.configure(ModelOptions("off", True, False, False, False), "det_fp16", True)
        values = torch.tensor([[[[2.0, -2.0]]]], dtype=torch.float32)
        with patch("torch.autocast") as autocast:
            levels = feature_precision(lambda x: (x.half(),), lambda: True, lambda: True)(values)
        autocast.assert_called_once_with("cuda", dtype=torch.float16, cache_enabled=False)
        distances = (levels[0].new_tensor([1, 1, 4, 5]).reshape(1, 4, 1, 1).expand(1, 4, 1, 2),)
        (person,) = head.predict_by_feat(
            levels,
            distances,
            batch_img_metas=[dict(img_shape=(16, 16), scale_factor=(1, 1))],
            rescale=True,
        )
        self.assertEqual(person.bboxes.dtype, torch.float32)
        self.assertEqual(person.scores.dtype, torch.float32)
        self.assertEqual(person.labels.dtype, torch.long)
        self.assertEqual(person.bboxes.tolist(), [[1, 1, 4, 5]])
