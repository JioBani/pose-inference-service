import asyncio
import io
import json
import os
import unittest
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from admission import Admission, Busy, RetryBudget, retry_budget
from detector import feature_precision
from engine import RealBackend
from metrics import Metrics
from overload import DetectorControl, DetectorPolicy
from pose_decode import DeviceError
from test_service import CpuModel


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.policy = DetectorPolicy(True, "", 5, 10, 1.25, 0.9, 5, 15)
        self.c = DetectorControl(self.policy, lambda: self.now)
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
        self.assertEqual(self.c.capacity, 10)

    def test_minimum_stay_quiet_and_idle_gaps(self):
        for _ in range(5):
            self.traffic(15, True)
        self.assertTrue(self.c.half)
        for _ in range(14):
            self.assertIsNone(self.traffic(15, False))
        self.assertEqual(self.traffic(15, False), "no_evictions")
        for _ in range(4):
            self.assertIsNone(self.traffic(15, True))
        self.assertEqual(self.traffic(15, True), "overload")
        self.now += 60
        self.assertEqual(self.c.select(), "no_evictions")
        self.c.completed_fp32(2, 0.6)
        self.assertAlmostEqual(self.c.capacity, 6)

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
    async def test_forced_http_keeps_fast_paths_and_reports_startup_mode(self):
        from aiohttp.test_utils import TestClient, TestServer
        from app import application
        from test_service import jpeg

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
                    DetectorPolicy(False, "fp16", 5, 10, 1.25, 0.9, 5, 15)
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
        engine.control = DetectorControl(DetectorPolicy(False, "fp16", 5, 10, 1.25, 0.9, 5, 15))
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
        engine.control = DetectorControl(DetectorPolicy(False, "fp16", 5, 10, 1.25, 0.9, 5, 15))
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
        metrics.detector_transition("fp16", "overload", False, 10)
        metrics.detector_transition("fp32", "ValueError", True, 10)
        await asyncio.gather(*metrics.transition_logs)
        self.assertGreaterEqual(asyncio.get_running_loop().time() - before, 0.95)
        events = [json.loads(s) for s in stream.getvalue().splitlines()]
        self.assertEqual(
            [e["event"] for e in events],
            ["starting", "ready", "detector_precision", "detector_precision"],
        )
        self.assertTrue(events[-1]["sticky"])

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
