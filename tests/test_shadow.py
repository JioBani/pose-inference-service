import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from config import Config
from metrics import Metrics
from shadow import Shadow, image_errors


def row(x=0, z=0):
    return dict(keypoints_2d=[[x, 0]] * 133, keypoints_3d=[[0, 0, z]] * 133)


class ShadowTests(unittest.IsolatedAsyncioTestCase):
    def test_env(self):
        for r in ("nan", "1.1", "-.1"):
            with patch.dict(os.environ, {"SHADOW_RATE": r}), self.assertRaises(ValueError):
                Config.from_env()
        self.assertEqual(Config.from_env().shadow_rate, 0)

    async def test_idle_only_one_pending_cap_and_error_units(self):
        s = Shadow(
            SimpleNamespace(shadow_rate=1, shadow_max_per_min=1, shadow_only_when_idle=True),
            Metrics(),
        )
        b = SimpleNamespace(
            ready=True, active=True, queue=SimpleNamespace(pending={}, changed=asyncio.Event())
        )
        s.offer(b, b"jpeg", row(4, 0.026))
        self.assertIsNone(s.pending)
        b.active = False
        s.offer(b, b"jpeg", row(4, 0.026))
        s.offer(b, b"new", row())
        self.assertEqual(s.pending[0], b"jpeg")
        await s.run(SimpleNamespace(reference=AsyncMock(return_value=(row(), 1500, 1000, 3.2))), 1)
        self.assertEqual(s.stats["above_either_share"], 1)
        self.assertAlmostEqual(s.stats["sum_3d_mm"], 26)
        self.assertEqual(s.stats["peak_extra_bytes"], 500)
        self.assertEqual(s.stats["gpu_stream_ms"], 3.2)
        s.config.shadow_max_per_min_busy = 1
        s.config.shadow_max_per_min = 150
        s.last_busy = s.starts[0]
        s.offer(b, b"x", row())
        self.assertIsNone(s.pending)
        self.assertTrue(s.allowed(s.starts[0] + 60))

    def test_box_quadrants_and_exclusion(self):
        from pose_core import Prediction

        cfg = Config.from_env()
        m = Metrics()
        s = Shadow(cfg, m)
        a, b = Prediction(), Prediction()
        a.image_size = b.image_size = (640, 640)
        a.box = ([0.0, 0.0, 100.0, 100.0], 0.8)
        for box, prefix in ((a.box, "box_same"), (([0.0, 0.0, 103.0, 100.0], 0.6), "box_diff")):
            b.box = box
            for over in (True, False):
                s.compare_boxes(a, b, over)
                self.assertEqual(s.stats[prefix + ("_kp_over" if over else "_kp_ok")], 1)
        self.assertEqual(len(s.stats["box_cases"]), 2)
        a.image_size = (641, 640)
        host = SimpleNamespace(ready=True, active=False, queue=SimpleNamespace(pending={}))
        s.offer(host, b"jpeg", a)
        self.assertIsNone(s.pending)
        self.assertEqual(s.stats["skipped_large"], 1)

    def test_threshold_equality(self):
        a, b = image_errors(row(3.5, 0.025), row())
        self.assertEqual(a, 3.5)
        self.assertAlmostEqual(b, 25.0)

    async def test_zero_busy_cap_checks_again_before_start(self):
        with patch.dict(os.environ, {"SHADOW_MAX_PER_MIN_BUSY": "0"}):
            s = Shadow(Config.from_env(), Metrics())
        engine = SimpleNamespace(reference=AsyncMock())
        s.pending = (b"jpeg", row())
        s.last_busy = 100
        with patch("shadow.monotonic", return_value=129.999):
            await s.run(engine, 1)
        engine.reference.assert_not_awaited()
        self.assertIsNone(s.pending)
        self.assertTrue(s.allowed(130))
