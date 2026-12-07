import unittest

from config import OverloadOptions
from overload_switch import OverloadSwitch


class OverloadSwitchTests(unittest.TestCase):
    def test_queue_integrals_rate_and_minimum_residence(self):
        origin = 300.5
        policy = OverloadSwitch(10, origin, trial=True, options=OverloadOptions(rate_gate=True))
        for second in range(25):
            at = origin + second
            mode = policy.select(at)
            self.assertEqual(mode, "overload" if 5 <= second < 20 else "fp32")
            policy.depth_changed(2, at)
            for _ in range(11 if second < 5 else 9):
                policy.count("arrivals", at + 0.01)
            policy.depth_changed(0, at + (0.25 if second < 5 else 0.125))
            policy.count("ok", at + 0.98)
        report = policy.snapshot(origin + 25)
        self.assertEqual([e["monotonic_s"] - origin for e in report["precision_switch"]], [5, 20])
        self.assertEqual(report["dwell_s"], {"fp32": 10, "overload": 15})
        self.assertTrue(all(e["empty_s"] == 0.75 for e in report["queue_second"][:5]))
        self.assertEqual(report["queue_second"][0]["ok"], 1)
        enter, leave = report["precision_switch"]
        self.assertEqual(
            (enter["det_precision"], enter["pose_precision"], enter["tf32"]),
            ("fp32", "fp16", False),
        )
        self.assertEqual(
            (leave["det_precision"], leave["pose_precision"], leave["tf32"]),
            ("fp32", "fp32", False),
        )

    def test_online_exit_uses_15_whole_underloaded_buckets_after_switch(self):
        for warmed in (True, False):
            policy = OverloadSwitch(0, 0, trial=True)
            # Real demand is not needed for entry: only queue occupancy is gated.
            for second in range(5):
                policy.depth_changed(2, second)
                if warmed:
                    for _ in range(8):
                        policy.completed(second + 0.1, 0.1)
                policy.depth_changed(0, second + 0.3)
            self.assertEqual(policy.select(5.25), "overload")
            for second in range(6, 21):
                self.assertEqual(policy.select(second), "overload")
            self.assertEqual(policy.select(21), "fp32" if warmed else "overload")
            sample = policy.history[-1]
            self.assertEqual(sample["fp32_samples"], 40 if warmed else 0)
            self.assertEqual(sample["u32_source"], "ema" if warmed else None)
            self.assertEqual(sample["u32"], 0 if warmed else None)

    def test_estimate_prefers_ema_after_sample_32(self):
        policy = OverloadSwitch(500, 0, trial=True)
        for i in range(31):
            policy.completed(0.1, 0.2)
        policy.advance(1)
        self.assertEqual(policy.history[-1]["u32_source"], "env")
        policy.completed(1.1, 0.4)
        policy.advance(2)
        self.assertEqual(policy.history[-1]["u32_source"], "ema")
        self.assertAlmostEqual(policy.t32_ema_s, 0.225)

    def test_all_five_full_buckets_and_calibrated_rate_required(self):
        for cap, arrivals, short_bucket in [(0, 20, False), (10, 10, False), (10, 11, True)]:
            p = OverloadSwitch(cap, 0, options=OverloadOptions(rate_gate=True))
            for i in range(5):
                p.depth_changed(2, i)
                for _ in range(arrivals):
                    p.count("arrivals", i + 0.01)
                p.depth_changed(0, i + (0.249 if short_bucket and i == 2 else 0.5))
            self.assertEqual(p.select(5), "fp32")
            self.assertEqual(p.transition_count, 0)

    def test_large_idle_gap_is_bounded_and_dwell_survives(self):
        p = OverloadSwitch(10, 100, trial=True)
        p.count("arrivals", 99)
        p.count("arrivals", 100.2)
        self.assertEqual(p.snapshot(101)["queue_second"][0]["arrivals"], 1)
        s = p.snapshot(1_000_000)
        self.assertEqual(len(s["queue_second"]), 90)
        self.assertEqual(sum(r["empty_s"] for r in s["queue_second"]), 90)
        self.assertEqual(s["dwell_s"]["fp32"], 999900)


class FullBatchTests(unittest.TestCase):
    def policy(self, capacity=0):
        return OverloadSwitch(capacity, 0, batch_size=4, queue_limit=4)

    def test_calibrated_defaults(self):
        # 150 ms is the midpoint of the passing 100..200 ms B4 sweep.
        for batch, queue, ms in [(1, 2, 250), (4, 4, 150), (8, 8, 75)]:
            p = OverloadSwitch(0, 0, batch_size=batch, queue_limit=queue)
            self.assertEqual(p.snapshot(0)["trial_start"]["entry_qfull_ms"], ms)
            for t in range(5):
                p.depth_changed(queue, t)
                p.depth_changed(0, t + (ms + 1) / 1000)
            self.assertEqual(p.select(5), "overload")

    def test_custom_fractional_queue_entry_boundary(self):
        for occupied, mode in [(0.125, "overload"), (0.12, "fp32")]:
            p = OverloadSwitch(
                0, 0, options=OverloadOptions(entry_qfull_ms=125), batch_size=4, queue_limit=4
            )
            for t in range(5):
                p.depth_changed(4, t)
                p.depth_changed(0, t + occupied)
            self.assertEqual(p.select(5), mode)
            self.assertEqual(p.snapshot(5)["trial_start"]["entry_qfull_ms"], 125)

    def test_b8_precision_projection_and_sample_boundary(self):
        import os
        from unittest.mock import patch

        from config import Config

        for det, override, expected in [
            ("fp32", None, 1.09),
            ("fp16", None, 1.75),
            ("fp16", "1.22", 1.22),
        ]:
            env = dict(
                OVERLOAD_SWITCH="1", BATCH_SIZE="8", QUEUE_LIMIT="8", OVERLOAD_DET_PRECISION=det
            )
            if override is not None:
                env["OVERLOAD_FP32_RATIO"] = override
            with self.subTest(det=det, override=override), patch.dict(os.environ, env, clear=True):
                cfg = Config.from_env()
                p = OverloadSwitch(
                    0,
                    0,
                    options=cfg.overload_options,
                    batch_size=cfg.batch,
                    queue_limit=cfg.capacity,
                )
                self.assertEqual(p.snapshot(0)["trial_start"]["fp32_ratio"], expected)
                for _ in range(7):
                    p.completed(0.1, 0.64, 8)
                p.completed(0.2, 0.3, 4)
                p.completed(0.3, 0.64, 8, clean=False)
                p.mode = "overload"
                p.completed(1.1, 0.48, 8)
                p.advance(2)
                self.assertEqual(p.history[-1]["u32_source"], "overload_ratio")
                self.assertAlmostEqual(p.history[-1]["projected_image_s"], 0.06 * expected)
                p.mode = "fp32"
                p.completed(2.1, 0.64, 8)
                p.advance(3)
                self.assertEqual(p.history[-1]["u32_source"], "ema")
                self.assertAlmostEqual(p.history[-1]["projected_image_s"], 0.08)

    def test_capacity_sources_and_clean_samples(self):
        p = self.policy()
        for size in (1, 2, 3):
            p.completed(0.1, 2, size)
        for _ in range(7):
            p.completed(0.2, 0.32, 4)
        p.completed(0.2, 4, 4, clean=False)
        self.assertEqual(p.fp32_samples, 7)
        p.advance(1)
        self.assertIsNone(p.history[-1]["u32_source"])
        p.mode = "overload"
        p.completed(1.25, 0.28, 4)
        p.advance(2)
        self.assertEqual(p.history[-1]["u32_source"], "overload_ratio")
        self.assertAlmostEqual(p.history[-1]["projected_image_s"], 0.07 * 1.15)
        p.capacity = 10
        p.advance(3)
        self.assertEqual(p.history[-1]["u32_source"], "env")
        p.mode = "fp32"
        p.completed(3.1, 0.32, 4)
        p.advance(4)
        self.assertEqual(p.history[-1]["u32_source"], "ema")
        self.assertEqual(p.t32_ema_s, 0.08)
        self.assertEqual(p.snapshot(4)["samples_by_size"]["fp32"], {1: 1, 2: 1, 3: 1, 4: 8})

    def test_no_estimate_empty_queue_probe_and_reentry(self):
        for size in (4, 8):
            with self.subTest(size=size):
                p = OverloadSwitch(0, 0, batch_size=size, queue_limit=size)
                p.depth_changed(size - 1, 0)
                self.assertEqual(p.select(5), "fp32")
                p.depth_changed(size, 5)
                self.assertEqual(p.select(10), "overload")
                p.depth_changed(0, 10)
                self.assertEqual(p.select(24.999), "overload")
                self.assertEqual(p.select(25), "fp32")
                p.depth_changed(size, 25)
                self.assertEqual(p.select(30), "overload")

    def test_recovered_oom_marks_batch_ineligible(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from pose_core import service_predict
        from timing import stages

        samples = {}

        def predict(group):
            if len(group) == 4:
                raise MemoryError()
            return [{} for _ in group]

        token = stages.set(samples)
        try:
            rows = service_predict(
                predict,
                [1, 2, 3, 4],
                SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=Mock()),
            )
        finally:
            stages.reset(token)
        self.assertEqual(rows, [{}] * 4)
        self.assertTrue(samples["_oom_split"])

    def test_guard_replaces_only_ambiguous_rows(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from pose_core import PoseCore
        from timing import stages

        core = PoseCore.__new__(PoseCore)
        core.reference_active = False
        core.det_amp = core.pose_amp = True
        core.guard_delta = 0.1
        core.nms_predict = Mock()
        groups = []

        def detect(inputs):
            groups.append(inputs)
            return [
                SimpleNamespace(pred_instances=i, result=(core.det_amp, i))
                for i in inputs["inputs"]
            ]

        core.detector = SimpleNamespace(
            bbox_head=SimpleNamespace(predict_by_feat=Mock()), test_step=detect
        )
        torch = SimpleNamespace(
            backends=SimpleNamespace(
                cudnn=SimpleNamespace(allow_tf32=True),
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            )
        )
        sample = {}
        token = stages.set(sample)
        try:
            with (
                patch.dict(sys.modules, {"torch": torch}),
                patch("pose_core.person_score_gap", side_effect=[None, 0.01, 0.3, 0.02]),
            ):
                rows = core.detect(dict(inputs=list(range(4)), data_samples=list("abcd")))
        finally:
            stages.reset(token)
        self.assertEqual(sample, {"_guard_eligible": 4, "_guard_rerun": 2})
        self.assertEqual(groups[1], dict(inputs=[1, 3], data_samples=["b", "d"]))
        self.assertEqual([r.result for r in rows], [(True, 0), (False, 1), (True, 2), (False, 3)])

    def test_guard_fraction_merges_image_counts_across_tasks_and_slots(self):
        import io
        from unittest.mock import patch

        from fleet import compact, merge
        from metrics import Metrics

        items = []
        for index, observations in enumerate([[(1, 8, 2), (31, 4, 0)], [(1, 2, 1)], []]):
            m = Metrics(stream=io.StringIO())
            self.addCleanup(m.close)
            m.identity["group_id"] = "G1" if index < 2 else "G2"
            m.overload = OverloadSwitch(0, 0, batch_size=8, queue_limit=8)
            m.slots.shift = 0
            for observation in observations:
                m.guard_observe(*observation)
            # Keep summary's clock within the two test slots.
            with patch("metrics.time.monotonic", return_value=32):
                data = m.summary(0)
            items.append(dict(task_id=str(index), version=1, data=data))
        fleet = merge(items + items[:1], 32)
        groups = compact({"fleet": fleet}, essential=True)["fleet"]["groups"]
        self.assertEqual(
            groups["G1"]["guard"],
            dict(eligible=14, rerun=3, f=3 / 14, slots=[[0, 10, 3, 0.3], [30, 4, 0, 0.0]]),
        )
        self.assertEqual(groups["G2"]["guard"], dict(eligible=0, rerun=0, f=None, slots=[]))


class IntegrationTests(unittest.TestCase):
    def test_settings_baseline_and_invalid_combinations(self):
        import os
        from unittest.mock import patch

        from config import Config, ModelOptions

        env = dict(
            OVERLOAD_SWITCH="1",
            OVERLOAD_CAPACITY_RPS="12.3",
            BATCH_SIZE="1",
            QUEUE_LIMIT="2",
            DET_PRECISION="fp16",
            POSE_PRECISION="fp16",
            CUDNN_ALLOW_TF32="1",
            MATMUL_ALLOW_TF32="1",
        )
        with patch.dict(os.environ, env, clear=True):
            config = Config.from_env()
            self.assertEqual(config.overload_capacity_rps, 12.3)
            self.assertEqual(
                config.overload_options, OverloadOptions("fp32", "fp16", False, False, None)
            )
            self.assertEqual(ModelOptions.from_env(), ModelOptions("off", True, True))
            for key, value in [
                ("QUEUE_LIMIT", "4"),
                ("OVERLOAD_DET_PRECISION", "bf16"),
                ("OVERLOAD_POSE_PRECISION", "float64"),
                ("OVERLOAD_FP32_RATIO", "0"),
                ("OVERLOAD_FP32_RATIO", "nan"),
                ("OVERLOAD_ENTRY_QFULL_MS", "0"),
                ("OVERLOAD_ENTRY_QFULL_MS", "1001"),
                ("OVERLOAD_TF32", "on"),
                ("OVERLOAD_RATE_GATE", "2"),
                ("OVERLOAD_DET_GUARD_DELTA", "-1"),
                ("OVERLOAD_DET_GUARD_DELTA", "nan"),
                ("OVERLOAD_DET_GUARD_DELTA", "1.01"),
                ("OVERLOAD_CAPACITY_RPS", "nan"),
                ("OVERLOAD_TRIAL_START_MONOTONIC_S", "inf"),
            ]:
                with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                    Config.from_env()

    def test_switching_flips_both_models_and_tf32_without_wrapping_twice(self):
        import os
        import sys
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from config import ModelOptions
        from pose_core import PoseCore

        torch = SimpleNamespace(
            backends=SimpleNamespace(
                cudnn=SimpleNamespace(allow_tf32=False),
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            ),
            autocast=Mock(return_value=nullcontext()),
            float16="half",
        )
        core = PoseCore.__new__(PoseCore)
        feature = Mock()
        core.detector = SimpleNamespace(extract_feat=lambda _: (feature,))
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.dict(
                os.environ,
                {"OVERLOAD_SWITCH": "1", "OVERLOAD_DET_PRECISION": "fp16", "OVERLOAD_TF32": "1"},
            ),
        ):
            core.configure(ModelOptions("off", False, False))
            method = core.detector.extract_feat
            for mode in ("fp32", "overload", "overload", "fp32"):
                core.set_precision(mode)
                self.assertIs(core.detector.extract_feat, method)
                self.assertEqual(
                    (
                        core.pose_amp,
                        torch.backends.cudnn.allow_tf32,
                        torch.backends.cuda.matmul.allow_tf32,
                    ),
                    (mode == "overload",) * 3,
                )
                out = method(None)
                self.assertIs(out[0], feature.float.return_value if mode == "overload" else feature)
            self.assertEqual(torch.autocast.call_count, 2)


class GuardTests(unittest.TestCase):
    def test_post_nms_rank_and_full_precision_retry(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np
        from pose_core import PoseCore

        for scores, labels, expected_calls in (
            ([0.99, 0.55, 0.54], [1, 0, 0], 2),
            ([0.4, 0.3], [0, 0], 2),
            ([0.65, 0.4], [0, 0], 1),
            ([0.5, 0.375], [0, 0], 1),
            ([0.4, 0.299], [0, 0], 1),
            ([0.9, 0.8], [2, 2], 1),
            ([], [], 1),
        ):
            with self.subTest(scores=scores):
                people = Mock()
                people.cpu.return_value.numpy.return_value = SimpleNamespace(
                    scores=np.asarray(scores), labels=np.asarray(labels)
                )
                head = SimpleNamespace(predict_by_feat="fast")
                core = PoseCore.__new__(PoseCore)
                core.det_amp = core.pose_amp = True
                core.reference_active = False
                core.nms_predict = "original-nms"
                core.guard_delta = 0.125
                cudnn = SimpleNamespace(allow_tf32=True)
                matmul = SimpleNamespace(allow_tf32=True)
                torch = SimpleNamespace(
                    backends=SimpleNamespace(cudnn=cudnn, cuda=SimpleNamespace(matmul=matmul))
                )
                observed = []

                def run(inputs):
                    observed.append(
                        (head.predict_by_feat, core.det_amp, cudnn.allow_tf32, matmul.allow_tf32)
                    )
                    return [SimpleNamespace(pred_instances=people)]

                core.detector = SimpleNamespace(bbox_head=head, test_step=run)
                with patch.dict(sys.modules, {"torch": torch}):
                    core.detect({})
                self.assertEqual(observed[0], ("original-nms", True, True, True))
                self.assertEqual(len(observed), expected_calls)
                if expected_calls == 2:
                    self.assertEqual(observed[1], ("fast", False, False, False))
                self.assertTrue(
                    core.det_amp and core.pose_amp and cudnn.allow_tf32 and matmul.allow_tf32
                )
                self.assertEqual(head.predict_by_feat, "fast")

    def test_failed_guard_retry_restores_cuda_flags_for_next_batch(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from pose_core import PoseCore

        core = PoseCore.__new__(PoseCore)
        core.reference_active = False
        core.det_amp = True
        core.pose_amp = False
        core.guard_delta = 0.05
        core.nms_predict = Mock()
        normal = Mock()
        head = SimpleNamespace(predict_by_feat=normal)
        run = Mock(
            side_effect=[[SimpleNamespace(pred_instances=None)], RuntimeError("detector failed")]
        )
        core.detector = SimpleNamespace(test_step=run, bbox_head=head)
        cudnn, matmul = SimpleNamespace(allow_tf32=True), SimpleNamespace(allow_tf32=True)
        torch = SimpleNamespace(
            backends=SimpleNamespace(cudnn=cudnn, cuda=SimpleNamespace(matmul=matmul))
        )
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch("pose_core.person_score_gap", return_value=0.0),
            self.assertRaisesRegex(RuntimeError, "detector failed"),
        ):
            core.detect({})
        self.assertIs(head.predict_by_feat, normal)
        self.assertEqual(
            (core.det_amp, core.pose_amp, cudnn.allow_tf32, matmul.allow_tf32),
            (True, False, True, True),
        )

    def test_all_eight_experiment_combinations_and_guard_off_paths(self):
        import itertools
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from pose_core import PoseCore

        for det, pose, tf32 in itertools.product(("fp32", "fp16"), ("fp32", "fp16"), (False, True)):
            opts = OverloadOptions(det, pose, tf32)
            p = OverloadSwitch(0, 0, options=opts)
            self.assertEqual(
                p.precision("overload"),
                dict(mode="overload", det_precision=det, pose_precision=pose, tf32=tf32),
            )
            core = PoseCore.__new__(PoseCore)
            core.overload_options, core.precision_mode = opts, "fp32"
            core.reference_active = False
            core.guard_delta = None
            core.detector = Mock()
            cudnn, matmul = SimpleNamespace(allow_tf32=False), SimpleNamespace(allow_tf32=False)
            torch = SimpleNamespace(
                backends=SimpleNamespace(cudnn=cudnn, cuda=SimpleNamespace(matmul=matmul))
            )
            with patch.dict(sys.modules, {"torch": torch}):
                core.set_precision("overload")
                self.assertEqual(
                    (core.det_amp, core.pose_amp, cudnn.allow_tf32, matmul.allow_tf32),
                    (det == "fp16", pose == "fp16", tf32, tf32),
                )
                core.detect({})
                core.detector.test_step.assert_called_once()
                core.set_precision("fp32")
                self.assertFalse(
                    any((core.det_amp, core.pose_amp, cudnn.allow_tf32, matmul.allow_tf32))
                )


class DeviceWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_precision_change_and_prediction_share_one_worker(self):
        import threading
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        import numpy as np
        from engine import RealBackend

        engine = RealBackend(1)
        self.addCleanup(engine.close)
        events = []

        def select(mode):
            events.append((mode, threading.get_ident()))

        def predict(images):
            events.append(("predict", threading.get_ident()))
            return [{} for _ in images]

        engine.core = SimpleNamespace(
            set_precision=select,
            predict=predict,
            cuda=SimpleNamespace(OutOfMemoryError=MemoryError),
        )
        engine.decode_batch = AsyncMock(return_value=[np.zeros((1, 1, 3), dtype=np.uint8)])
        for mode in ("fp32", "overload", "fp32"):
            engine.batch_precision = mode
            self.assertEqual(await engine.predict([b"x"]), [{}])
        self.assertEqual(
            [x[0] for x in events], ["fp32", "predict", "overload", "predict", "fp32", "predict"]
        )
        self.assertEqual(len({x[1] for x in events}), 1)
        self.assertNotEqual(events[0][1], threading.get_ident())
