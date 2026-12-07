import sys
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from config import ModelOptions
from pose_core import PoseCore


class PosePrecisionTests(unittest.TestCase):
    def test_timing_event_failure_preserves_prediction(self):
        from unittest.mock import Mock

        from timing import stages

        for when in ("create", "first", "end"):
            core = PoseCore.__new__(PoseCore)
            core.reference_active = False
            core.cuda = Mock()
            first, last = Mock(), Mock()
            core.cuda.Event.side_effect = RuntimeError() if when == "create" else [first, last]
            if when == "first":
                first.record.side_effect = RuntimeError()
            if when == "end":
                last.record.side_effect = RuntimeError()
            core._forward = Mock(return_value=[{"ok": 1}])
            sample = {}
            token = stages.set(sample)
            try:
                self.assertEqual(core.predict([None]), [{"ok": 1}])
                self.assertIsNone(sample["_gpu_runs"][0][2])
            finally:
                stages.reset(token)

    def test_autocast_is_scoped_to_pose_and_coordinates_return_as_fp32(self):
        # Observe the real predict() boundaries without loading CUDA or model weights.
        active = False

        @contextmanager
        def autocast(device, dtype, enabled):
            nonlocal active
            self.assertEqual((device, dtype), ("cuda", np.float16))
            active = enabled
            try:
                yield
            finally:
                active = False

        torch = SimpleNamespace(no_grad=nullcontext, autocast=autocast, float16=np.float16)
        dataset = SimpleNamespace(pseudo_collate=list)
        for mode in ("fp32", "fp16"):
            with (
                self.subTest(mode=mode),
                patch.dict(sys.modules, {"torch": torch, "mmengine.dataset": dataset}),
            ):
                observed = []

                def detect(_):
                    observed.append(("det", active))
                    return [object()]

                def pose(_):
                    observed.append(("pose", active))

                    # A float64 sentinel distinguishes FP32 conversion from list conversion alone.
                    def array(dims):
                        return np.full((133, dims), 1 + 2**-26, dtype=np.float64)

                    fields = SimpleNamespace(keypoints=array(3), transformed_keypoints=array(2))
                    return [SimpleNamespace(pred_instances=fields)]

                core = PoseCore.__new__(PoseCore)
                core.detector = SimpleNamespace(test_step=detect)
                core.pose = SimpleNamespace(test_step=pose, dataset_meta={})
                core.det_transform = core.pose_transform = dict
                core.configure(ModelOptions("off", False, False, pose_precision=mode))
                with patch("pose_core.person_box", return_value=np.zeros(4, np.float32)):
                    (row,) = core.predict([np.zeros((2, 2, 3), np.uint8)])
                self.assertEqual(observed, [("det", False), ("pose", mode == "fp16")])
                for name in ("keypoints_2d", "keypoints_3d"):
                    self.assertEqual(row[name][0][0], 1 if mode == "fp16" else 1 + 2**-26)
