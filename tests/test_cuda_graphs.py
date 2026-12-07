import base64
import json
import os
import sys
import unittest
import zlib
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config import Config
from cuda_graphs import CapturedForward, HeadOutput, Stage, capture_sizes, prepare_graphs


class GraphTests(unittest.TestCase):
    def test_config_and_static_sizes(self):
        for value, expected in ((None, False), ("0", False), ("1", True)):
            with patch.dict(
                os.environ, {} if value is None else {"CUDA_GRAPHS": value}, clear=True
            ):
                self.assertEqual(Config.from_env().cuda_graphs, expected)
        for value in ("", "true", "2"):
            with patch.dict(os.environ, {"CUDA_GRAPHS": value}, clear=True):
                with self.assertRaisesRegex(ValueError, "CUDA_GRAPHS"):
                    Config.from_env()
        self.assertEqual(capture_sizes(4), (4, 1, 2, 3))
        self.assertEqual(capture_sizes(8), (8, 4, 1, 2, 3))

    def setUp(self):
        def model(head_name):
            return SimpleNamespace(
                extract_feat=lambda image: ("eager", image.shape[0]),
                **{head_name: SimpleNamespace(forward=lambda features: features)},
            )

        self.cuda = Mock(OutOfMemoryError=MemoryError)
        self.cuda.memory_reserved.return_value = 128 << 20
        self.cuda.memory_allocated.return_value = self.cuda.max_memory_allocated.return_value = 1
        self.cuda.mem_get_info.return_value = (1 << 30, 2 << 30)
        self.torch = SimpleNamespace(
            cuda=self.cuda,
            backends=SimpleNamespace(
                cudnn=SimpleNamespace(allow_tf32=False),
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            ),
        )
        self.core = SimpleNamespace(
            detector=model("bbox_head"),
            pose=model("head"),
            reference_active=False,
            layout="off",
            shadow_boxes=True,
            allocator_budget=None,
        )

        def select(mode):
            self.core.precision_mode = mode
            self.core.det_amp = False
            self.core.pose_amp = mode == "overload"
            self.torch.backends.cudnn.allow_tf32 = self.core.pose_amp
            self.torch.backends.cuda.matmul.allow_tf32 = self.core.pose_amp

        self.core.set_precision = select
        select("fp32")

    def test_modes_partial_failure_reference_and_guard(self):
        attempts = []

        def capture(stage, batch, deadline):
            mode = self.core.precision_mode
            attempts.append((mode, stage.name, batch))
            if (mode, stage.name, batch) == ("overload", "det", 4):
                raise MemoryError
            return Mock(
                accepts=lambda image: image.valid_shape,
                return_value=HeadOutput((mode, stage.name, batch)),
            )

        with (
            patch.dict(sys.modules, {"torch": self.torch}),
            patch.object(Stage, "capture", capture),
        ):
            report = prepare_graphs(
                self.core, SimpleNamespace(overload_switch=True, batch=4), monotonic() + 110
            )
        self.assertEqual(len(attempts), 16)
        self.assertEqual(attempts[:2], [("overload", "det", 4), ("overload", "pose", 4)])
        self.assertEqual(report["modes"]["overload"]["det"][0][1], "oom")
        self.assertEqual(report["modes"]["overload"]["amp_tf32"], [0, 1, 1, 1])
        self.assertEqual(report["modes"]["fp32"]["amp_tf32"], [0, 0, 0, 0])
        self.assertEqual(self.core.precision_mode, "fp32")
        image = SimpleNamespace(shape=(4,), valid_shape=True)

        def call(model, head):
            return head.forward(model.extract_feat(image))

        pose, det = self.core.pose, self.core.detector
        self.assertEqual(call(det, det.bbox_head), ("fp32", "det", 4))
        self.core.set_precision("overload")
        self.assertEqual(call(det, det.bbox_head), ("eager", 4))
        self.assertEqual(call(pose, pose.head), ("overload", "pose", 4))
        self.core.reference_active = True
        self.assertEqual(call(pose, pose.head), ("eager", 4))
        self.core.reference_active = False
        image.valid_shape = False
        self.assertEqual(call(pose, pose.head), ("eager", 4))
        image.valid_shape = True
        # A temporary TF32 override for a detector retry must miss its normal key.
        image.shape = (1,)
        self.torch.backends.cudnn.allow_tf32 = False
        self.assertEqual(call(det, det.bbox_head), ("eager", 1))

    def test_b8_replays_independent_main_and_overload_captures(self):
        def capture(stage, batch, deadline):
            value = (self.core.precision_mode, stage.name, batch)
            return Mock(accepts=lambda image: True, return_value=HeadOutput(value))

        with (
            patch.dict(sys.modules, {"torch": self.torch}),
            patch.object(Stage, "capture", capture),
        ):
            report = prepare_graphs(
                self.core, SimpleNamespace(overload_switch=True, batch=8), monotonic() + 110
            )

        image = SimpleNamespace(shape=(8,))
        for mode in ("fp32", "overload"):
            self.core.set_precision(mode)
            for name, model, head in (
                ("det", self.core.detector, self.core.detector.bbox_head),
                ("pose", self.core.pose, self.core.pose.head),
            ):
                self.assertEqual(report["modes"][mode][name][0][:2], [8, "ok"])
                self.assertEqual(head.forward(model.extract_feat(image)), (mode, name, 8))

    def test_startup_deadline_leaves_eager_callable(self):
        original = self.core.detector.extract_feat
        with (
            patch.dict(sys.modules, {"torch": self.torch}),
            patch.object(Stage, "capture") as capture,
        ):
            report = prepare_graphs(
                self.core, SimpleNamespace(overload_switch=False, batch=8), monotonic()
            )
        capture.assert_not_called()
        self.assertIs(self.core.detector.extract_feat, original)
        self.assertEqual([r[1] for r in report["modes"]["static"]["det"]], ["budget"] * 5)

    def test_copy_in_replay_then_independent_nested_outputs(self):
        class Tensor:
            dtype, device, shape = "fp32", "fake:0", (1, 3)

            def __init__(self, value):
                self.value = value

            def stride(self):
                return (3, 1)

            def copy_(self, other):
                self.value = other.value

            def clone(self):
                return Tensor(self.value)

        static, out = Tensor(0), Tensor(0)
        graph = SimpleNamespace(replay=lambda: setattr(out, "value", static.value + 1))
        forward = CapturedForward(graph, static, ([out],))
        self.assertTrue(forward.accepts(Tensor(10)))
        first = forward(Tensor(10)).values
        second = forward(Tensor(20)).values
        self.assertEqual((first[0][0].value, second[0][0].value), (11, 21))
        self.assertIsInstance(first[0], list)

    def test_bounded_ready_preserves_capture_results(self):
        from metrics import LIFECYCLE_BYTES, Metrics

        metrics = Metrics.__new__(Metrics)
        metrics.identity = {"target": "t" * 2500, "group_id": "G4"}
        rows = [[b, "RuntimeError", 12345 + b, 12345 + b] for b in (4, 1, 2, 3, 8)]
        report = {m: {"det": rows, "pose": rows} for m in ("fp32", "overload")}
        line = metrics.format_event("ready", {"health": 200, "cuda_graphs": report})
        self.assertLessEqual(len(line.encode()) + 1, LIFECYCLE_BYTES)
        packed = json.loads(line)["cuda_graphs"]["zlib64"]
        self.assertEqual(json.loads(zlib.decompress(base64.b64decode(packed))), report)
