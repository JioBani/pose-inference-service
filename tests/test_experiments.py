import io
import json
import os
import unittest
from unittest.mock import patch

from app import application
from config import Config, ModelOptions, group_id
from metrics import Metrics


class Experiments(unittest.TestCase):
    def test_switches_independent_and_batch_options_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ModelOptions.from_env(), ModelOptions("off", True, True))
        with patch.dict(
            os.environ,
            dict(
                BATCH_SIZE="8",
                QUEUE_LIMIT="8",
                BATCH_WAIT_MS="3",
                MATMUL_ALLOW_TF32="1",
                DET_PRECISION="fp16",
            ),
        ):
            c, m = Config.from_env(), ModelOptions.from_env()
            self.assertEqual((c.batch, c.capacity, c.window), (8, 8, 0.003))
            self.assertEqual(
                (m.det_precision, m.pose_precision, m.cudnn_allow_tf32, m.matmul_allow_tf32),
                ("fp16", "fp32", False, True),
            )

    def test_bad_values_rejected_before_loading_model(self):
        for name in (
            "DET_PRECISION",
            "POSE_PRECISION",
            "CUDNN_ALLOW_TF32",
            "MATMUL_ALLOW_TF32",
            "GROUP_ID",
        ):
            with (
                self.subTest(name=name),
                patch.dict(os.environ, {name: "not allowed!"}),
                self.assertRaises(ValueError),
            ):
                application(io.StringIO())

    def test_group_in_every_encoding(self):
        with patch.dict(os.environ, {"GROUP_ID": "A-2"}):
            m = Metrics(stream=io.StringIO())
            self.assertEqual(group_id(), "A-2")
            for event, fields in [
                ("ready", {}),
                ("starting", {"settings": "z" * 2000}),
                ("aggregate", m.summary(0)),
            ]:
                self.assertEqual(json.loads(m.format_event(event, fields))["group_id"], "A-2")
