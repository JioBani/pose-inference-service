import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock


class DetectorTests(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("torch") and find_spec("mmengine"), "requires torch and mmengine"
    )
    def test_reference_fp32_detector_box(self):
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
        core.configure(ModelOptions("off", True, False, False, False), True)
        values = torch.tensor([[[[2.0, -2.0]]]], dtype=torch.float32)
        levels = (values,)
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
