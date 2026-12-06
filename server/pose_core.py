"""Batched person detection and whole-body pose estimation on one CUDA device."""

import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from admission import Busy, RetryBudget
from config import ModelOptions, flag
from detector import fast_detector, person_box
from pose_decode import (
    DeviceError,
    ModelError,
    SingleImageOOM,
    device_error,
    error_location,
    fast_pose_decode,
    pose_row,
)
from timing import active_stage


def service_predict(predict, images, cuda, budget: RetryBudget | None = None, indices=None):
    if not images:
        return []

    def run(group):
        try:
            rows = predict(group)
            if len(rows) != len(group):
                raise ValueError("model batch size mismatch")
            return rows
        except cuda.OutOfMemoryError as exc:
            failure = SingleImageOOM(error_location(exc)) if len(group) == 1 else None
        # Release traceback-held tensors before the allocator is cleared.
        cuda.empty_cache()
        return [failure] if failure else None

    started = monotonic()
    rows = run(images)
    if rows is not None:
        return rows

    indices = range(len(images)) if indices is None else indices
    results = [None] * len(images)
    estimate = max(budget.estimate if budget else 0, monotonic() - started)

    def finish(pos, row):
        results[pos] = row
        if budget:
            budget.publish(indices[pos], row)

    def retry(positions):
        nonlocal estimate
        if budget:
            eligible = []
            now = monotonic()
            for pos in positions:
                remaining = budget.deadlines[indices[pos]] - now
                if remaining <= 0 or remaining < estimate:
                    finish(pos, Busy("deadline", "retry"))
                else:
                    eligible.append(pos)
            positions = eligible
        if not positions:
            return
        start = monotonic()
        try:
            rows = run([images[p] for p in positions])
        except Exception as exc:
            # A failed retry owns only this subgroup; its siblings have independent results.
            kind = DeviceError if device_error(exc) else ModelError
            rows = [kind(error_location(exc))] * len(positions)
        estimate = max(estimate, monotonic() - start)
        if rows is None:
            split(positions)
        else:
            for pos, row in zip(positions, rows, strict=True):
                finish(pos, row)

    def split(positions):
        cut = len(positions) // 2
        retry(positions[:cut])
        retry(positions[cut:])

    split(range(len(images)))
    return results


def use_channels_last(model):
    import torch

    model.to(memory_format=torch.channels_last)

    def format_input(module, args, batch):
        batch["inputs"] = batch["inputs"].contiguous(memory_format=torch.channels_last)
        return batch

    model.data_preprocessor.register_forward_hook(format_input)


def configure_cuda(torch) -> None:
    limit = os.getenv("GPU_MEM_LIMIT_MB")
    if limit is not None:
        limit_bytes = int(limit) * 1024**2
        if limit_bytes <= 0:
            raise ValueError("GPU_MEM_LIMIT_MB must be positive")
        free, total = torch.cuda.mem_get_info(0)
        budget = min(limit_bytes, int(free * 0.7))
        torch.cuda.set_per_process_memory_fraction(budget / total, 0)
        print(json.dumps(dict(event="allocator_limit", bytes=budget, free_bytes=free)), flush=True)
    torch.backends.cudnn.benchmark = flag("CUDNN_BENCHMARK")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class PoseCore:
    def __init__(self):
        import torch

        configure_cuda(torch)
        self.cuda = torch.cuda
        import mmdet
        import rtmpose3d  # noqa: F401 (registers project-specific components)
        from mmdet.apis import init_detector
        from mmdet.utils import get_test_pipeline_cfg
        from mmengine.dataset import Compose
        from mmpose.apis import init_model

        options = ModelOptions.from_env()
        det_config = Path(mmdet.__file__).parent / ".mim/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py"
        pose_config = "/opt/mmpose/projects/rtmpose3d/configs/rtmw3d-x_8xb32_cocktail14-384x288.py"
        self.detector = init_detector(
            str(det_config),
            "/models/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth",
            device="cuda:0",
        )
        transforms = get_test_pipeline_cfg(self.detector.cfg.copy())
        transforms[0].type = "mmdet.LoadImageFromNDArray"
        self.det_transform = Compose(transforms)
        self.pose = init_model(
            pose_config,
            "/models/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth",
            device="cuda:0",
            cfg_options={"model.test_cfg.flip_test": False, "model.backbone.init_cfg": None},
        )
        self.pose_transform = Compose(self.pose.cfg.test_dataloader.dataset.pipeline)
        self.configure(options)

    def configure(self, options: ModelOptions) -> None:
        if options.det_fastpath:
            head = self.detector.bbox_head
            head.predict_by_feat = fast_detector(head)
        if options.fast_decode:
            self.pose.head.decode = fast_pose_decode(self.pose.head.decoder)
        if options.layout in {"det", "both"}:
            use_channels_last(self.detector)
        if options.layout in {"pose", "both"}:
            use_channels_last(self.pose)

    def predict(self, images: list) -> list[dict]:
        import torch
        from mmengine.dataset import pseudo_collate

        with torch.no_grad():
            with active_stage("det_pipeline"):
                inputs = pseudo_collate(
                    [
                        self.det_transform(dict(img=image, img_id=i))
                        for i, image in enumerate(images)
                    ]
                )
            with active_stage("det_test_step_including_data_preprocessor"):
                detections = self.detector.test_step(inputs)
            with active_stage("select_boxes"):
                boxes = [person_box(d, image) for d, image in zip(detections, images, strict=True)]
            del inputs, detections
            with active_stage("pose_pipeline"):
                batch = []
                for image, box in zip(images, boxes):
                    sample = dict(self.pose.dataset_meta)
                    sample.update(
                        img=image, bbox=box[None, :], bbox_score=np.ones(1, dtype=np.float32)
                    )
                    batch.append(self.pose_transform(sample))
                inputs = pseudo_collate(batch)
            with active_stage("pose_test_step_including_data_preprocessor"):
                poses = self.pose.test_step(inputs)
            with active_stage("postprocess"):
                if len(poses) != len(images):
                    raise ValueError("Pose batch size mismatch")
                return [pose_row(p) for p in poses]
