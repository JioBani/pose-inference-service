"""Batched person detection and whole-body pose estimation on one CUDA device."""

import json
import os
from contextvars import ContextVar
from pathlib import Path
from time import monotonic

import numpy as np
from admission import Busy, RetryBudget
from config import ModelOptions, OverloadOptions, flag
from detector import fast_detector, person_box, person_score_gap, selected_detail
from pose_decode import (
    DeviceError,
    ModelError,
    SingleImageOOM,
    device_error,
    error_location,
    fast_pose_decode,
    pose_row,
)
from timing import active_stage, stages

prepared_detector = ContextVar("prepared_detector", default=None)


class Prediction(dict):
    """HTTP JSON uses the keys; shadow diagnostics use private attributes."""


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

    if (sample := stages.get()) is not None:
        sample["_oom_split"] = True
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


def use_channels_last(model, reference):
    import torch

    model.to(memory_format=torch.channels_last)

    def format_input(module, args, batch):
        if not reference():
            batch["inputs"] = batch["inputs"].contiguous(memory_format=torch.channels_last)
        return batch

    model.data_preprocessor.register_forward_hook(format_input)


def configure_cuda(torch) -> int | None:
    limit = os.getenv("GPU_MEM_LIMIT_MB")
    budget = None
    if limit is not None:
        limit_bytes = int(limit) * 1024**2
        if limit_bytes <= 0:
            raise ValueError("GPU_MEM_LIMIT_MB must be positive")
        free, total = torch.cuda.mem_get_info(0)
        budget = min(limit_bytes, int(free * 0.7))
        torch.cuda.set_per_process_memory_fraction(budget / total, 0)
        print(json.dumps(dict(event="allocator_limit", bytes=budget, free_bytes=free)), flush=True)
    torch.backends.cudnn.benchmark = flag("CUDNN_BENCHMARK")
    options = ModelOptions.from_env()
    torch.backends.cudnn.allow_tf32 = options.cudnn_allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = options.matmul_allow_tf32
    return budget


class PoseCore:
    def __init__(self):
        import torch

        self.allocator_budget = configure_cuda(torch)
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
        self.prefetch_transform = Compose(transforms) if flag("PIPELINE_OVERLAP") else None
        self.pose = init_model(
            pose_config,
            "/models/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth",
            device="cuda:0",
            cfg_options={"model.test_cfg.flip_test": False, "model.backbone.init_cfg": None},
        )
        self.pose_transform = Compose(self.pose.cfg.test_dataloader.dataset.pipeline)
        self.reference_methods = [
            (self.detector, "extract_feat", self.detector.extract_feat),
            (self.detector.bbox_head, "predict_by_feat", self.detector.bbox_head.predict_by_feat),
            (self.pose.head, "decode", self.pose.head.decode),
        ]
        self.shadow_boxes = float(os.getenv("SHADOW_RATE", "0")) > 0
        self.configure(options)

    def configure(self, options: ModelOptions) -> None:
        self.reference_active = False
        self.layout = options.layout
        self.pose_amp = options.pose_precision == "fp16"
        self.det_amp = options.det_precision == "fp16"
        self.overload_options = OverloadOptions.from_env()
        self.precision_mode = "fp32"
        switch_det = flag("OVERLOAD_SWITCH") and self.overload_options.det_precision == "fp16"
        self.guard_delta = self.overload_options.det_guard_delta if switch_det else None
        if self.guard_delta is not None:
            self.nms_predict = self.detector.bbox_head.predict_by_feat
        if self.det_amp or switch_det:
            import torch

            extract = self.detector.extract_feat

            def extract_half(inputs):
                if not self.det_amp:
                    return extract(inputs)
                with torch.autocast("cuda", dtype=torch.float16):
                    features = extract(inputs)
                return tuple(level.float() for level in features)

            self.detector.extract_feat = extract_half
        if options.det_fastpath:
            head = self.detector.bbox_head
            head.predict_by_feat = fast_detector(head)
        if options.fast_decode:
            self.pose.head.decode = fast_pose_decode(self.pose.head.decoder)
        if options.layout in {"det", "both"}:
            use_channels_last(self.detector, lambda: self.reference_active)
        if options.layout in {"pose", "both"}:
            use_channels_last(self.pose, lambda: self.reference_active)

    def set_precision(self, mode):
        """Called by the single device worker before the first attempt of a batch."""
        import torch

        if self.precision_mode == mode:
            return
        overload = mode == "overload"
        opts = self.overload_options
        self.det_amp = overload and opts.det_precision == "fp16"
        self.pose_amp = overload and opts.pose_precision == "fp16"
        tf32 = overload and opts.tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
        self.precision_mode = mode

    def detect(self, inputs):
        if self.reference_active or not self.det_amp or self.guard_delta is None:
            return self.detector.test_step(inputs)
        import torch

        # The top-one shortcut cannot expose the runner-up. Use original NMS
        # for the approximate observation, exactly as in the calibration replay.
        head = self.detector.bbox_head
        normal_head = head.predict_by_feat
        try:
            head.predict_by_feat = self.nms_predict
            rows = self.detector.test_step(inputs)
        finally:
            head.predict_by_feat = normal_head
        selected = [
            i
            for i, row in enumerate(rows)
            if (gap := person_score_gap(row.pred_instances)) is not None and gap < self.guard_delta
        ]
        if (sample := stages.get()) is not None:
            # Count guarded detector work, including a second attempt after OOM.
            sample["_guard_eligible"] = sample.get("_guard_eligible", 0) + len(rows)
            sample["_guard_rerun"] = sample.get("_guard_rerun", 0) + len(selected)
        if not selected:
            return rows
        # MMEngine pseudo_collate preserves a list of inputs and data_samples.
        retry_inputs = (
            inputs
            if len(selected) == len(rows)
            else {k: [values[i] for i in selected] for k, values in inputs.items()}
        )
        cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
        old_cudnn, old_matmul = cudnn.allow_tf32, matmul.allow_tf32
        try:
            self.det_amp = False
            cudnn.allow_tf32 = False
            matmul.allow_tf32 = False
            replacements = self.detector.test_step(retry_inputs)
            for i, replacement in zip(selected, replacements, strict=True):
                rows[i] = replacement
            return rows
        finally:
            self.det_amp = True
            cudnn.allow_tf32, matmul.allow_tf32 = old_cudnn, old_matmul

    def reference(self, image):
        from contextlib import ExitStack

        import torch

        with ExitStack() as restore:

            def replace(obj, key, value):
                restore.callback(setattr, obj, key, getattr(obj, key))
                setattr(obj, key, value)

            replace(self, "reference_active", True)
            replace(self, "pose_amp", False)
            replace(torch.backends.cudnn, "allow_tf32", False)
            replace(torch.backends.cuda.matmul, "allow_tf32", False)
            replace(torch.backends.cudnn, "benchmark", False)
            for obj, name, original in self.reference_methods:
                replace(obj, name, original)
            for name, model in (("det", self.detector), ("pose", self.pose)):
                if self.layout in (name, "both"):
                    restore.callback(model.to, memory_format=torch.channels_last)
                    model.to(memory_format=torch.contiguous_format)
            with torch.autocast("cuda", enabled=False):
                return self.predict([image])[0]

    def predict(self, images):
        sample = stages.get()
        if self.reference_active or sample is None:
            return self._forward(images)
        start = monotonic()
        events = None
        try:
            first, end = self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True)
            first.record()
            events = (first, end)
        except Exception:
            pass
        try:
            return self._forward(images)
        finally:
            if events is not None:
                try:
                    end.record()
                except Exception:
                    events = None
            sample.setdefault("_gpu_runs", []).append((len(images), start, events))

    def _forward(self, images: list) -> list[dict]:
        import torch
        from mmengine.dataset import pseudo_collate

        with torch.no_grad():
            with active_stage("det_pipeline"):
                prepared = prepared_detector.get()
                if prepared is not None and len(images) == 1 and images[0] is prepared[0]:
                    inputs = pseudo_collate([prepared[1]])
                else:
                    inputs = pseudo_collate(
                        [
                            self.det_transform(dict(img=image, img_id=i))
                            for i, image in enumerate(images)
                        ]
                    )
            with active_stage("det_test_step_including_data_preprocessor"):
                detections = self.detect(inputs)
            with active_stage("select_boxes"):
                if getattr(self, "shadow_boxes", False):
                    choices = [
                        selected_detail(d.pred_instances, image.shape[:2])
                        for d, image in zip(detections, images, strict=True)
                    ]
                    boxes = [box for box, _ in choices]
                else:
                    choices = None
                    boxes = [
                        person_box(d, image) for d, image in zip(detections, images, strict=True)
                    ]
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
                if self.pose_amp:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                        poses = self.pose.test_step(inputs)
                else:
                    poses = self.pose.test_step(inputs)
            with active_stage("postprocess"):
                if len(poses) != len(images):
                    raise ValueError("Pose batch size mismatch")
                results = []
                for image, pose in zip(images, poses, strict=True):
                    row = pose_row(pose, dtype=np.float32 if self.pose_amp else None)
                    if isinstance(row, dict):
                        row = Prediction(row)
                        if choices is not None:
                            box, score = choices[len(results)]
                            row.box = (box.tolist(), score)
                        row.image_size = (image.shape[1], image.shape[0])
                    results.append(row)
                return results
