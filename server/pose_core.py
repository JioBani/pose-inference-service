"""Batched person detection and whole-body pose estimation on one CUDA device."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from config import ModelOptions, flag
from detector import batch_boxes, cpu_detector_postprocess, fast_detector, person_box, selected_box
from pose_cli import FileBatches
from pose_decode import batch_decode, coordinates, fast_pose_decode, pose_row
from preprocess import Prepared
from timing import active_stage

__all__ = [
    "PoseCore",
    "Prepared",
    "batch_boxes",
    "cpu_detector_postprocess",
    "fast_detector",
    "person_box",
    "selected_box",
    "batch_decode",
    "coordinates",
    "fast_pose_decode",
    "FileBatches",
    "BatchTooLarge",
    "service_predict",
    "stage",
    "main",
]

PRECISIONS = ("fp32", "det_fp16", "fp16")


class BatchTooLarge(RuntimeError):
    """A multi-image allocation still failed after one split."""


def service_predict(predict, images, cuda):
    # Release exception frames (and their live tensors) before empty_cache.
    try:
        return predict(images)
    except cuda.OutOfMemoryError:
        pass
    cuda.empty_cache()
    if len(images) == 1:
        raise cuda.OutOfMemoryError("single-image inference exhausted CUDA memory")
    cut = len(images) // 2
    results = []
    for part in (images[:cut], images[cut:]):
        try:
            results.extend(predict(part))
        except cuda.OutOfMemoryError:
            pass
        else:
            continue
        cuda.empty_cache()
        if len(part) == 1:
            raise cuda.OutOfMemoryError("single-image retry exhausted CUDA memory")
        raise BatchTooLarge("split batch exhausted CUDA memory")
    return results


def use_channels_last(model):
    import torch

    model.to(memory_format=torch.channels_last)

    def format_input(module, args, batch):
        batch["inputs"] = batch["inputs"].contiguous(memory_format=torch.channels_last)
        return batch

    model.data_preprocessor.register_forward_hook(format_input)


@contextmanager
def stage(measurements, name):
    if measurements is None:
        with active_stage(name):
            yield
        return
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    measurements[name] = (time.perf_counter() - start) * 1000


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
    torch.backends.cudnn.allow_tf32 = flag("CUDNN_ALLOW_TF32")
    torch.backends.cuda.matmul.allow_tf32 = flag("MATMUL_ALLOW_TF32")


class PoseCore:
    def __init__(self, precision: str):
        if precision not in PRECISIONS:
            raise ValueError("PRECISION")
        import torch

        configure_cuda(torch)
        self.cuda = torch.cuda
        import mmdet
        import rtmpose3d  # noqa: F401 (registers project-specific components)
        from mmdet.apis import init_detector
        from mmdet.utils import get_test_pipeline_cfg
        from mmengine.dataset import Compose
        from mmpose.apis import init_model

        options = ModelOptions.from_env(precision)
        det_config = Path(mmdet.__file__).parent / ".mim/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py"
        pose_config = "/opt/mmpose/projects/rtmpose3d/configs/rtmw3d-x_8xb32_cocktail14-384x288.py"
        self.detector = init_detector(
            os.getenv("DET_CONFIG", str(det_config)),
            os.getenv(
                "DET_WEIGHTS", "/models/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth"
            ),
            device="cuda:0",
        )
        transforms = get_test_pipeline_cfg(self.detector.cfg.copy())
        transforms[0].type = "mmdet.LoadImageFromNDArray"
        self.det_transform = Compose(transforms)
        self.sync_reduce = options.sync_reduce
        if precision != "fp32":
            extract = self.detector.extract_feat

            def mixed_features(inputs):
                with torch.autocast("cuda", dtype=torch.float16):
                    features = extract(inputs)
                return tuple(level.float() for level in features)

            self.detector.extract_feat = mixed_features
        self.pose = init_model(
            os.getenv("POSE_CONFIG", pose_config),
            os.getenv(
                "POSE_WEIGHTS", "/models/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth"
            ),
            device="cuda:0",
            cfg_options={"model.test_cfg.flip_test": False, "model.backbone.init_cfg": None},
        )
        self.pose_transform = Compose(self.pose.cfg.test_dataloader.dataset.pipeline)
        self.pose_amp = precision == "fp16"
        self.configure(
            options, precision, os.getenv("DET_CONFIG", str(det_config)) == str(det_config)
        )

    def configure(self, options: ModelOptions, precision: str, reference_detector: bool) -> None:
        self.fastpath_audit: list[dict] = []
        if options.det_fastpath:
            if self.sync_reduce or precision != "fp32" or not reference_detector:
                raise ValueError("DET_FASTPATH requires reference FP32 with SYNC_REDUCE off")
            head = self.detector.bbox_head
            head.predict_by_feat = fast_detector(head, options.compare_boxes, self.fastpath_audit)
        if self.sync_reduce:
            if precision != "fp32" or not reference_detector:
                raise ValueError("SYNC_REDUCE requires the reference FP32 detector")
            head = self.detector.bbox_head
            head.predict_by_feat = cpu_detector_postprocess(head.predict_by_feat)
            self.pose.head.decode = batch_decode(self.pose.head.decode)
        if options.fast_decode:
            if precision != "fp32":
                raise ValueError("POSE_DECODE_FAST requires FP32")
            self.pose.head.decode = fast_pose_decode(self.pose.head.decoder)
        if options.layout in {"det", "both"}:
            use_channels_last(self.detector)
        if options.layout in {"pose", "both"}:
            use_channels_last(self.pose)

    def prepare_images(self, images: list[np.ndarray]) -> list[Prepared]:
        samples = [self.det_transform(dict(img=image, img_id=i)) for i, image in enumerate(images)]
        return [Prepared(image, sample) for image, sample in zip(images, samples, strict=True)]

    def predict(self, images: list, timings: dict | None = None) -> list[dict]:
        import torch
        from mmengine.dataset import pseudo_collate

        with torch.no_grad():
            with stage(timings, "det_pipeline"):
                if isinstance(images[0], Prepared):
                    prepared = images
                    images = [p.image for p in prepared]
                    for i, p in enumerate(prepared):
                        p.sample["data_samples"].set_metainfo(dict(img_id=i))
                else:
                    prepared = self.prepare_images(images)
                inputs = pseudo_collate([p.sample for p in prepared])
            with stage(timings, "det_test_step_including_data_preprocessor"):
                detections = self.detector.test_step(inputs)
            with stage(timings, "select_boxes"):
                boxes = (
                    batch_boxes(detections, images)
                    if self.sync_reduce
                    else [person_box(d, image) for d, image in zip(detections, images, strict=True)]
                )
            del inputs, detections
            with stage(timings, "pose_pipeline"):
                batch = []
                for image, box in zip(images, boxes):
                    sample = dict(self.pose.dataset_meta)
                    sample.update(
                        img=image, bbox=box[None, :], bbox_score=np.ones(1, dtype=np.float32)
                    )
                    batch.append(self.pose_transform(sample))
                inputs = pseudo_collate(batch)
            with stage(timings, "pose_test_step_including_data_preprocessor"):
                with torch.autocast("cuda", enabled=self.pose_amp):
                    poses = self.pose.test_step(inputs)
            with stage(timings, "postprocess"):
                if len(poses) != len(images):
                    raise ValueError("Pose batch size mismatch")
                return [pose_row(p) for p in poses]


def main() -> None:
    from pose_cli import main as run_cli

    run_cli(PoseCore, PRECISIONS, stage)


if __name__ == "__main__":
    main()
