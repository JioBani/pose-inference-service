"""Batched person detection and whole-body pose estimation on one CUDA device."""

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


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


def flag(name):
    value = os.getenv(name, "0").lower()
    if value not in ("0", "1", "false", "true"):
        raise ValueError(name)
    return value in ("1", "true")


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
        yield
        return
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    measurements[name] = (time.perf_counter() - start) * 1000


def person_box(prediction, image):
    people = prediction.pred_instances.cpu().numpy()
    candidates = np.flatnonzero((people.labels == 0) & (people.scores >= 0.3))
    if candidates.size:
        best = candidates[people.scores[candidates].argmax()]
        return np.asarray(people.bboxes[best], dtype=np.float32)
    height, width = image.shape[:2]
    return np.array([0, 0, width, height], dtype=np.float32)


def coordinates(instance, field, dimensions):
    points = np.asarray(getattr(instance, field))
    if points.shape == (1, 133, dimensions):
        points = points[0]
    if points.shape != (133, dimensions) or not np.isfinite(points).all():
        raise ValueError(f"Invalid coordinates in {field}")
    return points.tolist()


class PoseCore:
    def __init__(self, precision):
        if precision not in PRECISIONS:
            raise ValueError("PRECISION")
        import torch
        limit = os.getenv("GPU_MEM_LIMIT_MB")
        if limit is not None:
            limit_bytes = int(limit) * 1024**2
            if limit_bytes <= 0:
                raise ValueError("GPU_MEM_LIMIT_MB must be positive")
            free, total = torch.cuda.mem_get_info(0)
            budget = min(limit_bytes, int(free * .7))
            torch.cuda.set_per_process_memory_fraction(budget / total, 0)
            print(json.dumps(dict(event="allocator_limit", bytes=budget, free_bytes=free)), flush=True)
        self.cuda = torch.cuda
        import mmdet
        from mmdet.apis import init_detector
        from mmdet.utils import get_test_pipeline_cfg
        from mmengine.dataset import Compose
        from mmpose.apis import init_model
        import rtmpose3d  # registers project-specific components

        layout = os.getenv("CHANNELS_LAST", "off").lower()
        if layout not in {"off", "det", "pose", "both"}:
            raise ValueError("CHANNELS_LAST must be off, det, pose or both")
        torch.backends.cudnn.benchmark = flag("CUDNN_BENCHMARK")
        torch.backends.cudnn.allow_tf32 = flag("CUDNN_ALLOW_TF32")
        torch.backends.cuda.matmul.allow_tf32 = flag("MATMUL_ALLOW_TF32")
        det_config = Path(mmdet.__file__).parent / ".mim/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py"
        pose_config = "/opt/mmpose/projects/rtmpose3d/configs/rtmw3d-x_8xb32_cocktail14-384x288.py"
        self.detector = init_detector(
            os.getenv("DET_CONFIG", str(det_config)),
            os.getenv("DET_WEIGHTS", "/models/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth"),
            device="cuda:0")
        transforms = get_test_pipeline_cfg(self.detector.cfg.copy())
        transforms[0].type = "mmdet.LoadImageFromNDArray"
        self.det_transform = Compose(transforms)
        if precision != "fp32":
            extract = self.detector.extract_feat

            def mixed_features(inputs):
                with torch.autocast("cuda", dtype=torch.float16):
                    features = extract(inputs)
                return tuple(level.float() for level in features)

            self.detector.extract_feat = mixed_features
        self.pose = init_model(
            os.getenv("POSE_CONFIG", pose_config),
            os.getenv("POSE_WEIGHTS", "/models/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth"),
            device="cuda:0", cfg_options={"model.test_cfg.flip_test": False,
                                         "model.backbone.init_cfg": None})
        self.pose_transform = Compose(self.pose.cfg.test_dataloader.dataset.pipeline)
        self.pose_amp = precision == "fp16"
        if layout in {"det", "both"}:
            use_channels_last(self.detector)
        if layout in {"pose", "both"}:
            use_channels_last(self.pose)

    def predict(self, images, timings=None):
        import torch
        from mmengine.dataset import pseudo_collate

        with torch.no_grad():
            with stage(timings, "det_pipeline"):
                inputs = pseudo_collate([self.det_transform(dict(img=image, img_id=i))
                                         for i, image in enumerate(images)])
            with stage(timings, "det_test_step_including_data_preprocessor"):
                detections = self.detector.test_step(inputs)
            with stage(timings, "select_boxes"):
                boxes = [person_box(d, image) for d, image in zip(detections, images, strict=True)]
            del inputs, detections
            with stage(timings, "pose_pipeline"):
                batch = []
                for image, box in zip(images, boxes):
                    sample = dict(self.pose.dataset_meta)
                    sample.update(img=image, bbox=box[None, :], bbox_score=np.ones(1, dtype=np.float32))
                    batch.append(self.pose_transform(sample))
                inputs = pseudo_collate(batch)
            with stage(timings, "pose_test_step_including_data_preprocessor"):
                with torch.autocast("cuda", enabled=self.pose_amp):
                    poses = self.pose.test_step(inputs)
            with stage(timings, "postprocess"):
                if len(poses) != len(images):
                    raise ValueError("Pose batch size mismatch")
                return [
                    dict(keypoints_2d=coordinates(p.pred_instances, "transformed_keypoints", 2),
                         keypoints_3d=coordinates(p.pred_instances, "keypoints", 3))
                    for p in poses
                ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--limit", type=int, help="Process the first N sorted JPEGs")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch and limit must be positive")
    from backend import decode

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})[:args.limit]
    if not paths:
        parser.error("No JPEG images found")
    core = PoseCore(args.precision)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8") as output:
        for offset in range(0, len(paths), args.batch):
            chunk = paths[offset:offset + args.batch]
            buffers = [p.read_bytes() for p in chunk]
            timings = {} if args.timing else None
            with stage(timings, "decode"):
                images = [decode(b) for b in buffers]
                for path, image in zip(chunk, images):
                    if not isinstance(image, np.ndarray):
                        raise ValueError(f"Invalid JPEG: {path}")
            results = core.predict(images, timings)
            for path, result in zip(chunk, results, strict=True):
                output.write(json.dumps(dict(file=path.name, **result), separators=(",", ":")) + "\n")
            if args.timing:
                print(json.dumps(dict(event="batch", offset=offset, size=len(chunk), ms=timings)), flush=True)


if __name__ == "__main__":
    main()
