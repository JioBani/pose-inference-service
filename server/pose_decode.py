import traceback

import numpy as np


def batch_decode(original):
    def decode(outputs):
        import torch

        # One transfer for x/y/z. Keep the reference CPU decoder and its tie rules.
        widths = [axis.shape[-1] for axis in outputs]
        packed = torch.cat(outputs, dim=-1).detach().cpu()
        return original(packed.split(widths, dim=-1))

    return decode


def fast_pose_decode(codec):
    import torch
    from mmengine.structures import InstanceData

    if type(codec).__name__ != "SimCC3DLabel" or codec.use_dark:
        raise ValueError("POSE_DECODE_FAST requires SimCC3DLabel without DARK refinement")

    def decode(outputs):
        x, y, z = outputs
        x_peak, x_bin = x.max(dim=-1)
        y_peak, y_bin = y.max(dim=-1)
        # The reference confidence uses only x and y, and chooses x on ties.
        scores = torch.where(x_peak > y_peak, y_peak, x_peak)
        bins = torch.stack((x_bin, y_bin, z.argmax(dim=-1)), dim=-1).float()
        simcc = bins.masked_fill((scores <= 0).unsqueeze(-1), -1) / codec.simcc_split_ratio
        depth = (simcc[..., 2] / (codec.input_size[-1] / 2) - 1) * codec.z_range
        rows = (
            torch.cat((simcc, depth.unsqueeze(-1), scores.unsqueeze(-1)), dim=-1)
            .detach()
            .cpu()
            .numpy()
        )
        results = []
        for row in rows:
            sample = row[None]
            keypoints = sample[..., :3].copy()
            keypoints[..., 2] = sample[..., 3]
            results.append(
                InstanceData(
                    keypoints=keypoints,
                    keypoints_simcc=sample[..., :3],
                    keypoint_scores=sample[..., 4],
                )
            )
        return results

    return decode


def coordinates(instance, field, dimensions):
    points = np.asarray(getattr(instance, field))
    if points.shape == (1, 133, dimensions):
        points = points[0]
    if points.shape != (133, dimensions):
        raise ValueError(f"Invalid coordinates in {field}")
    if not np.isfinite(points).all():
        raise InvalidPrediction(f"Nonfinite coordinates in {field}")
    return points.tolist()


class InvalidPrediction(ValueError):
    """A single image has no usable coordinates."""


class ModelError(RuntimeError):
    """A model result violates its output contract."""

    input_pixels = 0


class DeviceError(RuntimeError):
    """A device failed while serving a group of images."""


def device_error(exc: Exception) -> bool:
    return any(
        tag in str(exc).lower() for tag in ("cuda", "cudnn", "cublas", "cusolver", "device-side")
    )


class SingleImageOOM(DeviceError):
    """One image still exhausted device memory when inferred alone."""


def error_location(exc: Exception) -> str:
    # Keep the diagnostic without retaining CUDA tensors through traceback frames.
    frame = traceback.extract_tb(exc.__traceback__, limit=-1)[0]
    return f"{type(exc).__name__} at {frame.filename}:{frame.lineno} {frame.name}: {str(exc)[:160]}"


def pose_row(pose):
    try:
        return dict(
            keypoints_2d=coordinates(pose.pred_instances, "transformed_keypoints", 2),
            keypoints_3d=coordinates(pose.pred_instances, "keypoints", 3),
        )
    except InvalidPrediction as exc:
        return exc
    except (AttributeError, ValueError, TypeError) as exc:
        return ModelError(error_location(exc))
