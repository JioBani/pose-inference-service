import numpy as np


def check_finite(levels):
    import torch

    if not torch.stack([level.isfinite().all() for level in levels]).all().item():
        raise FloatingPointError("nonfinite model output")


def feature_precision(extract, half, guarded):
    import torch

    def forward(inputs):
        if not half():
            return extract(inputs)
        check = guarded()
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=not check):
            features = extract(inputs)
        levels = tuple(level.float() for level in features)
        if check:
            check_finite(levels)
        return levels

    return forward


def person_box(prediction, image):
    return selected_box(prediction.pred_instances, image.shape[:2])


def selected_box(instances, shape):
    people = instances.cpu().numpy()
    candidates = np.flatnonzero((people.labels == 0) & (people.scores >= 0.3))
    if candidates.size:
        best = candidates[people.scores[candidates].argmax()]
        return np.asarray(people.bboxes[best], dtype=np.float32)
    height, width = shape
    return np.array([0, 0, width, height], dtype=np.float32)


def batch_boxes(predictions, images):
    import torch

    rows = []
    for prediction, image in zip(predictions, images, strict=True):
        instances = prediction.pred_instances
        h, w = image.shape[:2]
        fallback = instances.bboxes.new_tensor([0, 0, w, h])
        if instances.scores.numel():
            valid = (instances.labels == 0) & (instances.scores >= 0.3)
            index = instances.scores.masked_fill(~valid, -torch.inf).argmax().reshape(1)
            best = instances.bboxes.index_select(0, index)[0]
            fallback = torch.where(valid.any(), best, fallback)
        rows.append(fallback)
    return torch.stack(rows).float().cpu().numpy()


def cpu_detector_postprocess(original):
    def predict(scores, boxes, **kwargs):
        import torch

        # RTMDet-x emits two tuples of FP32 feature levels. Move them at one
        # boundary, then run the reference filtering and class-wise NMS on CPU.
        levels = (*scores, *boxes)
        widths = [v.numel() for v in levels]
        flat = torch.cat([v.flatten() for v in levels]).detach().cpu()
        restored = [v.view(ref.shape) for v, ref in zip(flat.split(widths), levels, strict=True)]
        return original(tuple(restored[: len(scores)]), tuple(restored[len(scores) :]), **kwargs)

    return predict


def fast_detector(head, compare, audit):
    """Return the service's best-person selection, retaining reference fallback."""
    import torch
    from mmengine.structures import InstanceData

    original = head.predict_by_feat

    def predict(scores, distances, *, batch_img_metas, rescale):
        cfg = head.test_cfg
        shapes = [tuple(meta["img_shape"][:2]) for meta in batch_img_metas]
        if (
            not rescale
            or len(set(shapes)) != 1
            or not head.use_sigmoid_cls
            or cfg.nms.type != "nms"
            or cfg.nms.get("class_agnostic", False)
        ):
            raise ValueError(
                "DET_FASTPATH requires the reference class-wise RTMDet inference config"
            )
        batch = len(batch_img_metas)
        all_scores = torch.cat([level.flatten(2) for level in scores], dim=2).sigmoid()
        persons = all_scores[:, 0]
        best, index = persons.max(dim=1)
        # Counting all classes/levels before NMS is conservative for both caps.
        # Count ties too, so a sort implementation's tie order cannot matter.
        rank_bound = (all_scores >= best[:, None, None]).sum(dim=(1, 2))
        safe = ((persons == best[:, None]).sum(1) == 1) & (rank_bound <= cfg.max_per_img)
        safe &= (rank_bound <= cfg.nms_pre) & (best > cfg.score_thr)
        priors = head.prior_generator.grid_priors(
            [s.shape[-2:] for s in scores], dtype=scores[0].dtype, device=scores[0].device
        )
        anchors = torch.cat(priors).index_select(0, index)
        levels = torch.cat([v.flatten(2) for v in distances], dim=2)
        offsets = levels.gather(2, index[:, None, None].expand(-1, 4, 1)).squeeze(2)
        boxes = head.bbox_coder.decode(anchors, offsets, max_shape=shapes[0])
        inv_scale = [[1 / s for s in m["scale_factor"]] * 2 for m in batch_img_metas]
        boxes = boxes * boxes.new_tensor(inv_scale)
        safe &= (boxes[:, 2:] - boxes[:, :2] > cfg.min_bbox_size).all(1) & boxes.isfinite().all(1)
        absent = best < 0.3
        # One D2H transfer carries coordinates, class-0 score and both decisions.
        rows = (
            torch.cat([boxes, best[:, None], (safe | absent)[:, None], absent[:, None]], 1)
            .detach()
            .cpu()
        )
        fallback = [i for i in range(batch) if not rows[i, 5]]
        check = list(range(batch)) if compare else fallback
        reference = {}
        if check:
            indices = torch.tensor(check, device=scores[0].device)
            selected = original(
                tuple(s.index_select(0, indices) for s in scores),
                tuple(d.index_select(0, indices) for d in distances),
                batch_img_metas=[batch_img_metas[i] for i in check],
                rescale=True,
            )
            reference = dict(zip(check, selected, strict=True))
        predictions = []
        audit.clear()
        for i, row in enumerate(rows):
            if i in fallback:
                result = reference[i]
            else:
                n = 0 if row[6] else 1
                result = InstanceData(
                    bboxes=row[:4].reshape(1, 4)[:n],
                    scores=row[4:5][:n],
                    labels=torch.zeros(n, dtype=torch.long),
                )
            record = dict(fallback=i in fallback)
            if compare:
                shape = batch_img_metas[i]["ori_shape"][:2]
                candidate, ref = (selected_box(x, shape) for x in (result, reference[i]))
                if not (np.isfinite(candidate).all() and np.isfinite(ref).all()):
                    raise ValueError("non-finite fastpath comparison")
                record.update(
                    box=candidate.tolist(),
                    reference=ref.tolist(),
                    max_abs_px=float(np.max(np.abs(candidate - ref))),
                )
            audit.append(record)
            predictions.append(result)
        return predictions

    return predict
