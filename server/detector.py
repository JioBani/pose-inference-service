import numpy as np


def person_box(prediction, image):
    return selected_box(prediction.pred_instances, image.shape[:2])


def selected_box(instances, shape):
    return selected_detail(instances, shape)[0]


def selected_detail(instances, shape):
    people = instances.cpu().numpy()
    candidates = np.flatnonzero((people.labels == 0) & (people.scores >= 0.3))
    if candidates.size:
        best = candidates[people.scores[candidates].argmax()]
        return np.asarray(people.bboxes[best], dtype=np.float32), float(people.scores[best])
    height, width = shape
    return np.array([0, 0, width, height], dtype=np.float32), None


def person_score_gap(instances):
    """Top two eligible persons from the original class-wise NMS output."""
    people = instances.cpu().numpy()
    scores = people.scores[(people.labels == 0) & (people.scores >= 0.3)]
    if len(scores) < 2:
        return None
    second, first = np.partition(scores, len(scores) - 2)[-2:]
    return float(first) - float(second)


def fast_detector(head):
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
        reference = {}
        if fallback:
            indices = torch.tensor(fallback, device=scores[0].device)
            selected = original(
                tuple(s.index_select(0, indices) for s in scores),
                tuple(d.index_select(0, indices) for d in distances),
                batch_img_metas=[batch_img_metas[i] for i in fallback],
                rescale=True,
            )
            reference = dict(zip(fallback, selected, strict=True))
        predictions = []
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
            predictions.append(result)
        return predictions

    return predict
