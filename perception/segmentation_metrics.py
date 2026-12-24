"""Compare class-agnostic brick masks with one-to-one instance matching."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prediction:
    masks: np.ndarray
    scores: np.ndarray


def instance_masks(ids):
    return ids[None] == np.unique(ids[ids > 0])[:, None, None]


def mask_iou(predicted, truth):
    shape = len(predicted), len(truth)
    if not all(shape):
        return np.zeros(shape)
    a = predicted.reshape(len(predicted), -1).astype(np.float32)
    b = truth.reshape(len(truth), -1).astype(np.float32)
    intersection = a @ b.T
    union = a.sum(axis=1)[:, None] + b.sum(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def summarize(pairs, *, confidence=.25):
    """Mask AP over IoU .50:.05:.95 and counts at an explicit score cutoff."""
    matrices = [mask_iou(prediction.masks, truth) for prediction, truth in pairs]
    total = sum(matrix.shape[1] for matrix in matrices)
    ranked = sorted(((float(score), image, i)
                     for image, (prediction, _) in enumerate(pairs)
                     for i, score in enumerate(prediction.scores)),
                    key=lambda entry: -entry[0])
    precisions = []
    for threshold in np.linspace(.5, .95, 10):
        used = [set() for _ in pairs]
        hits = []
        for _, image, i in ranked:
            row = matrices[image][i]
            candidates = [j for j, iou in enumerate(row)
                          if iou >= threshold and j not in used[image]]
            if candidates:
                used[image].add(max(candidates, key=row.__getitem__))
            hits.append(bool(candidates))
        hits = np.asarray(hits, dtype=int)
        tp = np.cumsum(hits)
        recall = tp / max(total, 1)
        precision = tp / np.arange(1, len(tp)+1)
        precisions.append(float(np.mean([
            precision[recall >= level].max(initial=0) for level in np.linspace(0, 1, 101)
        ])))
        if threshold == .5:
            kept = sum(score >= confidence for score, _, _ in ranked)
            matched = int(hits[:kept].sum())
            false_positive = kept - matched
            missed = total - matched
    return dict(images=len(pairs), instances=total, mask_ap50=precisions[0],
                mask_ap=float(np.mean(precisions)), matched=matched,
                false_positive=false_positive, missed=missed)
