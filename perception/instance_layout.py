"""Associate unordered instance masks using calibrated two-view projections."""
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from perception.layout import GRID, GRID_POINTS, bounds, grid_scores, refine
from perception.segmentation_metrics import Prediction, mask_iou
from planning.sequence import dependencies
from planning.structure import Target


@dataclass(frozen=True)
class ViewProposals:
    baseline: Prediction
    fused: Prediction


def combine_views(primary, secondary):
    """Add a complementary detector's masks while preserving the baseline fit."""
    return [ViewProposals(first.baseline, merge_detections(first.fused, second.fused))
            for first, second in zip(primary, secondary, strict=True)]


def recover_with_proposals(cameras, views):
    baseline = [view.baseline.masks[view.baseline.scores >= .25] for view in views]
    try:
        return recover_instances(cameras, baseline)
    except ValueError:
        return recover_proposals(cameras, [view.fused for view in views])


def recover_instances(cameras, masks):
    """Recover a target and continuous poses in first-view detection order.

    Mask indices are local to each view. A common grid hypothesis supplies
    cross-view evidence even when every brick has the same color.
    """
    if len(cameras) != 2 or len({c.name for c in cameras}) != 2:
        raise ValueError("Both calibrated camera views are required")
    if len(masks) != 2 or len(masks[0]) != len(masks[1]) or not 1 <= len(masks[0]) <= 5:
        raise ValueError("Both views must agree on a count of one to five detections")
    observations = []
    for camera, view in zip(cameras, masks, strict=True):
        if view.shape[1:] != (camera.height, camera.width):
            raise ValueError("Instance mask size must match camera calibration")
        boxes = []
        for mask in view:
            rows, cols = np.nonzero(mask)
            if not rows.size:
                raise ValueError("Empty instance mask")
            boxes.append(np.array([cols.min(), rows.min(), cols.max(), rows.max()]))
        observations.append(boxes)

    projected = np.stack([bounds(camera, GRID_POINTS) for camera in cameras], axis=1)
    count = len(masks[0])
    matches = {}
    for i, overhead in enumerate(observations[0]):
        for j, oblique in enumerate(observations[1]):
            observed = np.stack((overhead, oblique))
            scores, ignored = grid_scores(projected, observed)
            first, second = np.argsort(scores)[:2]
            matches[i, j] = (scores[first], scores[second]-scores[first],
                             first, observed, ignored[first])

    # Keep the next-best assignment, including pairs with ambiguous poses,
    # so the acceptance check can reject a nearly tied association.
    assignments = sorted((sum(matches[i, j][0] for i, j in enumerate(order)), order)
                         for order in permutations(range(count)))
    cost, order = assignments[0]
    if len(assignments) > 1 and assignments[1][0] - cost < 2:
        raise ValueError("Ambiguous cross-view assignment")
    estimates = []
    for i, j in enumerate(order):
        score, margin, brick, observed, ignored = matches[i, j]
        if score > 4 or margin < 2:
            raise ValueError("No clear two-view grid match")
        estimates.append(refine(cameras, observed, brick, ignored, i))
    target = Target(tuple(estimate.brick for estimate in estimates))
    dependencies(target)
    return target, tuple(estimates)


def recover_scored(cameras, predictions, *, strong=.25, weak=.10):
    """Ask the second view to corroborate weaker detections.

    Preserve all strong detections after mask deduplication and admit weak
    detections only through a unique, geometrically accepted target.
    """
    sizes, eligible = [], []
    for prediction in predictions:
        candidates = np.flatnonzero(prediction.scores >= weak)
        candidates = candidates[np.argsort(-prediction.scores[candidates], kind="stable")]
        kept = []
        overlaps = mask_iou(prediction.masks[candidates], prediction.masks[candidates])
        for i in range(len(candidates)):
            if not any(overlaps[i, prior] > .75 for prior in kept):
                kept.append(i)
        indices = candidates[kept]
        sizes.append(int(np.count_nonzero(prediction.scores[indices] >= strong)))
        eligible.append(prediction.masks[indices][:5])
    if not max(sizes, default=0):
        raise ValueError("No strong detections to corroborate")
    accepted = []
    for count in range(max(sizes), min(map(len, eligible))+1):
        try:
            accepted.append(recover_instances(cameras, tuple(view[:count] for view in eligible)))
        except ValueError:
            continue
    if len(accepted) != 1:
        raise ValueError("No unique cross-view target with corroborated detections")
    return accepted[0]


def merge_detections(first, second):
    """Merge repeated detections in the same image. Preserve unmatched proposals."""
    overlap = mask_iou(first.masks, second.masks)
    used, masks, scores = set(), [], []
    for i, mask in enumerate(first.masks):
        matches = [j for j, value in enumerate(overlap[i]) if value >= .60 and j not in used]
        score = float(first.scores[i])
        if matches:
            j = max(matches, key=overlap[i].__getitem__)
            used.add(j)
            other = float(second.scores[j])
            if other > score:
                mask = second.masks[j]
            score = max(score, other)
        masks.append(mask)
        scores.append(score)
    for j, mask in enumerate(second.masks):
        if j not in used:
            masks.append(mask)
            scores.append(float(second.scores[j]))
    return Prediction(np.asarray(masks, dtype=bool).reshape((-1, *first.masks.shape[1:])),
                      np.array(scores))


def recover_proposals(cameras, predictions):
    """Search camera-supported grid targets without imposing equal proposal counts."""
    if len(cameras) != 2 or len({camera.name for camera in cameras}) != 2:
        raise ValueError("Both calibrated camera views are required")
    if len(predictions) != 2:
        raise ValueError("Both camera proposal lists are required")
    proposals = []
    for camera, prediction in zip(cameras, predictions, strict=True):
        if (prediction.masks.shape != (len(prediction.scores), camera.height, camera.width)
                or not np.isfinite(prediction.scores).all()):
            raise ValueError("Invalid camera proposals")
        ordered = np.argsort(-prediction.scores, kind="stable")
        chosen = []
        for index in ordered:
            if prediction.scores[index] < .06:
                break
            mask = prediction.masks[index]
            if not mask.any():
                continue
            duplicates = mask_iou(mask[None], prediction.masks[chosen])
            if not np.any(duplicates > .75):
                chosen.append(index)
        proposals.append((prediction.masks[chosen], prediction.scores[chosen]))
    projected = np.stack([bounds(camera, GRID_POINTS) for camera in cameras], axis=1)

    def box(mask):
        y, x = np.nonzero(mask)
        return np.array([x.min(), y.min(), x.max(), y.max()])

    boxes = [[box(mask) for mask in masks] for masks, _ in proposals]
    edges = []
    for i, left in enumerate(boxes[0]):
        choices = []
        for j, right in enumerate(boxes[1]):
            confidence = min(proposals[0][1][i], proposals[1][1][j])
            if max(proposals[0][1][i], proposals[1][1][j]) < .25:
                continue
            observed = np.stack((left, right))
            scores, ignored = grid_scores(projected, observed)
            best = float(scores.min())
            for k in np.flatnonzero((scores <= 5.) & (scores <= best+2.)):
                choices.append((j, int(k), float(scores[k]+2*(1-confidence)),
                                observed, ignored[k]))
        if choices:
            edges.append((i, choices))

    def explains_view(view, indices):
        masks, scores = proposals[view]
        covered = np.any(masks[list(indices)], axis=0)
        return all(i in indices or score < .25 or np.count_nonzero(mask & covered) >= .50*mask.sum()
                   for i, (mask, score) in enumerate(zip(masks, scores, strict=True)))

    accepted = {}
    visited = 0

    def search(i, matches, right_used, grid_used, cost):
        nonlocal visited
        visited += 1
        if visited > 5000:
            raise ValueError("Cross-view proposal search is ambiguous")
        if i == len(edges):
            if not matches or not explains_view(0, [m[0] for m in matches]) or not explains_view(1, right_used):
                return
            try:
                target = Target(tuple(GRID[k] for k in grid_used))
                dependencies(target)
            except ValueError:
                return
            # Prefer evidence from distinct views over an unexplained weak proposal.
            score = cost + 6*(5-len(matches))
            if target not in accepted or score < accepted[target][0]:
                accepted[target] = (score, matches)
            return
        search(i+1, matches, right_used, grid_used, cost)
        if len(matches) == 5:
            return
        left, choices = edges[i]
        for j, k, error, observed, ignored in choices:
            if j not in right_used and k not in grid_used:
                search(i+1, (*matches, (left, k, observed, ignored)),
                       right_used | {j}, grid_used | {k}, cost+error)

    search(0, (), set(), set(), 0.)
    ranked = sorted(accepted, key=lambda target: accepted[target][0])
    if not ranked or (len(ranked) > 1 and accepted[ranked[1]][0]-accepted[ranked[0]][0] < 2):
        raise ValueError("No unambiguous layout explains the camera proposals")
    target = ranked[0]
    estimates = tuple(refine(cameras, observed, k, ignored, i)
                      for i, k, observed, ignored in accepted[target][1])
    return target, estimates


def recover_three_views(cameras, views):
    """Require both alternate pairs to agree when the original pair has no answer."""
    if len(cameras) != 3 or len(views) != 3 or len({camera.name for camera in cameras}) != 3:
        raise ValueError("Three distinct calibrated views are required")
    accepted = {}
    for a, b in combinations(range(3), 2):
        try:
            target, estimates = recover_with_proposals((cameras[a], cameras[b]), (views[a], views[b]))
        except ValueError:
            continue
        accepted[a, b] = (target, estimates)
    if len({target for target, _ in accepted.values()}) != 1:
        raise ValueError("No unique layout supported across the three camera pairs")
    if (0, 1) in accepted:
        return accepted[0, 1]
    if len(accepted) == 2:
        return accepted[0, 2]
    raise ValueError("The opposite camera did not corroborate a layout from both original views")
