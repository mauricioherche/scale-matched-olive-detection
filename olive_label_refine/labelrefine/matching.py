"""One-to-one matching between two sets of boxes."""
from __future__ import annotations

import numpy as np

from .boxes import pairwise_iou

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None


def _masked_iou(a_boxes, b_boxes, a_cls, b_cls, class_aware: bool) -> np.ndarray:
    ious = pairwise_iou(a_boxes, b_boxes)
    if class_aware and ious.size:
        ious = np.where(np.asarray(a_cls)[:, None] == np.asarray(b_cls)[None, :], ious, 0.0)
    return ious


def match_greedy(pred_boxes, pred_scores, pred_cls, ref_boxes, ref_cls,
                 iou_thr: float = 0.5, class_aware: bool = True):
    """COCO-style matching: predictions in descending score each take the best free reference.

    Returns (matched_ref_idx per pred, -1 if FP; IoU per pred).
    """
    n_p = len(pred_boxes)
    m = np.full(n_p, -1, dtype=int)
    best = np.zeros(n_p)
    if n_p == 0 or len(ref_boxes) == 0:
        return m, best
    ious = _masked_iou(pred_boxes, ref_boxes, pred_cls, ref_cls, class_aware)
    used = np.zeros(len(ref_boxes), dtype=bool)
    for i in np.argsort(-np.asarray(pred_scores), kind="stable"):
        cand = np.where(used, -1.0, ious[i])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            m[i], best[i] = j, cand[j]
    return m, best


def match_hungarian(a_boxes, b_boxes, a_cls=None, b_cls=None,
                    iou_thr: float = 0.5, class_aware: bool = True):
    """Globally optimal 1-to-1 matching maximizing total IoU.

    Returns (pairs [(i, j, iou)], unmatched_a idx, unmatched_b idx).
    """
    n_a, n_b = len(a_boxes), len(b_boxes)
    if n_a == 0 or n_b == 0:
        return [], np.arange(n_a), np.arange(n_b)
    a_cls = np.zeros(n_a, int) if a_cls is None else a_cls
    b_cls = np.zeros(n_b, int) if b_cls is None else b_cls
    ious = _masked_iou(a_boxes, b_boxes, a_cls, b_cls, class_aware)
    if linear_sum_assignment is not None:
        r, c = linear_sum_assignment(-ious)
        cand = list(zip(r, c))
    else:  # greedy fallback
        cand, used_a, used_b = [], set(), set()
        for flat in np.argsort(-ious, axis=None):
            i, j = np.unravel_index(flat, ious.shape)
            if i not in used_a and j not in used_b:
                cand.append((i, j)); used_a.add(i); used_b.add(j)
    pairs = [(int(i), int(j), float(ious[i, j])) for i, j in cand if ious[i, j] >= iou_thr]
    ma = {p[0] for p in pairs}
    mb = {p[1] for p in pairs}
    return pairs, np.array([i for i in range(n_a) if i not in ma], int), \
        np.array([j for j in range(n_b) if j not in mb], int)
