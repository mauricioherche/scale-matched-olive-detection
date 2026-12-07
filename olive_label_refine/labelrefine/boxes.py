"""Box geometry and suppression/fusion algorithms. Boxes are xyxy in pixels."""
from __future__ import annotations

import numpy as np


def as_boxes(b) -> np.ndarray:
    return np.asarray(b, dtype=np.float64).reshape(-1, 4)


def box_area(b) -> np.ndarray:
    b = as_boxes(b)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    return wh[..., 0] * wh[..., 1]


def pairwise_iou(a, b) -> np.ndarray:
    a, b = as_boxes(a), as_boxes(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = _intersection(a, b)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def pairwise_ioa(a, b) -> np.ndarray:
    """Intersection over area of `a`: fraction of each box in `a` lying inside each box in `b`."""
    a, b = as_boxes(a), as_boxes(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = _intersection(a, b)
    area = box_area(a)[:, None]
    return np.divide(inter, area, out=np.zeros_like(inter), where=area > 0)


def _class_offset(boxes: np.ndarray, classes) -> np.ndarray:
    """Shift boxes of different classes apart so one NMS pass is class-aware."""
    if classes is None or len(boxes) == 0:
        return boxes
    off = (np.asarray(classes, dtype=np.float64) * (boxes.max() + 1.0))[:, None]
    return boxes + off


def nms(boxes, scores, iou_thr: float = 0.5, classes=None) -> np.ndarray:
    """Hard NMS. Returns kept indices sorted by descending score."""
    boxes = _class_offset(as_boxes(boxes), classes)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = pairwise_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.asarray(keep, dtype=int)


def soft_nms(boxes, scores, sigma: float = 0.5, iou_thr: float = 0.3,
             score_thr: float = 0.001, method: str = "gaussian", classes=None):
    """Soft-NMS (Bodla et al. 2017). Returns (kept indices, rescored scores for those indices)."""
    boxes = _class_offset(as_boxes(boxes), classes)
    scores = np.asarray(scores, dtype=np.float64).copy()
    idx = np.arange(len(scores))
    keep, kept_scores = [], []
    while idx.size:
        m = np.argmax(scores[idx])
        i = idx[m]
        keep.append(i)
        kept_scores.append(scores[i])
        idx = np.delete(idx, m)
        if not idx.size:
            break
        ious = pairwise_iou(boxes[i:i + 1], boxes[idx])[0]
        if method == "linear":
            decay = np.where(ious > iou_thr, 1.0 - ious, 1.0)
        else:
            decay = np.exp(-(ious ** 2) / sigma)
        scores[idx] *= decay
        idx = idx[scores[idx] >= score_thr]
    return np.asarray(keep, dtype=int), np.asarray(kept_scores)


def weighted_boxes_fusion(boxes_list, scores_list, labels_list, weights=None,
                          iou_thr: float = 0.55, skip_box_thr: float = 0.0,
                          conf_type: str = "avg"):
    """Weighted Boxes Fusion (Solovyev et al. 2021) for N sources.

    Returns dict with boxes, scores, labels, n_members (boxes per cluster) and
    sources (bit mask of contributing sources, for support counting).
    """
    n_src = len(boxes_list)
    weights = np.ones(n_src) if weights is None else np.asarray(weights, dtype=np.float64)
    entries = []  # label, weighted score, raw score, x1, y1, x2, y2, source
    for s in range(n_src):
        b = as_boxes(boxes_list[s])
        sc = np.asarray(scores_list[s], dtype=np.float64).reshape(-1)
        lb = np.asarray(labels_list[s]).reshape(-1)
        for k in range(len(b)):
            if sc[k] < skip_box_thr:
                continue
            entries.append((int(lb[k]), sc[k] * weights[s], sc[k], *b[k], s))

    out_b, out_s, out_l, out_n, out_src = [], [], [], [], []
    if not entries:
        return dict(boxes=np.zeros((0, 4)), scores=np.zeros(0), labels=np.zeros(0, int),
                    n_members=np.zeros(0, int), sources=np.zeros(0, int))
    ent = np.asarray(entries, dtype=np.float64)
    for lab in np.unique(ent[:, 0]):
        e = ent[ent[:, 0] == lab]
        e = e[np.argsort(-e[:, 1], kind="stable")]
        clusters: list[list[int]] = []
        fused = np.zeros((0, 4))
        for k in range(len(e)):
            j = -1
            if len(fused):
                ious = pairwise_iou(e[k, 3:7], fused)[0]
                jj = int(np.argmax(ious))
                if ious[jj] > iou_thr:
                    j = jj
            if j < 0:
                clusters.append([k])
                fused = np.vstack([fused, e[k, 3:7]])
            else:
                clusters[j].append(k)
                c = e[clusters[j]]
                w = c[:, 1:2]
                fused[j] = (c[:, 3:7] * w).sum(0) / max(w.sum(), 1e-12)
        for j, members in enumerate(clusters):
            c = e[members]
            n_models_in = len(np.unique(c[:, 7]))
            if conf_type == "max":
                conf = c[:, 2].max()
            else:
                conf = c[:, 1].sum() / len(c)
            conf = conf * min(weights.sum(), weights[np.unique(c[:, 7]).astype(int)].sum()) / weights.sum()
            out_b.append(fused[j])
            out_s.append(conf)
            out_l.append(int(lab))
            out_n.append(n_models_in)
            out_src.append(int(sum(1 << int(s) for s in np.unique(c[:, 7]))))
    return dict(boxes=np.asarray(out_b), scores=np.asarray(out_s), labels=np.asarray(out_l, int),
                n_members=np.asarray(out_n, int), sources=np.asarray(out_src, int))
