"""Rule-based clean-up filters. Each returns a boolean keep-mask and a reason per dropped box,
so the caller can log why something disappeared."""
from __future__ import annotations

import numpy as np

from .boxes import box_area, pairwise_ioa
from .io_yolo import DetSet


def size_filter(d: DetSet, img_w: int, img_h: int, min_side_px: float = 3,
                min_area_px: float = 16, max_area_frac: float = 0.25,
                max_aspect: float = 4.0):
    """Drop tiny boxes, boxes covering a large part of the tile, and very elongated boxes."""
    keep = np.ones(len(d), bool)
    reasons = [""] * len(d)
    if not len(d):
        return keep, reasons
    w = d.boxes[:, 2] - d.boxes[:, 0]
    h = d.boxes[:, 3] - d.boxes[:, 1]
    area = w * h
    aspect = np.maximum(w, h) / np.maximum(np.minimum(w, h), 1e-6)
    tests = [
        (np.minimum(w, h) < min_side_px, "min_side"),
        (area < min_area_px, "min_area"),
        (area > max_area_frac * img_w * img_h, "max_area"),
        (aspect > max_aspect, "aspect"),
    ]
    for bad, name in tests:
        for i in np.flatnonzero(bad & keep):
            reasons[i] = name
        keep &= ~bad
    return keep, reasons


def border_sliver_filter(d: DetSet, img_w: int, img_h: int, margin_px: float = 2,
                         min_side_px: float = 6):
    """Drop thin boxes touching the tile border (objects cut by tiling that are mostly outside)."""
    keep = np.ones(len(d), bool)
    reasons = [""] * len(d)
    if not len(d):
        return keep, reasons
    b = d.boxes
    touch = (b[:, 0] <= margin_px) | (b[:, 1] <= margin_px) | \
            (b[:, 2] >= img_w - margin_px) | (b[:, 3] >= img_h - margin_px)
    thin = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) < min_side_px
    bad = touch & thin
    for i in np.flatnonzero(bad):
        reasons[i] = "border_sliver"
    return ~bad, reasons


def _count_children(parents: DetSet, children: DetSet, contain_thr, max_area_ratio,
                    class_aware, same_set: bool) -> np.ndarray:
    if not len(parents) or not len(children):
        return np.zeros(len(parents), int)
    ioa = pairwise_ioa(children.boxes, parents.boxes)     # [child, parent]
    if same_set:
        np.fill_diagonal(ioa, 0)
    ratio = box_area(children.boxes)[:, None] / np.maximum(box_area(parents.boxes)[None, :], 1e-9)
    inside = (ioa >= contain_thr) & (ratio <= max_area_ratio)
    if class_aware:
        inside &= children.classes[:, None] == parents.classes[None, :]
    return inside.sum(0)


def cluster_box_filter(d: DetSet, contain_thr: float = 0.85, min_children: int = 2,
                       class_aware: bool = True, max_area_ratio: float = 0.6,
                       extra_children: DetSet | None = None):
    """Drop 'group' boxes: a box that contains >= min_children clearly smaller boxes.
    Typical SAM3 failure on fruit: one mask around a bunch plus masks for each fruit.
    extra_children: boxes from the other source also count as children (a SAM3 group box
    is detected even when SAM3 itself segmented only one fruit inside it)."""
    keep = np.ones(len(d), bool)
    reasons = [""] * len(d)
    if not len(d):
        return keep, reasons
    n_children = _count_children(d, d, contain_thr, max_area_ratio, class_aware, True)
    if extra_children is not None and len(extra_children):
        # children of both sources may be the same object: count the max, plus extra-only ones
        n_extra = _count_children(d, extra_children, contain_thr, max_area_ratio, class_aware, False)
        n_children = np.maximum(n_children, n_extra)
    for i in np.flatnonzero(n_children >= min_children):
        keep[i] = False
        reasons[i] = f"cluster_box({n_children[i]})"
    return keep, reasons


def nested_box_filter(d: DetSet, contain_thr: float = 0.9, max_area_ratio: float = 0.6,
                      class_aware: bool = True, min_area_ratio: float = 0.15):
    """Drop a box almost fully inside a larger box of the same class when it is a plausible
    partial mask of that object (area between min_area_ratio and max_area_ratio of it).
    Much smaller boxes are separate objects inside a group box and are NOT removed here."""
    keep = np.ones(len(d), bool)
    reasons = [""] * len(d)
    if len(d) < 2:
        return keep, reasons
    ioa = pairwise_ioa(d.boxes, d.boxes)
    np.fill_diagonal(ioa, 0)
    area = box_area(d.boxes)
    ratio = area[:, None] / np.maximum(area[None, :], 1e-9)
    nested = (ioa >= contain_thr) & (ratio <= max_area_ratio) & (ratio >= min_area_ratio)
    if class_aware:
        nested &= d.classes[:, None] == d.classes[None, :]
    for i in np.flatnonzero(nested.any(1)):
        keep[i] = False
        reasons[i] = "nested"
    return keep, reasons


def size_outlier_mask(areas: np.ndarray, ref_median: float, hi: float = 8.0, lo: float = 8.0):
    """True for boxes whose area is > hi x or < 1/lo x the dataset median (flag, do not drop blindly)."""
    if ref_median <= 0 or not len(areas):
        return np.zeros(len(areas), bool)
    return (areas > hi * ref_median) | (areas < ref_median / lo)


def apply(d: DetSet, keep: np.ndarray, reasons: list, dropped_log: list, stage: str) -> DetSet:
    """Keep the selected detections and append dropped ones to dropped_log."""
    for i in np.flatnonzero(~keep):
        dropped_log.append(dict(stage=stage, reason=reasons[i], source=d.sources[i],
                                box=d.boxes[i].round(1).tolist(), score=float(d.scores[i]),
                                cls=int(d.classes[i])))
    return d.subset(keep)
