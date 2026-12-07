"""Bring tile detections back to the full image and merge objects seen by overlapping tiles.

A box touching an *internal* tile edge (an edge that is not the image border) is marked
'truncated': the object continues in the neighbouring tile. Merging is only done between
detections coming from different tiles (inside a tile, refine_image already decided):
    priority: complete boxes > truncated, then confirmed > SAM3+support > SAM3 only > YOLO added, then score
    a lower-priority box is removed if IoU > iou_thr or IoS (intersection over the smaller box) > ios_thr
    if the kept box is truncated, it grows to the union of both (object larger than the overlap)
"""
from __future__ import annotations

import numpy as np

from .boxes import box_area, pairwise_ioa, pairwise_iou
from .io_yolo import DetSet

FLAG_RANK = {"confirmed": 3, "sam_only_supported": 2, "sam_only": 1, "added_yolo": 0}


def tile_to_full(d: DetSet, t: dict, W: int, H: int, edge_margin_px: float = 4):
    """Shift a tile DetSet to full-image pixels. Returns (DetSet, truncated mask)."""
    x0, y0, tw, th = t["x0"], t["y0"], t["w"], t["h"]
    if not len(d):
        return DetSet(), np.zeros(0, bool)
    b = d.boxes
    tr = np.zeros(len(d), bool)
    if x0 > 0:
        tr |= b[:, 0] <= edge_margin_px
    if x0 + tw < W:
        tr |= b[:, 2] >= tw - edge_margin_px
    if y0 > 0:
        tr |= b[:, 1] <= edge_margin_px
    if y0 + th < H:
        tr |= b[:, 3] >= th - edge_margin_px
    off = np.array([x0, y0, x0, y0], dtype=np.float64)
    polys = [None if p is None else p + [x0, y0] for p in d.polys]
    out = DetSet(b + off, d.scores.copy(), d.classes.copy(), polys, list(d.sources), list(d.flags))
    return out, tr


def merge_tiles(d: DetSet, truncated: np.ndarray, tile_id: np.ndarray, iou_thr: float = 0.5,
                ios_thr: float = 0.7, class_aware: bool = True):
    """Cross-tile merge. Returns (merged DetSet, number of removed duplicates)."""
    n = len(d)
    if n < 2:
        return d, 0
    boxes = d.boxes.copy()
    polys = list(d.polys)
    rank = np.array([FLAG_RANK.get(f.split("|")[0], 1) for f in d.flags])
    order = np.lexsort((-d.scores, -rank, truncated.astype(int)))   # last key = primary
    iou = pairwise_iou(boxes, boxes)
    ioa = pairwise_ioa(boxes, boxes)
    ios = np.maximum(ioa, ioa.T)
    same = tile_id[:, None] == tile_id[None, :]
    dup = ((iou > iou_thr) | (ios > ios_thr)) & ~same
    if class_aware:
        dup &= d.classes[:, None] == d.classes[None, :]
    alive = np.ones(n, bool)
    trunc = truncated.copy()
    for i in order:
        if not alive[i]:
            continue
        for j in np.flatnonzero(dup[i] & alive):
            if j == i:
                continue
            alive[j] = False
            if trunc[i]:   # grow a cut box with the other piece
                boxes[i] = [min(boxes[i, 0], boxes[j, 0]), min(boxes[i, 1], boxes[j, 1]),
                            max(boxes[i, 2], boxes[j, 2]), max(boxes[i, 3], boxes[j, 3])]
                polys[i] = None
                trunc[i] = trunc[j]
    keep = np.flatnonzero(alive)
    flags = [d.flags[i] + ("|truncated" if trunc[i] else "") for i in keep]
    out = DetSet(boxes[keep], d.scores[keep], d.classes[keep], [polys[i] for i in keep],
                 [d.sources[i] for i in keep], flags)
    return out, int(n - len(keep))


def stitch_image(tile_dets: dict, info: dict, iou_thr: float = 0.5, ios_thr: float = 0.7,
                 edge_margin_px: float = 4, class_aware: bool = True,
                 drop_lone_truncated_below: float = 0.0):
    """tile_dets: {tile name: DetSet in tile pixels}; info: manifest entry of one full image.
    Returns (full-image DetSet, stats)."""
    W, H = info["width"], info["height"]
    parts, trs, tids = [], [], []
    for k, t in enumerate(info["tiles"]):
        d = tile_dets.get(t["name"])
        if d is None or not len(d):
            continue
        f, tr = tile_to_full(d, t, W, H, edge_margin_px)
        parts.append(f); trs.append(tr); tids.append(np.full(len(f), k))
    if not parts:
        return DetSet(), dict(tile_boxes=0, duplicates=0, final=0, truncated_left=0)
    allp = DetSet.concat(parts)
    merged, n_dup = merge_tiles(allp, np.concatenate(trs), np.concatenate(tids), iou_thr, ios_thr, class_aware)
    lone = np.array(["truncated" in f for f in merged.flags])
    if drop_lone_truncated_below > 0 and lone.any():
        small = box_area(merged.boxes) < drop_lone_truncated_below * np.median(box_area(merged.boxes))
        merged = merged.subset(~(lone & small))
        lone = np.array(["truncated" in f for f in merged.flags])
    return merged, dict(tile_boxes=len(allp), duplicates=n_dup, final=len(merged),
                        truncated_left=int(lone.sum()))
