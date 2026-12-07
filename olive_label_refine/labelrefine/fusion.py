"""Per-image refinement: combine SAM3 pseudo-labels with YOLO predictions.

Decision rules
    1. Clean each source (size/border/cluster/nested filters, self-NMS).
    2. Match SAM3 <-> YOLO one-to-one (Hungarian on IoU).
       matched     -> confirmed object, geometry from SAM3, YOLO or WBF of both
       SAM3 only   -> kept / kept if weakly supported by YOLO / dropped (policy)
       YOLO only   -> added if confident and not overlapping an existing box
    3. Final NMS (priority: confirmed > SAM3-only > YOLO-added) and filters again.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import filters as F
from .boxes import box_area, nms, pairwise_ioa, pairwise_iou, soft_nms
from .config import RefineConfig
from .io_yolo import DetSet
from .matching import match_hungarian

STAT_KEYS = ["sam_in", "sam_clean", "yolo_in", "yolo_clean", "yolo_hc", "matched",
             "sam_only", "sam_only_supported", "sam_only_dropped", "added_yolo",
             "yolo_hc_blocked", "yolo_hc_not_added", "size_outliers", "filtered", "final"]


def _geom_filters(d: DetSet, w, h, cfg: RefineConfig, dropped, tag) -> DetSet:
    k, r = F.size_filter(d, w, h, cfg.min_side_px, cfg.min_area_px, cfg.max_area_frac, cfg.max_aspect)
    d = F.apply(d, k, r, dropped, f"{tag}:size")
    if cfg.use_border_filter:
        k, r = F.border_sliver_filter(d, w, h, cfg.border_margin_px, cfg.border_min_side_px)
        d = F.apply(d, k, r, dropped, f"{tag}:border")
    return d


def _structure_filters(d: DetSet, cfg: RefineConfig, dropped, tag, other: DetSet | None = None) -> DetSet:
    if cfg.use_cluster_filter:
        k, r = F.cluster_box_filter(d, cfg.cluster_contain_thr, cfg.cluster_min_children, cfg.class_aware,
                                    cfg.cluster_max_area_ratio, extra_children=other)
        d = F.apply(d, k, r, dropped, f"{tag}:cluster")
    if cfg.use_nested_filter:
        k, r = F.nested_box_filter(d, cfg.nested_contain_thr, cfg.nested_max_area_ratio, cfg.class_aware,
                                   cfg.nested_min_area_ratio)
        d = F.apply(d, k, r, dropped, f"{tag}:nested")
    return d


def _suppress(d: DetSet, method: str, iou_thr: float, cfg: RefineConfig, dropped, tag,
              priority=None) -> DetSet:
    if method == "none" or len(d) < 2:
        return d
    cls = d.classes if cfg.class_aware else None
    pr = d.scores if priority is None else priority
    if method == "soft_nms":
        keep, new_scores = soft_nms(d.boxes, pr, sigma=cfg.soft_nms_sigma,
                                    score_thr=cfg.yolo_min_conf, classes=cls)
        mask = np.zeros(len(d), bool); mask[keep] = True
        out = F.apply(d, mask, ["soft_nms"] * len(d), dropped, tag)
        # soft-NMS rescoring: keep the decayed confidence
        order = np.argsort(keep)
        out.scores = np.asarray(new_scores)[order]
        return out
    keep = nms(d.boxes, pr, iou_thr, cls)
    mask = np.zeros(len(d), bool); mask[keep] = True
    return F.apply(d, mask, ["nms"] * len(d), dropped, tag)


def refine_image(sam: DetSet, yolo: DetSet, img_w: int, img_h: int, cfg: RefineConfig,
                 ref_median_area: float | None = None):
    """Returns (refined DetSet with flags, stats dict, list of dropped boxes)."""
    st = Counter({k: 0 for k in STAT_KEYS})
    st.update(sam_in=len(sam), yolo_in=len(yolo))
    dropped: list[dict] = []

    # ---------------- 1. clean SAM3
    if cfg.sam_min_score > 0 and len(sam):
        sam = F.apply(sam, sam.scores >= cfg.sam_min_score, ["sam_score"] * len(sam), dropped, "sam:score")
    sam = _geom_filters(sam, img_w, img_h, cfg, dropped, "sam")
    sam = _suppress(sam, "nms", cfg.sam_nms_iou, cfg, dropped, "sam:self_nms")

    # ---------------- 1b. clean YOLO
    yolo = yolo.subset(yolo.scores >= cfg.yolo_min_conf)
    yolo = _suppress(yolo, cfg.yolo_suppression, cfg.yolo_nms_iou, cfg, dropped, "yolo:suppress")
    yolo = _geom_filters(yolo, img_w, img_h, cfg, dropped, "yolo")

    # group / partial boxes, using the other source as extra evidence of the objects inside
    sam_raw = sam
    sam = _structure_filters(sam, cfg, dropped, "sam", other=yolo.subset(yolo.scores >= cfg.support_conf))
    yolo = _structure_filters(yolo, cfg, dropped, "yolo", other=sam_raw)
    st["sam_clean"] = len(sam)
    st["yolo_clean"] = len(yolo)
    st["yolo_hc"] = int((yolo.scores >= cfg.add_conf).sum())

    # ---------------- 2. match
    pairs, sam_only, yolo_only = match_hungarian(sam.boxes, yolo.boxes, sam.classes, yolo.classes,
                                                 cfg.match_iou, cfg.class_aware)
    boxes, scores, classes, polys, sources, flags, prio = [], [], [], [], [], [], []

    def add(b, s, c, p, src, flag, pr):
        boxes.append(b); scores.append(s); classes.append(c); polys.append(p)
        sources.append(src); flags.append(flag); prio.append(pr)

    match_ious = []
    for i, j, iou in pairs:
        match_ious.append(iou)
        conf = float(yolo.scores[j])
        if cfg.geometry == "yolo":
            b, poly = yolo.boxes[j], None
        elif cfg.geometry == "wbf":
            ws, wy = cfg.sam_weight * sam.scores[i], cfg.yolo_weight * conf
            b = (sam.boxes[i] * ws + yolo.boxes[j] * wy) / max(ws + wy, 1e-9)
            poly = sam.polys[i]
        else:
            b, poly = sam.boxes[i], sam.polys[i]
        c = sam.classes[i] if cfg.class_source == "sam" else yolo.classes[j]
        add(b, conf, c, poly, "fused", "confirmed", 2.0 + conf)
    st["matched"] = len(pairs)

    # SAM3-only
    weak = yolo.subset(yolo.scores >= cfg.support_conf)
    sup_iou = pairwise_iou(sam.boxes[sam_only], weak.boxes) if len(sam_only) else np.zeros((0, 0))
    if cfg.class_aware and sup_iou.size:
        sup_iou = np.where(sam.classes[sam_only][:, None] == weak.classes[None, :], sup_iou, 0)
    for n, i in enumerate(sam_only):
        hit = sup_iou[n] >= cfg.support_iou if sup_iou.size else np.zeros(0, bool)
        supported = bool(hit.any())
        sup_conf = float(weak.scores[hit].max()) if supported else 0.0
        if cfg.sam_only_policy == "drop" or (cfg.sam_only_policy == "supported" and not supported):
            dropped.append(dict(stage="sam_only", reason="no_yolo_support" if not supported else "policy_drop",
                                source="sam", box=sam.boxes[i].round(1).tolist(),
                                score=float(sam.scores[i]), cls=int(sam.classes[i])))
            st["sam_only_dropped"] += 1
            continue
        flag = "sam_only_supported" if supported else "sam_only"
        st[flag] += 1
        add(sam.boxes[i], float(sam.scores[i]), sam.classes[i], sam.polys[i], "sam", flag,
            1.0 + sup_conf)

    # YOLO-only -> objects missed by SAM3
    existing = np.asarray(boxes).reshape(-1, 4) if boxes else np.zeros((0, 4))
    ex_cls = np.asarray(classes, int)
    for j in yolo_only[np.argsort(-yolo.scores[yolo_only])] if len(yolo_only) else []:
        conf = float(yolo.scores[j])
        if conf < cfg.add_conf:
            continue
        if not cfg.add_yolo:
            st["yolo_hc_not_added"] += 1
            continue
        b = yolo.boxes[j:j + 1]
        ref_b = existing if not cfg.class_aware else existing[ex_cls == yolo.classes[j]]
        if len(ref_b):
            if pairwise_iou(b, ref_b).max() > cfg.add_max_iou or pairwise_ioa(b, ref_b).max() > cfg.add_max_ioa:
                st["yolo_hc_blocked"] += 1
                continue
        add(b[0], conf, yolo.classes[j], None, "yolo", "added_yolo", conf)
        existing = np.vstack([existing, b]); ex_cls = np.append(ex_cls, yolo.classes[j])
        st["added_yolo"] += 1

    out = DetSet(np.asarray(boxes).reshape(-1, 4), scores, classes, polys, sources, flags)
    prio = np.asarray(prio, dtype=float)

    # ---------------- 3. final de-dup + structure filters across sources
    if cfg.final_suppression == "nms" and len(out) > 1:
        keep = nms(out.boxes, prio, cfg.final_iou, out.classes if cfg.class_aware else None)
        mask = np.zeros(len(out), bool); mask[keep] = True
        out = F.apply(out, mask, ["final_nms"] * len(out), dropped, "final:nms")
    out = _structure_filters(out, cfg, dropped, "final", other=weak)

    # size outliers relative to the dataset (flag, optionally drop)
    if ref_median_area and len(out):
        bad = F.size_outlier_mask(box_area(out.boxes), ref_median_area, cfg.size_outlier_hi, cfg.size_outlier_lo)
        st["size_outliers"] = int(bad.sum())
        if cfg.drop_size_outliers:
            out = F.apply(out, ~bad, ["size_outlier"] * len(out), dropped, "final:size_outlier")
        else:
            for i in np.flatnonzero(bad):
                out.flags[i] += "|size_outlier"

    st["final"] = len(out)
    st["filtered"] = len(dropped)
    st["mean_match_iou"] = float(np.mean(match_ious)) if match_ious else float("nan")
    return out, dict(st), dropped
