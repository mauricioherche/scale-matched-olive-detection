"""Detection metrics of a prediction label set against a reference label set.

The reference can be SAM3 pseudo-labels (agreement analysis) or a manually
verified subset (real accuracy). Same code, different meaning: say which in reports.
"""
from __future__ import annotations

import numpy as np

from .io_yolo import DetSet
from .matching import match_greedy

_trapz = getattr(np, "trapezoid", None) or np.trapz


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP (same scheme as COCO / Ultralytics)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def _pool(ref: dict, pred: dict, keys, iou_thr, class_aware, cls=None):
    """Match per image, pool all predictions. Returns (scores, tp, ious, n_ref)."""
    S, T, I, n_ref = [], [], [], 0
    for k in keys:
        r, p = ref.get(k, DetSet()), pred.get(k, DetSet())
        if cls is not None:
            r = r.subset(r.classes == cls)
            p = p.subset(p.classes == cls)
        n_ref += len(r)
        if not len(p):
            continue
        m, iou = match_greedy(p.boxes, p.scores, p.classes, r.boxes, r.classes, iou_thr, class_aware)
        S.append(p.scores), T.append(m >= 0), I.append(iou)
    if not S:
        return np.zeros(0), np.zeros(0, bool), np.zeros(0), n_ref
    return np.concatenate(S), np.concatenate(T), np.concatenate(I), n_ref


def _pr_curve(scores, tp, n_ref):
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / max(n_ref, 1)
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    return recall, precision


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(ref: dict[str, DetSet], pred: dict[str, DetSet], iou_thr: float = 0.5,
             conf_thr: float = 0.25, class_aware: bool = True,
             map_iou_thrs=tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))) -> dict:
    keys = sorted(set(ref) | set(pred))
    if not class_aware:
        ref = {k: DetSet(v.boxes, v.scores, np.zeros(len(v), int)) for k, v in ref.items()}
        pred = {k: DetSet(v.boxes, v.scores, np.zeros(len(v), int)) for k, v in pred.items()}
    classes = sorted({int(c) for d in list(ref.values()) + list(pred.values()) for c in d.classes})

    # ---- AP per class and IoU threshold
    ap = {}
    for c in classes:
        for t in map_iou_thrs:
            s, tp, _, n = _pool(ref, pred, keys, t, True, cls=c)
            if n == 0:
                continue
            rec, prec = _pr_curve(s, tp, n) if len(s) else (np.zeros(0), np.zeros(0))
            ap[(c, float(t))] = compute_ap(rec, prec)
    ap50 = [v for (c, t), v in ap.items() if abs(t - 0.5) < 1e-6]
    ap5095 = {}
    for (c, t), v in ap.items():
        ap5095.setdefault(c, []).append(v)

    # ---- pooled curve at iou_thr (for P/R/F1 at thresholds)
    s, tp, ious, n_ref = _pool(ref, pred, keys, iou_thr, True)
    constant_scores = len(s) > 0 and np.ptp(s) < 1e-9
    sweep = []
    for ct in np.round(np.arange(0.0, 1.0, 0.01), 2):
        sel = s >= ct
        t_ = int(tp[sel].sum()); f_ = int(sel.sum() - t_); fn = n_ref - t_
        p, r, f = _prf(t_, f_, fn)
        sweep.append(dict(conf=float(ct), precision=p, recall=r, f1=f, tp=t_, fp=f_, fn=fn))
    best = max(sweep, key=lambda d: (d["f1"], -d["conf"]))

    # ---- per-image stats at conf_thr
    per_image, cnt_err = [], []
    T = F = N = 0
    miou = []
    for k in keys:
        r, p = ref.get(k, DetSet()), pred.get(k, DetSet())
        p = p.subset(p.scores >= conf_thr)
        m, iou = match_greedy(p.boxes, p.scores, p.classes, r.boxes, r.classes, iou_thr, True)
        t_ = int((m >= 0).sum()); f_ = len(p) - t_; fn = len(r) - t_
        T, F, N = T + t_, F + f_, N + fn
        miou += list(iou[m >= 0])
        pi, ri, fi = _prf(t_, f_, fn)
        per_image.append(dict(image=k, n_ref=len(r), n_pred=len(p), tp=t_, fp=f_, fn=fn,
                              precision=pi, recall=ri, f1=fi,
                              mean_iou=float(np.mean(iou[m >= 0])) if t_ else np.nan,
                              count_error=len(p) - len(r)))
        cnt_err.append(len(p) - len(r))
    P, R, F1 = _prf(T, F, N)
    ce = np.asarray(cnt_err, dtype=float)
    tot_ref = sum(d["n_ref"] for d in per_image)
    tot_pred = sum(d["n_pred"] for d in per_image)
    summary = dict(
        n_images=len(keys), n_ref=tot_ref, n_pred_at_conf=tot_pred, iou_thr=iou_thr,
        conf_thr=conf_thr, class_aware=class_aware, constant_scores=bool(constant_scores),
        precision=P, recall=R, f1=F1, tp=T, fp=F, fn=N,
        mean_iou_matched=float(np.mean(miou)) if miou else np.nan,
        ap50=float(np.mean(ap50)) if ap50 else np.nan,
        ap50_95=float(np.mean([np.mean(v) for v in ap5095.values()])) if ap5095 else np.nan,
        ap50_per_class={int(c): ap[(c, 0.5)] for c in classes if (c, 0.5) in ap},
        best_f1=best["f1"], best_f1_conf=best["conf"],
        best_f1_precision=best["precision"], best_f1_recall=best["recall"],
        count_mae=float(np.abs(ce).mean()) if len(ce) else np.nan,
        count_rmse=float(np.sqrt((ce ** 2).mean())) if len(ce) else np.nan,
        count_bias=float(ce.mean()) if len(ce) else np.nan,
        total_count_rel_error=(tot_pred - tot_ref) / tot_ref if tot_ref else np.nan,
    )
    return dict(summary=summary, per_image=per_image, sweep=sweep)
