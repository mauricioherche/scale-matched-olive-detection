"""Error audit (E9): false positives and false negatives of a detector on the test frames, at the
confidence threshold that maximises F1, and the crops for a blinded manual review.

Detections follow the paper's SAHI protocol (settings of nas_config.yaml). Matching is the rule of
the evaluation: detections in descending confidence each take the unmatched label of highest IoU,
and count as correct if that IoU is at least 0.5.

Automatic flags (no review needed):
    false positives   duplicate   IoU >= 0.5 with a label already taken by a stronger detection
                      near_label  0.1 <= IoU < 0.5 with a label (localisation error)
                      isolated    IoU < 0.1 with every label (the candidates for missing labels)
    false negatives   near_detection  0.1 <= IoU < 0.5 with a kept detection (localisation error)
                      missed          IoU < 0.1 with every kept detection
"""

from __future__ import annotations

import math

import numpy as np

from evaluate_sahi import box_iou

IOU = 0.5
FP_COLOR = (255, 40, 40)     # red: detection without a label
FN_COLOR = (0, 220, 255)     # cyan: label without a detection
LABEL_COLOR = (255, 255, 255)  # other labelled olives in the crop, thin


def sahi_predict(model, img, s: dict) -> tuple[np.ndarray, np.ndarray]:
    """Paper protocol: 640 slices, 20% overlap, full-image pass, NMS. Sorted by confidence."""
    from sahi.predict import get_sliced_prediction

    res = get_sliced_prediction(
        img, model,
        slice_height=s["slice_size"], slice_width=s["slice_size"],
        overlap_height_ratio=s["overlap"], overlap_width_ratio=s["overlap"],
        perform_standard_pred=s["full_image_pass"], postprocess_type=s["postprocess"],
        postprocess_match_metric=s["match_metric"], postprocess_match_threshold=s["match_threshold"],
        batch_size=s["slice_batch"], verbose=0,
    )
    p = res.object_prediction_list
    boxes = np.array([x.bbox.to_xyxy() for x in p], float).reshape(-1, 4)
    scores = np.array([x.score.value for x in p], float)
    order = np.argsort(-scores, kind="stable")
    return boxes[order], scores[order]


def greedy_match(p_box: np.ndarray, g_box: np.ndarray, thr: float = IOU) -> np.ndarray:
    """Label index matched by each detection (-1 = false positive). p_box sorted by confidence."""
    out = np.full(len(p_box), -1, int)
    if len(p_box) == 0 or len(g_box) == 0:
        return out
    iou = box_iou(p_box, g_box)
    taken = np.zeros(len(g_box), bool)
    for j in range(len(p_box)):
        cand = np.where(taken, -1.0, iou[j])
        k = int(cand.argmax())
        if cand[k] >= thr:
            out[j] = k
            taken[k] = True
    return out


def best_f1_threshold(scores: list[np.ndarray], tps: list[np.ndarray], n_labels: int) -> dict:
    """Confidence threshold that maximises F1 over all test frames, with P, R and F1 there."""
    s = np.concatenate(scores) if scores else np.zeros(0)
    tp = np.concatenate(tps).astype(float) if tps else np.zeros(0)
    if len(s) == 0:
        return {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    order = np.argsort(-s, kind="stable")
    ctp = np.cumsum(tp[order])
    prec = ctp / np.arange(1, len(s) + 1)
    rec = ctp / max(n_labels, 1)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(f1.argmax())
    return {"threshold": float(s[order][i]), "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i])}


def classify(p_box, p_score, gt_of_det, g_box, thr: float) -> tuple[list[dict], list[dict]]:
    """False positives and false negatives at confidence >= thr, with their automatic flags."""
    keep = p_score >= thr
    det, sc, m = p_box[keep], p_score[keep], gt_of_det[keep]
    iou = box_iou(det, g_box) if len(det) and len(g_box) else np.zeros((len(det), len(g_box)))
    fps = []
    for j in np.flatnonzero(m < 0):
        best = float(iou[j].max()) if iou.shape[1] else 0.0
        flag = "duplicate" if best >= IOU else ("near_label" if best >= 0.1 else "isolated")
        fps.append({"type": "FP", "box": det[j], "score": float(sc[j]), "flag": flag})
    matched = set(int(k) for k in m[m >= 0])
    fns = []
    for k in range(len(g_box)):
        if k in matched:
            continue
        best = float(iou[:, k].max()) if iou.shape[0] else 0.0
        fns.append({"type": "FN", "box": g_box[k], "score": None, "flag": "near_detection" if best >= 0.1 else "missed",
                    "label_index": k})
    return fps, fns


def error_crop(img, box, labels: np.ndarray, color, ident: int, out_size: int = 256, context: float = 4.0,
               min_side: int = 96, skip_label: int | None = None):
    """Square crop around one error, upscaled; the error box in its colour, other labels thin white."""
    from PIL import Image, ImageDraw

    W, H = img.size
    x1, y1, x2, y2 = (float(v) for v in box)
    s = math.sqrt(max(x2 - x1, 1.0) * max(y2 - y1, 1.0))
    side = int(min(max(min_side, context * s), W, H))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    crop = img.crop((x0, y0, x0 + side, y0 + side)).resize((out_size, out_size), Image.LANCZOS)
    k = out_size / side
    d = ImageDraw.Draw(crop)

    def to_crop(b):
        return [(b[0] - x0) * k, (b[1] - y0) * k, (b[2] - x0) * k, (b[3] - y0) * k]

    for i, b in enumerate(labels):
        if i == skip_label or b[2] < x0 or b[0] > x0 + side or b[3] < y0 or b[1] > y0 + side:
            continue
        d.rectangle(to_crop(b), outline=LABEL_COLOR, width=1)
    d.rectangle(to_crop(box), outline=color, width=2)
    d.rectangle([0, 0, 38, 15], fill=(0, 0, 0))
    d.text((3, 2), f"{ident:03d}", fill=(255, 255, 255))
    return crop


def overlay(img, fps: list[dict], fns: list[dict]):
    """Full frame with false positives (red) and false negatives (cyan) only."""
    from PIL import ImageDraw

    im = img.copy()
    d = ImageDraw.Draw(im)
    for e in fps:
        d.rectangle([float(v) for v in e["box"]], outline=FP_COLOR, width=2)
    for e in fns:
        d.rectangle([float(v) for v in e["box"]], outline=FN_COLOR, width=2)
    return im


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k / n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)
