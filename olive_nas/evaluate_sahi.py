"""SAHI evaluation of a trained detector on full images with YOLO-format labels.

Computes mAP50, mAP50-95, P, R and F1 with Ultralytics' own matching rule and
AP routine, so numbers are comparable to `model.val()`. Also reports mean
inference time per image.

Usable on its own:
    python evaluate_sahi.py --weights best.pt --images val/images --labels val/labels
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def read_yolo_labels(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLO txt -> (classes [M], boxes xyxy in pixels [M,4])."""
    """Each line is either a box (cls xc yc w h) or a polygon (cls x1 y1 x2 y2 ...);
    polygons are converted to their enclosing box. Mixed files are fine."""
    if not label_path.exists():
        return np.zeros(0, int), np.zeros((0, 4))
    cls, boxes = [], []
    for line in label_path.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        c, nums = int(float(v[0])), np.array(v[1:], float)
        if len(nums) == 4:  # box
            xc, yc, bw, bh = nums * [w, h, w, h]
            box = [xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]
        elif len(nums) >= 6 and len(nums) % 2 == 0:  # polygon
            xs, ys = nums[0::2] * w, nums[1::2] * h
            box = [xs.min(), ys.min(), xs.max(), ys.max()]
        else:
            raise ValueError(f"unexpected label line in {label_path}: {line!r}")
        cls.append(c)
        boxes.append(box)
    return np.array(cls, int), np.array(boxes, float).reshape(-1, 4)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix [len(a), len(b)] for xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def match(pred_cls, pred_boxes, gt_cls, gt_boxes) -> np.ndarray:
    """Greedy matching in descending-confidence order (same rule as Ultralytics'
    BaseValidator.match_predictions). `pred_*` must already be sorted by confidence.
    Returns a bool array [N, 10] of correct detections per IoU threshold."""
    correct = np.zeros((len(pred_cls), len(IOU_THRESHOLDS)), bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct
    iou = box_iou(gt_boxes, pred_boxes) * (gt_cls[:, None] == pred_cls[None, :])
    matched = np.zeros((len(gt_cls), len(IOU_THRESHOLDS)), bool)
    for j in np.flatnonzero((iou >= IOU_THRESHOLDS.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, range(len(IOU_THRESHOLDS))] >= IOU_THRESHOLDS
        matched[k, range(len(IOU_THRESHOLDS))] |= correct[j]
    return correct


def load_sahi_model(weights: str | Path, conf: float, device: str, imgsz: int):
    from sahi import AutoDetectionModel

    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=conf,
        device=device,
        image_size=imgsz,
    )


def evaluate(
    weights: str | Path,
    images: str | Path,
    labels: str | Path | None = None,
    slice_size: int = 640,
    overlap: float = 0.2,
    full_image_pass: bool = True,
    postprocess: str = "NMS",
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
    conf: float = 0.001,
    imgsz: int = 640,
    device: str = "cuda:0",
    slice_batch: int = 8,
    progress=None,
) -> dict:
    """Run SAHI on every image in `images` and score it against YOLO labels.

    `labels` defaults to the sibling `labels` folder of `images`
    (Ultralytics layout: .../images/x.jpg -> .../labels/x.txt).
    """
    from PIL import Image, ImageOps
    from sahi.predict import get_sliced_prediction
    from ultralytics.utils.metrics import ap_per_class

    images = Path(images)
    labels = Path(labels) if labels else images.parent / "labels"
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"no images in {images}")

    model = load_sahi_model(weights, conf, device, imgsz)
    stats, times = [], []
    for i, f in enumerate(files):
        with Image.open(f) as im:  # same EXIF handling as the tiling script
            img = ImageOps.exif_transpose(im).convert("RGB")
        w, h = img.size
        t0 = time.perf_counter()
        res = get_sliced_prediction(
            img,
            model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=full_image_pass,
            postprocess_type=postprocess,
            postprocess_match_metric=match_metric,
            postprocess_match_threshold=match_threshold,
            batch_size=slice_batch,
            verbose=0,
        )
        if i > 0:  # skip the first image (warm-up) in timing
            times.append(time.perf_counter() - t0)

        preds = res.object_prediction_list
        conf_arr = np.array([p.score.value for p in preds], float)
        order = np.argsort(-conf_arr)
        p_cls = np.array([p.category.id for p in preds], int)[order]
        p_box = np.array([p.bbox.to_xyxy() for p in preds], float).reshape(-1, 4)[order]
        g_cls, g_box = read_yolo_labels(labels / f"{f.stem}.txt", w, h)
        stats.append((match(p_cls, p_box, g_cls, g_box), conf_arr[order], p_cls, g_cls))
        if progress and ((i + 1) % max(1, len(files) // 10) == 0 or i + 1 == len(files)):
            progress(i + 1, len(files))

    tp = np.concatenate([s[0] for s in stats])
    confs = np.concatenate([s[1] for s in stats])
    pcls = np.concatenate([s[2] for s in stats])
    tcls = np.concatenate([s[3] for s in stats])
    out = {"images": len(files), "instances": int(len(tcls)), "ms_per_image": 1000 * float(np.mean(times)) if times else None}
    if len(tcls) == 0:
        return {**out, "map50": 0.0, "map5095": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    _, _, p, r, f1, ap, *_ = ap_per_class(tp, confs, pcls, tcls)
    return {
        **out,
        "map50": float(ap[:, 0].mean()) if len(ap) else 0.0,
        "map5095": float(ap.mean()) if len(ap) else 0.0,
        "precision": float(p.mean()) if len(p) else 0.0,
        "recall": float(r.mean()) if len(r) else 0.0,
        "f1": float(f1.mean()) if len(f1) else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--no-full-pass", action="store_true", help="disable the extra full-image prediction")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()
    r = evaluate(a.weights, a.images, a.labels, a.slice, a.overlap, not a.no_full_pass,
                 conf=a.conf, imgsz=a.imgsz, device=a.device)
    print(json.dumps(r, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
