"""Hard-example mining: find olives the current labels are missing.

For every image of a YOLO dataset (e.g. the Roboflow export): tiled YOLO inference at low
confidence, stitched back to the full image, then every prediction that does not overlap an
existing label becomes a candidate with class "<name>_check". Existing labels are untouched.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import yaml

from .boxes import pairwise_ioa, pairwise_iou
from .io_yolo import DetSet, list_images, read_yolo_label, write_yolo_label
from .report import write_csv
from .stitch import stitch_image
from .tiling import grid_positions, load_oriented

log = logging.getLogger(__name__)
SPLITS = ("train", "valid", "test")


def predict_full(model, im, tile=640, overlap=0.2, conf=0.1, imgsz=640, device=None, batch=16) -> DetSet:
    """Tiled inference on one PIL image, stitched to full-image pixels."""
    W, H = im.size
    ov = int(round(tile * overlap))
    tiles, crops = [], []
    for y0 in grid_positions(H, tile, ov):
        for x0 in grid_positions(W, tile, ov):
            tw, th = min(tile, W - x0), min(tile, H - y0)
            tiles.append(dict(name=f"x{x0}_y{y0}", x0=x0, y0=y0, w=tw, h=th))
            crops.append(im.crop((x0, y0, x0 + tw, y0 + th)))
    dets = {}
    for s in range(0, len(crops), batch):
        res = model.predict(crops[s:s + batch], conf=conf, imgsz=imgsz, device=device, verbose=False)
        for t, r in zip(tiles[s:s + batch], res):
            b = r.boxes
            dets[t["name"]] = DetSet(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                     b.cls.cpu().numpy().astype(int))
    d, _ = stitch_image(dets, dict(width=W, height=H, tiles=tiles))
    return d


def missing_candidates(existing: DetSet, pred: DetSet, max_iou=0.3, max_ioa=0.6) -> DetSet:
    """Predictions that do not overlap any existing label (same class)."""
    if not len(pred) or not len(existing):
        return pred
    iou = pairwise_iou(pred.boxes, existing.boxes)
    ioa = np.maximum(pairwise_ioa(pred.boxes, existing.boxes), pairwise_ioa(existing.boxes, pred.boxes).T)
    same = pred.classes[:, None] == existing.classes[None, :]
    hit = ((iou > max_iou) | (ioa > max_ioa)) & same
    return pred.subset(~hit.any(1))


def suggest_dataset(src, out, weights, conf=0.15, tile=640, overlap=0.2, imgsz=640, device=None,
                    max_iou=0.3, max_ioa=0.6) -> Path:
    from ultralytics import YOLO
    src, out = Path(src), Path(out)
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    nc = len(names)
    model = YOLO(str(weights))
    rows = []
    for split in SPLITS:
        idir = src / split / "images"
        if not idir.exists():
            continue
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        for p in list_images(idir, recursive=False):
            im = load_oriented(p)
            W, H = im.size
            lab, fmt = read_yolo_label(src / split / "labels" / (p.stem + ".txt"), W, H)
            cand = missing_candidates(lab, predict_full(model, im, tile, overlap, conf, imgsz, device),
                                      max_iou, max_ioa)
            cand = DetSet(cand.boxes, cand.scores, cand.classes + nc)
            merged = DetSet.concat([lab, cand])
            shutil.copy2(p, out / split / "images" / p.name)
            write_yolo_label(out / split / "labels" / (p.stem + ".txt"), merged, W, H,
                             fmt="polygon" if fmt == "polygon" else "bbox")
            rows.append(dict(split=split, image=p.name, labels=len(lab), candidates=len(cand),
                             mean_cand_conf=float(cand.scores.mean()) if len(cand) else 0.0))
            log.info("%s/%s: %d labels, %d candidates", split, p.name, len(lab), len(cand))
    all_names = list(names) + [f"{n}_check" for n in names]
    (out / "data.yaml").write_text(yaml.safe_dump(dict(nc=len(all_names), names=all_names), sort_keys=False))
    rows.sort(key=lambda r: -r["candidates"])
    write_csv(rows, out / "candidates_per_image.csv")
    return out
