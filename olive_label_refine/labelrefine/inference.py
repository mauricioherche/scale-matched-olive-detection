"""YOLO inference on tiles with Ultralytics, cached as YOLO txt files with a confidence column.

Run with a LOW confidence (e.g. 0.05): the refinement step decides later which
thresholds to use, so you only need to run the model once.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .boxes import weighted_boxes_fusion
from .io_yolo import (DetSet, image_key, image_size, label_path_for, list_images,
                      read_yolo_label, write_yolo_label)

log = logging.getLogger(__name__)


def run_yolo(weights, image_paths: list[Path], image_root, out_dir, conf: float = 0.05,
             iou: float = 0.6, imgsz: int = 640, device=None, batch: int = 16,
             augment: bool = False, max_det: int = 1000, half: bool = False,
             overwrite: bool = False) -> Path:
    """Predict every image and write <out_dir>/<rel>.txt as `cls cx cy w h conf`.
    Existing files are skipped unless overwrite=True (so interrupted runs resume)."""
    from ultralytics import YOLO  # imported here so other modules work without ultralytics

    image_root, out_dir = Path(image_root), Path(out_dir)
    todo = [p for p in image_paths if overwrite or not label_path_for(p, image_root, out_dir).exists()]
    log.info("YOLO %s: %d images to predict (%d cached)", Path(weights).name, len(todo),
             len(image_paths) - len(todo))
    if not todo:
        return out_dir
    model = YOLO(str(weights))
    try:
        from tqdm import tqdm
        chunks = tqdm(range(0, len(todo), batch), desc=f"predict {Path(weights).stem}")
    except ImportError:
        chunks = range(0, len(todo), batch)
    for s in chunks:
        chunk = todo[s:s + batch]
        results = model.predict([str(p) for p in chunk], conf=conf, iou=iou, imgsz=imgsz,
                                device=device, augment=augment, max_det=max_det, half=half,
                                verbose=False)
        for p, r in zip(chunk, results):
            h, w = r.orig_shape
            b = r.boxes
            d = DetSet(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int),
                       sources=["yolo"] * len(b))
            write_yolo_label(label_path_for(p, image_root, out_dir), d, w, h, fmt="bbox",
                             write_score=True)
    return out_dir


def ensemble_prediction_dirs(pred_dirs: list, image_paths: list[Path], image_root, out_dir,
                             weights=None, iou_thr: float = 0.55, skip_box_thr: float = 0.0,
                             min_votes: int = 1) -> Path:
    """Fuse predictions of several models (or TTA runs) with Weighted Boxes Fusion.
    min_votes > 1 keeps only boxes predicted by at least that many models."""
    image_root, out_dir = Path(image_root), Path(out_dir)
    for p in image_paths:
        w, h = image_size(p)
        sets = [read_yolo_label(label_path_for(p, image_root, d), w, h)[0] for d in pred_dirs]
        r = weighted_boxes_fusion([s.boxes for s in sets], [s.scores for s in sets],
                                  [s.classes for s in sets], weights=weights, iou_thr=iou_thr,
                                  skip_box_thr=skip_box_thr)
        keep = r["n_members"] >= min_votes
        d = DetSet(r["boxes"][keep], r["scores"][keep], r["labels"][keep])
        write_yolo_label(label_path_for(p, image_root, out_dir), d, w, h, write_score=True)
    log.info("ensemble of %d prediction sets written to %s", len(pred_dirs), out_dir)
    return out_dir
