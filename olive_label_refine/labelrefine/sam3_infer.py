"""SAM3 text-prompt (concept) segmentation on tiles, cached as YOLO polygon labels with confidence.

Backends
    ultralytics : ultralytics.models.sam.SAM3SemanticPredictor (pip install -U ultralytics)
    meta        : official facebookresearch/sam3 package (Sam3Processor)
Weights (sam3.pt) are gated: request access on huggingface.co/facebook/sam3 and download them.

prompts maps text -> class id, e.g. {"olive": 0} or {"olive": 0, "green olive fruit": 0}.
Several prompts for the same class are fine: duplicates are removed later by SAM3 self-NMS.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .io_yolo import DetSet, image_size, label_path_for, write_yolo_label

log = logging.getLogger(__name__)


def mask_to_polygon(mask: np.ndarray, eps_px: float = 1.0):
    """Largest external contour of a binary mask as a (K,2) float array, or None."""
    try:
        import cv2
    except ImportError:
        return None
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim == 3:
        m = m[0]
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2).astype(np.float64)
    return c if len(c) >= 3 else None


def _clean_poly(p):
    if p is None:
        return None
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    return p if len(p) >= 3 else None


class Sam3Ultralytics:
    def __init__(self, weights, prompts: dict, conf: float = 0.25, device=None, half: bool = False):
        from ultralytics.models.sam import SAM3SemanticPredictor
        ov = dict(conf=conf, task="segment", mode="predict", model=str(weights), save=False,
                  verbose=False, imgsz=1008, quantize=16)
        if device is not None:
            ov["device"] = device
        self.pred = SAM3SemanticPredictor(overrides=ov)
        self.texts = list(prompts)
        self.cls_of = [int(prompts[t]) for t in self.texts]

    def __call__(self, img_path) -> DetSet:
        self.pred.set_image(str(img_path))
        res = self.pred(text=self.texts)
        r = res[0] if isinstance(res, (list, tuple)) else res
        if r.boxes is None or len(r.boxes) == 0:
            return DetSet()
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        idx = r.boxes.cls.cpu().numpy().astype(int)
        classes = [self.cls_of[i] if 0 <= i < len(self.cls_of) else self.cls_of[0] for i in idx]
        polys = [_clean_poly(p) for p in r.masks.xy] if r.masks is not None else [None] * len(boxes)
        return DetSet(boxes, scores, classes, polys, ["sam"] * len(boxes))


class Sam3Meta:
    def __init__(self, weights, prompts: dict, conf: float = 0.25, device=None, half: bool = False):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        kw = {}
        if weights:
            kw = dict(checkpoint_path=str(weights), load_from_HF=False)
        try:
            model = build_sam3_image_model(**kw)
        except TypeError:
            model = build_sam3_image_model()
        try:
            self.proc = Sam3Processor(model, confidence_threshold=conf)
        except TypeError:
            self.proc = Sam3Processor(model)
        self.prompts, self.conf = prompts, conf

    def __call__(self, img_path) -> DetSet:
        from PIL import Image
        im = Image.open(img_path).convert("RGB")
        state = self.proc.set_image(im)
        B, S, C, P = [], [], [], []
        for text, cls in self.prompts.items():
            out = self.proc.set_text_prompt(state=state, prompt=text)
            sc = out["scores"].float().cpu().numpy().reshape(-1)
            if not len(sc):
                continue
            bx = out["boxes"].float().cpu().numpy().reshape(-1, 4)
            ms = out["masks"].cpu().numpy()
            for k in np.flatnonzero(sc >= self.conf):
                B.append(bx[k]); S.append(sc[k]); C.append(int(cls)); P.append(mask_to_polygon(ms[k]))
        return DetSet(np.asarray(B).reshape(-1, 4), S, C, P, ["sam"] * len(B))


BACKENDS = {"ultralytics": Sam3Ultralytics, "meta": Sam3Meta}


def run_sam3(image_paths: list[Path], image_root, out_dir, weights, prompts: dict,
             backend: str = "ultralytics", conf: float = 0.25, device=None, half: bool = False,
             overwrite: bool = False) -> Path:
    """Segment every tile and write <out_dir>/<rel>.txt as `cls x1 y1 ... xn yn conf`.
    Tiles with no detection get an empty file. Existing files are skipped (resumable)."""
    image_root, out_dir = Path(image_root), Path(out_dir)
    todo = [p for p in image_paths if overwrite or not label_path_for(p, image_root, out_dir).exists()]
    log.info("SAM3 (%s): %d tiles to segment (%d cached), prompts %s", backend, len(todo),
             len(image_paths) - len(todo), prompts)
    if not todo:
        return out_dir
    model = BACKENDS[backend](weights, prompts, conf=conf, device=device, half=half)
    try:
        from tqdm import tqdm
        todo_it = tqdm(todo, desc="SAM3")
    except ImportError:
        todo_it = todo
    for p in todo_it:
        d = model(p)
        w, h = image_size(p)
        write_yolo_label(label_path_for(p, image_root, out_dir), d, w, h, fmt="polygon", write_score=True)
    return out_dir
