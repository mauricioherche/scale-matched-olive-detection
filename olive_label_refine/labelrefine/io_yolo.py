"""YOLO label I/O. Supports:
    cls cx cy w h                 (bbox)
    cls cx cy w h conf            (bbox + confidence, Ultralytics save_conf)
    cls x1 y1 x2 y2 ... xn yn     (segmentation polygon, e.g. SAM3 masks exported to YOLO-seg)
    cls x1 y1 ... xn yn conf      (polygon + confidence)
All coordinates normalized to [0, 1]. Internally boxes are xyxy in pixels.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class DetSet:
    """Detections of one image (all arrays share the first dimension)."""
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    classes: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    polys: list = field(default_factory=list)          # per det: (K,2) pixel array or None
    sources: list = field(default_factory=list)        # per det: "sam", "yolo", "fused", ...
    flags: list = field(default_factory=list)          # per det: short status string

    def __post_init__(self):
        n = len(self.boxes)
        self.boxes = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float64).reshape(-1)
        self.classes = np.asarray(self.classes, dtype=int).reshape(-1)
        if len(self.scores) == 0 and n:
            self.scores = np.ones(n)
        if not self.polys:
            self.polys = [None] * n
        if not self.sources:
            self.sources = [""] * n
        if not self.flags:
            self.flags = [""] * n

    def __len__(self):
        return len(self.boxes)

    def subset(self, idx) -> "DetSet":
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        idx = idx.astype(int)
        return DetSet(self.boxes[idx], self.scores[idx], self.classes[idx],
                      [self.polys[i] for i in idx], [self.sources[i] for i in idx],
                      [self.flags[i] for i in idx])

    @staticmethod
    def concat(sets: list["DetSet"]) -> "DetSet":
        sets = [s for s in sets if len(s)]
        if not sets:
            return DetSet()
        return DetSet(np.vstack([s.boxes for s in sets]), np.concatenate([s.scores for s in sets]),
                      np.concatenate([s.classes for s in sets]),
                      sum((s.polys for s in sets), []), sum((s.sources for s in sets), []),
                      sum((s.flags for s in sets), []))

    @property
    def has_polygons(self) -> bool:
        return any(p is not None for p in self.polys)


# --------------------------------------------------------------------------- images

def list_images(root, recursive: bool = True) -> list[Path]:
    root = Path(root)
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in it if p.suffix.lower() in IMG_EXTS and p.is_file())


def label_path_for(img: Path, img_root: Path, label_root: Path) -> Path:
    """Map images/<sub>/x.jpg -> labels/<sub>/x.txt (keeps sub-folder structure)."""
    rel = Path(img).relative_to(img_root)
    return Path(label_root) / rel.with_suffix(".txt")


def image_key(img: Path, img_root: Path) -> str:
    return str(Path(img).relative_to(img_root).with_suffix(""))


_size_cache: dict[str, tuple[int, int]] = {}


def image_size(path) -> tuple[int, int]:
    """(width, height), reading only the file header."""
    k = str(path)
    if k not in _size_cache:
        with Image.open(path) as im:
            _size_cache[k] = im.size
    return _size_cache[k]


# --------------------------------------------------------------------------- labels

def read_yolo_label(path, img_w: int, img_h: int, default_score: float = 1.0,
                    source: str = "") -> tuple[DetSet, str]:
    """Read one YOLO txt file. Returns (DetSet, format) with format in {bbox, polygon, empty, missing}."""
    path = Path(path)
    if not path.exists():
        return DetSet(), "missing"
    boxes, scores, classes, polys = [], [], [], []
    fmt = "empty"
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            v = [float(x) for x in parts]
        except ValueError:
            log.warning("%s:%d unparsable line skipped", path, ln)
            continue
        cls, vals = int(v[0]), v[1:]
        n = len(vals)
        score = default_score
        poly = None
        if n in (4, 5):
            if n == 5:
                score = vals[4]
            cx, cy, w, h = vals[:4]
            b = [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h]
            fmt = "bbox" if fmt in ("empty", "bbox") else "mixed"
        elif n >= 6:
            if n % 2 == 1:      # odd -> trailing confidence
                score, vals = vals[-1], vals[:-1]
            pts = np.asarray(vals, dtype=np.float64).reshape(-1, 2) * [img_w, img_h]
            poly = pts
            b = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
            fmt = "polygon" if fmt in ("empty", "polygon") else "mixed"
        else:
            log.warning("%s:%d has %d values, skipped", path, ln, len(v))
            continue
        b = np.clip(b, 0, [img_w, img_h, img_w, img_h])
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        boxes.append(b), scores.append(score), classes.append(cls), polys.append(poly)
    n = len(boxes)
    ds = DetSet(np.asarray(boxes).reshape(-1, 4), scores, classes, polys, [source] * n, [""] * n)
    return ds, fmt


def write_yolo_label(path, dets: DetSet, img_w: int, img_h: int, fmt: str = "bbox",
                     write_score: bool = False, decimals: int = 6) -> None:
    """Write a DetSet as YOLO txt. fmt='polygon' writes polygons (rectangles when a det has none)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = f"{{:.{decimals}f}}"
    lines = []
    for i in range(len(dets)):
        x1, y1, x2, y2 = dets.boxes[i]
        cls = int(dets.classes[i])
        if fmt == "polygon":
            pts = dets.polys[i]
            if pts is None:
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            pts = np.clip(pts / [img_w, img_h], 0, 1)
            vals = pts.reshape(-1).tolist()
        else:
            vals = [(x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h]
            vals = np.clip(vals, 0, 1).tolist()
        if write_score:
            vals.append(float(dets.scores[i]))
        lines.append(" ".join([str(cls)] + [f.format(x) for x in vals]))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def load_label_dir(img_paths: list[Path], img_root, label_root, source: str = "",
                   default_score: float = 1.0) -> tuple[dict[str, DetSet], dict[str, str]]:
    """Load labels for every image. Returns ({key: DetSet}, {key: format})."""
    img_root, label_root = Path(img_root), Path(label_root)
    out, fmts = {}, {}
    for p in img_paths:
        w, h = image_size(p)
        k = image_key(p, img_root)
        out[k], fmts[k] = read_yolo_label(label_path_for(p, img_root, label_root), w, h,
                                          default_score=default_score, source=source)
    return out, fmts
