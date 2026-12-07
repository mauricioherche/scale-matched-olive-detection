"""Shared helpers for the held-out test set (E8): file lists, YOLO labels, class names,
source names, test-set fingerprint and olive-size statistics.

No dependency on olive_nas, so it also works outside the olive_extended environment.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$", re.IGNORECASE)
_EXT_TAG = re.compile(r"_(jpe?g|png|bmp|tiff?|webp)$", re.IGNORECASE)
# Suffixes removed to recover the source frame of a crop, tile or background patch.
DEFAULT_STRIP = (r"_bg_patch_\d+$", r"_x\d+_y\d+$", r"_tile_?\d+$")


def list_images(folder: str | Path, pattern: str = "*") -> list[Path]:
    """Images in `folder` matching `pattern`, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")
    return sorted(p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in IMG_EXT)


def open_rgb(path: str | Path):
    """EXIF-aware RGB image, the same handling as olive_nas/evaluate_sahi.py."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def read_names(data_yaml: str | Path) -> list[str]:
    """Class names from a YOLO data.yaml (list or {id: name} form)."""
    import yaml

    names = yaml.safe_load(Path(data_yaml).read_text()).get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n) for n in names]


def write_data_yaml(folder: str | Path, names: list[str]) -> None:
    import yaml

    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "data.yaml").write_text(yaml.safe_dump({"nc": len(names), "names": list(names)}, sort_keys=False))


def write_yolo(path: str | Path, cls, boxes, w: int, h: int) -> int:
    """Write xyxy pixel boxes as normalised YOLO lines. Boxes are clipped to the image; empty
    boxes are skipped. Returns the number of lines written."""
    lines = []
    for c, (x1, y1, x2, y2) in zip(cls, np.asarray(boxes, float).reshape(-1, 4)):
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def source_stem(name: str, strip: tuple[str, ...] = DEFAULT_STRIP) -> str:
    """Source-frame name of an image: Roboflow suffix, extension tag and crop/tile suffixes removed."""
    s = _EXT_TAG.sub("", _RF_SUFFIX.sub("", Path(name).stem))
    for pattern in strip:
        s = re.sub(pattern, "", s)
    return s


def fingerprint(images: list[Path], label_dir: str | Path) -> str:
    """Short hash of the image names and label contents, to detect a changed test set."""
    h = hashlib.sha1()
    for f in sorted(images, key=lambda p: p.name):
        h.update(f.name.encode())
        lbl = Path(label_dir) / f"{f.stem}.txt"
        h.update(lbl.read_bytes() if lbl.exists() else b"-")
    return h.hexdigest()[:12]


def olive_sizes(boxes: np.ndarray) -> np.ndarray:
    """Olive size s = sqrt(w h) in native pixels (Eq. olive_size)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.sqrt(np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))


def size_summary(sizes) -> dict:
    """The columns of Table 2: mean, median, 5th and 95th percentile, shares below 16 and 32 px."""
    s = np.asarray(sizes, float)
    if s.size == 0:
        return {"olives": 0}
    return {
        "olives": int(s.size),
        "mean": round(float(s.mean()), 1),
        "median": round(float(np.median(s)), 1),
        "p5": round(float(np.percentile(s, 5)), 1),
        "p95": round(float(np.percentile(s, 95)), 1),
        "below16": round(float((s < 16).mean()), 3),
        "below32": round(float((s < 32).mean()), 3),
    }
