"""Export full images + merged labels in a folder Roboflow can import directly.

format  yolo : images/, labels/, data.yaml          (drag the whole folder into Roboflow)
        coco : images/ + images/_annotations.coco.json
geometry bbox | polygon  (polygon keeps SAM3 masks; use bbox for an Object Detection project)
mark_uncertain: boxes that only one source found get a second class "<name>_check",
                so they are easy to find in the Roboflow editor (rename/merge the class afterwards).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .io_yolo import DetSet, write_yolo_label
from .tiling import load_oriented

UNCERTAIN = ("sam_only", "added_yolo", "truncated")
COLORS = {"confirmed": (40, 200, 70), "sam_only_supported": (240, 220, 40), "sam_only": (66, 135, 245),
          "added_yolo": (230, 40, 230)}


def _is_uncertain(flag: str) -> bool:
    base = flag.split("|")[0]
    return base in ("sam_only", "added_yolo") or "truncated" in flag


def _with_check_classes(d: DetSet, n_classes: int) -> DetSet:
    cls = d.classes.copy()
    for i, f in enumerate(d.flags):
        if _is_uncertain(f):
            cls[i] = cls[i] + n_classes
    return DetSet(d.boxes, d.scores, cls, d.polys, d.sources, d.flags)


def _orientation(path) -> int:
    try:
        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


def _copy_image(src: Path, dst: Path):
    """Copy as is, or re-save upright if the file relies on EXIF rotation."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _orientation(src) in (1, 0):
        shutil.copy2(src, dst)
    else:
        load_oriented(src).save(dst, quality=95)


def export(full_dets: dict, manifest: dict, class_names: list, out_dir, fmt: str = "yolo",
           geometry: str = "bbox", mark_uncertain: bool = False) -> Path:
    out_dir = Path(out_dir)
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    names = list(class_names)
    if mark_uncertain:
        names = names + [f"{n}_check" for n in class_names]
    coco = dict(images=[], annotations=[], categories=[
        dict(id=i + 1, name=n, supercategory="none") for i, n in enumerate(names)])
    ann_id = 1
    for img_id, (key, info) in enumerate(sorted(manifest["images"].items()), 1):
        src = Path(info["path"])
        flat = key.replace("/", "__") + src.suffix.lower()
        _copy_image(src, img_out / flat)
        W, H = info["width"], info["height"]
        d = full_dets.get(key, DetSet())
        if mark_uncertain:
            d = _with_check_classes(d, len(class_names))
        if fmt == "yolo":
            write_yolo_label(out_dir / "labels" / (Path(flat).stem + ".txt"), d, W, H,
                             fmt="polygon" if geometry == "polygon" else "bbox")
            continue
        coco["images"].append(dict(id=img_id, file_name=flat, width=W, height=H))
        for i in range(len(d)):
            x1, y1, x2, y2 = [float(v) for v in d.boxes[i]]
            a = dict(id=ann_id, image_id=img_id, category_id=int(d.classes[i]) + 1,
                     bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0,
                     segmentation=[])
            if geometry == "polygon":
                p = d.polys[i]
                if p is None:
                    p = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                a["segmentation"] = [np.round(p, 2).reshape(-1).tolist()]
            coco["annotations"].append(a)
            ann_id += 1
    if fmt == "yolo":
        lines = [f"nc: {len(names)}", "names:"] + [f"  - {n}" for n in names]
        (out_dir / "data.yaml").write_text("\n".join(lines) + "\n")
    else:
        (img_out / "_annotations.coco.json").write_text(json.dumps(coco))
    return out_dir


def draw_preview(img_path, d: DetSet, out_path, max_side: int = 2400):
    """Full image with merged boxes coloured by decision (red outline = still cut by a tile edge)."""
    im = load_oriented(img_path)
    s = min(1.0, max_side / max(im.size))
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    dr = ImageDraw.Draw(im)
    lw = max(2, round(im.width / 900))
    for b, f in zip(d.boxes * s, d.flags):
        col = COLORS.get(f.split("|")[0], (255, 255, 255))
        dr.rectangle(b.tolist(), outline=col, width=lw)
        if "truncated" in f:
            dr.rectangle((b + [-lw, -lw, lw, lw]).tolist(), outline=(230, 30, 30), width=1)
    dr.rectangle([0, 0, im.width, 22], fill=(20, 20, 20))
    dr.text((6, 5), f"{len(d)} boxes | green both, yellow SAM3+weak YOLO, blue SAM3 only, "
                    f"magenta YOLO only, red edge = cut by tile", fill=(235, 235, 235))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, quality=88)
