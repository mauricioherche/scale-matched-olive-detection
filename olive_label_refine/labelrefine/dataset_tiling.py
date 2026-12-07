"""Tile a YOLO dataset (e.g. a Roboflow export) split by split: images AND labels.

Input  : <src>/{train,valid,test}/{images,labels} + <src>/data.yaml   (bbox or polygon labels)
Output : <out>/{train,valid,test}/{images,labels} + <out>/data.yaml    (bbox labels)

- Images not larger than the tile size are copied as they are.
- A box cut by a tile edge is kept (clipped) if at least `min_visible` of it lies inside the tile;
  smaller pieces are dropped (the neighbouring tile has the whole object thanks to the overlap).
- Empty tiles are subsampled to at most `max_empty_frac` of the tiles with objects in that split.
"""
from __future__ import annotations

import logging
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

from .boxes import box_area
from .io_yolo import DetSet, list_images, read_yolo_label, write_yolo_label
from .tiling import grid_positions, load_oriented

log = logging.getLogger(__name__)

SPLITS = ("train", "valid", "test")


def _clip_to_tile(d: DetSet, x0, y0, tw, th, min_visible: float) -> DetSet:
    if not len(d):
        return DetSet()
    full = box_area(d.boxes)
    b = d.boxes - [x0, y0, x0, y0]
    c = np.clip(b, 0, [tw, th, tw, th])
    vis = box_area(c) / np.maximum(full, 1e-9)
    ok = (vis >= min_visible) & ((c[:, 2] - c[:, 0]) >= 2) & ((c[:, 3] - c[:, 1]) >= 2)
    return DetSet(c[ok], d.scores[ok], d.classes[ok])


def tile_split(src_split: Path, out_split: Path, tile: int, overlap: float, min_visible: float,
               max_empty_frac: float, seed: int, quality: int = 95) -> dict:
    img_dir, lbl_dir = src_split / "images", src_split / "labels"
    oi, ol = out_split / "images", out_split / "labels"
    oi.mkdir(parents=True, exist_ok=True)
    ol.mkdir(parents=True, exist_ok=True)
    ov = int(round(tile * overlap))
    rng = random.Random(seed)
    empties, st = [], dict(images=0, copied=0, tiles=0, empty_kept=0, boxes=0)
    for p in list_images(img_dir, recursive=False):
        st["images"] += 1
        im = load_oriented(p)
        W, H = im.size
        d, _ = read_yolo_label(lbl_dir / (p.stem + ".txt"), W, H)
        if W <= tile and H <= tile:
            shutil.copy2(p, oi / p.name)
            write_yolo_label(ol / (p.stem + ".txt"), d, W, H)
            st["copied"] += 1
            st["boxes"] += len(d)
            continue
        for y0 in grid_positions(H, tile, ov):
            for x0 in grid_positions(W, tile, ov):
                tw, th = min(tile, W - x0), min(tile, H - y0)
                td = _clip_to_tile(d, x0, y0, tw, th, min_visible)
                name = f"{p.stem}__x{x0:05d}_y{y0:05d}"
                crop = im.crop((x0, y0, x0 + tw, y0 + th))
                if not len(td):
                    empties.append((name, crop))
                    continue
                crop.save(oi / (name + ".jpg"), quality=quality)
                write_yolo_label(ol / (name + ".txt"), td, tw, th)
                st["tiles"] += 1
                st["boxes"] += len(td)
    n_empty = min(len(empties), int(max_empty_frac * (st["tiles"] + st["copied"])))
    for name, crop in rng.sample(empties, n_empty):
        crop.save(oi / (name + ".jpg"), quality=quality)
        (ol / (name + ".txt")).write_text("")
    st["empty_kept"] = n_empty
    st["empty_dropped"] = len(empties) - n_empty
    return st


def tile_dataset(src, out, tile: int = 640, overlap: float = 0.2, min_visible: float = 0.3,
                 max_empty_frac: float = 0.1, seed: int = 0) -> Path:
    src, out = Path(src), Path(out)
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    data = dict(path=str(out.resolve()), names=names, nc=len(names))
    for s in SPLITS:
        if not (src / s / "images").exists():
            continue
        st = tile_split(src / s, out / s, tile, overlap, min_visible, max_empty_frac, seed)
        log.info("%s: %s", s, st)
        data[{"valid": "val"}.get(s, s)] = f"{s}/images"
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return out / "data.yaml"
