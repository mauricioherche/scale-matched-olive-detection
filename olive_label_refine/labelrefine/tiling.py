"""Slice full images into overlapping tiles and keep a manifest to map them back.

Tile names: <image key with / replaced by __>__x<X0>_y<Y0>.<ext>
Manifest (manifest.json) stores, per full image, its path, oriented size and every tile offset.
EXIF orientation is applied, so tiles, labels and the exported images all share the same frame.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from PIL import Image, ImageOps

from .io_yolo import image_key, list_images

log = logging.getLogger(__name__)


def grid_positions(length: int, tile: int, overlap_px: int) -> list[int]:
    """Tile start positions along one axis; the last tile is aligned to the image end."""
    if length <= tile:
        return [0]
    step = max(1, tile - overlap_px)
    pos = list(range(0, length - tile + 1, step))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def load_oriented(path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def tile_name(key: str, x0: int, y0: int) -> str:
    return f"{key.replace('/', '__')}__x{x0:05d}_y{y0:05d}"


def make_tiles(image_dir, out_dir, tile_size: int = 640, overlap: float = 0.2, ext: str = ".jpg",
               quality: int = 95, recursive: bool = True, overwrite: bool = False) -> dict:
    """Write tiles to <out_dir>/images and the manifest to <out_dir>/manifest.json."""
    image_dir, out_dir = Path(image_dir), Path(out_dir)
    tiles_dir = out_dir / "images"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    overlap_px = int(round(tile_size * overlap))
    manifest = dict(source_dir=str(image_dir.resolve()), tile_size=tile_size, overlap=overlap,
                    overlap_px=overlap_px, images={})
    imgs = list_images(image_dir, recursive)
    if not imgs:
        raise FileNotFoundError(f"No images in {image_dir}")
    n_tiles = 0
    for p in imgs:
        key = image_key(p, image_dir)
        im = load_oriented(p)
        W, H = im.size
        tiles = []
        for y0 in grid_positions(H, tile_size, overlap_px):
            for x0 in grid_positions(W, tile_size, overlap_px):
                tw, th = min(tile_size, W - x0), min(tile_size, H - y0)
                name = tile_name(key, x0, y0)
                f = tiles_dir / (name + ext)
                if overwrite or not f.exists():
                    crop = im.crop((x0, y0, x0 + tw, y0 + th))
                    if ext.lower() in (".jpg", ".jpeg"):
                        crop.save(f, quality=quality)
                    else:
                        crop.save(f)
                tiles.append(dict(name=name, file=f.name, x0=x0, y0=y0, w=tw, h=th))
        manifest["images"][key] = dict(path=str(p.resolve()), width=W, height=H, tiles=tiles)
        n_tiles += len(tiles)
        log.info("%s: %dx%d -> %d tiles", key, W, H, len(tiles))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("%d images -> %d tiles in %s", len(imgs), n_tiles, tiles_dir)
    return manifest


def load_manifest(tiles_root) -> dict:
    return json.loads((Path(tiles_root) / "manifest.json").read_text())
