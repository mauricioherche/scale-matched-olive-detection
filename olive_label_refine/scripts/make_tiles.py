"""Slice full images into overlapping tiles (+ manifest.json to stitch them back).

  python scripts/make_tiles.py --images ../datasets/full_images --out ../full_images_work/tiles
"""
import argparse

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.tiling import make_tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True, help="tiles go to <out>/images, manifest to <out>/manifest.json")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2, help="fraction of the tile size")
    ap.add_argument("--ext", default=".jpg")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    setup_logging()
    make_tiles(a.images, a.out, a.tile, a.overlap, a.ext, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
