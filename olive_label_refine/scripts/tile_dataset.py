"""Tile a Roboflow YOLO export (train/valid/test kept separate) for training at 640.

  python scripts/tile_dataset.py --src ../datasets/roboflow_export \
      --out ../datasets/olive_tiles640
"""
import argparse

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.dataset_tiling import tile_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="unzipped Roboflow export (has data.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-visible", type=float, default=0.3, help="keep cut boxes with >= this fraction inside")
    ap.add_argument("--max-empty-frac", type=float, default=0.1, help="background tiles vs tiles with olives")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    setup_logging()
    y = tile_dataset(a.src, a.out, a.tile, a.overlap, a.min_visible, a.max_empty_frac, a.seed)
    print(f"Dataset ready: {y}")


if __name__ == "__main__":
    main()
