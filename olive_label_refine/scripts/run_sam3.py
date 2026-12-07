"""Run SAM3 (text prompts) on tiles and cache YOLO polygon labels with confidence.

  python scripts/run_sam3.py --tiles ../full_images_work/tiles/images --weights ../sam3.pt \
      --out ../full_images_work/pred_sam3 --prompts olive=0 --conf 0.25 --device 0
"""
import argparse

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.io_yolo import list_images
from labelrefine.sam3_infer import run_sam3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", required=True, help="folder with the tile images")
    ap.add_argument("--weights", required=True, help="sam3.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", nargs="+", default=["olive=0"], help='text=class_id, e.g. "olive=0"')
    ap.add_argument("--backend", default="ultralytics", choices=["ultralytics", "meta"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=None)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    setup_logging()
    prompts = {p.rsplit("=", 1)[0]: int(p.rsplit("=", 1)[1]) if "=" in p else 0 for p in a.prompts}
    imgs = list_images(a.tiles)
    run_sam3(imgs, a.tiles, a.out, a.weights, prompts, a.backend, a.conf, a.device, a.half, a.overwrite)


if __name__ == "__main__":
    main()
