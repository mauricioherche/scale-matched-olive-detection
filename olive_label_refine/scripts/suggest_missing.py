"""Add "<class>_check" boxes where the model sees an olive that the labels do not have.

  python scripts/suggest_missing.py --src ../datasets/roboflow_export \
      --out ../datasets/roboflow_review \
      --weights ../outputs/yolo_runs/detect/tiles640_yolo26n/weights/best.pt
Upload --out to Roboflow, accept/delete the *_check boxes, then remap *_check -> original class.
"""
import argparse

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.suggest import suggest_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Roboflow YOLO export (full images, train/valid/test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.15, help="lower = more candidates to review")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=640, help="same as training")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    setup_logging()
    out = suggest_dataset(a.src, a.out, a.weights, a.conf, a.tile, a.overlap, a.imgsz, a.device)
    print(f"Review folder: {out}  (candidates_per_image.csv: images with most candidates first)")


if __name__ == "__main__":
    main()
