"""Run YOLO on the tiles and cache predictions as YOLO txt (with confidence).

Example:
  python scripts/run_inference.py --images data/tiles/images --weights runs/olive/yolo12s.pt \
      --out data/tiles/pred_yolo12s --conf 0.05 --imgsz 640 --device 0

Several --weights -> each model is cached in <out>/<model name>/ and fused with WBF into <out>/ensemble/.
"""
import argparse
from pathlib import Path

import _common  # noqa: F401  (sets sys.path)
from _common import setup_logging

from labelrefine.inference import ensemble_prediction_dirs, run_yolo
from labelrefine.io_yolo import list_images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.05, help="keep low; thresholds are applied later")
    ap.add_argument("--iou", type=float, default=0.6, help="NMS IoU inside Ultralytics")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--augment", action="store_true", help="Ultralytics test-time augmentation")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--ensemble-iou", type=float, default=0.55)
    ap.add_argument("--min-votes", type=int, default=1, help="ensemble: keep boxes found by >= N models")
    ap.add_argument("--no-recursive", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    setup_logging()

    imgs = list_images(a.images, recursive=not a.no_recursive)
    out = Path(a.out)
    kw = dict(conf=a.conf, iou=a.iou, imgsz=a.imgsz, device=a.device, batch=a.batch,
              augment=a.augment, max_det=a.max_det, half=a.half, overwrite=a.overwrite)
    if len(a.weights) == 1:
        run_yolo(a.weights[0], imgs, a.images, out, **kw)
        print(f"Predictions: {out}")
        return
    dirs = [run_yolo(w, imgs, a.images, out / Path(w).stem, **kw) for w in a.weights]
    ens = ensemble_prediction_dirs(dirs, imgs, a.images, out / "ensemble",
                                   iou_thr=a.ensemble_iou, min_votes=a.min_votes)
    print(f"Per-model predictions in {out}/<model>/, fused predictions: {ens}")


if __name__ == "__main__":
    main()
