"""Evaluate one label folder against a reference label folder.

  SAM3 as reference  -> agreement between YOLO and SAM3 (not accuracy: SAM3 is not ground truth)
  manual GT as ref.  -> real accuracy of YOLO, SAM3 or the refined labels

Example:
  python scripts/evaluate.py --images data/tiles/images --ref data/tiles/labels_sam3 \
      --pred data/tiles/pred_yolo12s --name yolo_vs_sam3 --out reports/eval --conf 0.25
Use --only-ref-images when the reference covers only part of the images (e.g. a manual GT subset).
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.io_yolo import label_path_for, list_images, load_label_dir
from labelrefine.metrics import evaluate
from labelrefine.report import comparison_markdown, save_eval


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ref", required=True, help="reference labels (SAM3 or manual GT)")
    ap.add_argument("--pred", required=True, help="labels to evaluate")
    ap.add_argument("--out", default="reports/eval")
    ap.add_argument("--name", default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.25, help="threshold for P/R/F1 and count metrics")
    ap.add_argument("--class-agnostic", action="store_true")
    ap.add_argument("--only-ref-images", action="store_true",
                    help="evaluate only images that have a reference label file")
    ap.add_argument("--no-recursive", action="store_true")
    a = ap.parse_args()
    setup_logging()

    imgs = list_images(a.images, recursive=not a.no_recursive)
    if a.only_ref_images:
        imgs = [p for p in imgs if label_path_for(p, Path(a.images), Path(a.ref)).exists()]
    ref, _ = load_label_dir(imgs, a.images, a.ref)
    pred, _ = load_label_dir(imgs, a.images, a.pred)
    res = evaluate(ref, pred, iou_thr=a.iou, conf_thr=a.conf, class_aware=not a.class_agnostic)
    name = a.name or f"{Path(a.pred).name}_vs_{Path(a.ref).name}"
    out = save_eval(res, a.out, name)
    print(comparison_markdown([(Path(a.pred).name, Path(a.ref).name, res["summary"])]))
    print(f"\nDetails in {out}")


if __name__ == "__main__":
    main()
