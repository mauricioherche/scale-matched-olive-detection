"""Combine SAM3 labels with cached YOLO predictions and write an improved COPY of the labels.
The SAM3 label folder is never modified.

Example:
  python scripts/refine_labels.py --images data/tiles/images --sam data/tiles/labels_sam3 \
      --pred data/tiles/pred_yolo12s --out-labels data/tiles/labels_refined \
      --report reports/refine --config config.example.yaml --viz 40
Any option of RefineConfig can also be set with --set key=value (e.g. --set add_conf=0.6).
"""
import argparse

import yaml

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.config import RefineConfig
from labelrefine.pipeline import refine_dataset
from labelrefine.report import write_json


def parse_sets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--sam", required=True, help="SAM3 label folder (read only)")
    ap.add_argument("--pred", required=True, help="YOLO prediction folder from run_inference.py")
    ap.add_argument("--out-labels", required=True, help="new folder for the refined copy")
    ap.add_argument("--report", default="reports/refine")
    ap.add_argument("--config", default=None, help="YAML with a 'refine:' section")
    ap.add_argument("--set", nargs="*", help="override config: key=value")
    ap.add_argument("--viz", type=int, default=30, help="overlays for the N most uncertain tiles")
    ap.add_argument("--no-recursive", action="store_true")
    a = ap.parse_args()
    setup_logging()

    cfg = RefineConfig.from_yaml(a.config, parse_sets(a.set))
    res = refine_dataset(a.images, a.sam, a.pred, a.out_labels, cfg, a.report,
                         viz_n=a.viz, recursive=not a.no_recursive)
    t = res["summary"]["totals"]
    print(f"\nSAM3 boxes in: {t['sam_in']} | YOLO boxes in (conf>={cfg.yolo_min_conf}): {t['yolo_in']}")
    print(f"confirmed by both: {t['matched']} | SAM3 only kept: {t['sam_only'] + t['sam_only_supported']} "
          f"(weak YOLO support: {t['sam_only_supported']}) | SAM3 only dropped: {t['sam_only_dropped']}")
    print(f"added from YOLO: {t['added_yolo']} | confident YOLO blocked by overlap: {t['yolo_hc_blocked']} "
          f"| removed by filters/NMS: {t['filtered']}")
    print(f"final boxes: {t['final']}  ->  {a.out_labels}")
    print(f"reports: {a.report} (review_queue.csv lists tiles to check first)")
    write_json(res["summary"], f"{a.report}/refine_summary.json")


if __name__ == "__main__":
    main()
