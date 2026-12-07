"""Full pipeline from one YAML file:
  1. YOLO inference on the tiles (skipped for cached tiles)
  2. YOLO vs SAM3 agreement report (+ best-F1 confidence)
  3. refinement -> copy of the labels with the improved version
  4. refined vs SAM3 / refined vs YOLO reports
  5. optional: SAM3, YOLO and refined vs a manual ground-truth subset

  python scripts/run_pipeline.py --config config.example.yaml
"""
import argparse
from pathlib import Path

import yaml

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.config import RefineConfig
from labelrefine.io_yolo import label_path_for, list_images, load_label_dir
from labelrefine.metrics import evaluate
from labelrefine.pipeline import refine_dataset
from labelrefine.report import comparison_markdown, save_eval


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    setup_logging()

    C = yaml.safe_load(Path(a.config).read_text())
    P, I, E = C["paths"], C.get("inference", {}), C.get("evaluation", {})
    img_dir, sam_dir = Path(P["images"]), Path(P["sam_labels"])
    pred_dir, out_dir, rep = Path(P["predictions"]), Path(P["refined_labels"]), Path(P["reports"])
    recursive = P.get("recursive", True)
    iou, conf, ca = E.get("iou", 0.5), E.get("conf", 0.25), not E.get("class_agnostic", False)
    imgs = list_images(img_dir, recursive)

    # 1. inference
    if I.get("weights"):
        from labelrefine.inference import run_yolo
        run_yolo(I["weights"], imgs, img_dir, pred_dir, conf=I.get("conf", 0.05), iou=I.get("iou", 0.6),
                 imgsz=I.get("imgsz", 640), device=I.get("device"), batch=I.get("batch", 16),
                 augment=I.get("augment", False), half=I.get("half", False),
                 overwrite=I.get("overwrite", False))

    # 2. YOLO vs SAM3
    sam, _ = load_label_dir(imgs, img_dir, sam_dir)
    yolo, _ = load_label_dir(imgs, img_dir, pred_dir)
    rows = []
    r = evaluate(sam, yolo, iou, conf, ca)
    save_eval(r, rep / "eval", "yolo_vs_sam3")
    rows.append(("YOLO", "SAM3", r["summary"]))
    best_conf = r["summary"]["best_f1_conf"]
    print(f"YOLO vs SAM3: F1 {r['summary']['f1']:.3f} @ conf {conf} | best F1 {r['summary']['best_f1']:.3f} "
          f"@ conf {best_conf:.2f}")

    # 3. refine
    rc = dict(C.get("refine", {}))
    if rc.get("add_conf") == "auto":
        rc["add_conf"] = max(0.25, float(best_conf))
        print(f"add_conf=auto -> {rc['add_conf']:.2f}")
    cfg = RefineConfig.from_yaml(None, rc)
    res = refine_dataset(img_dir, sam_dir, pred_dir, out_dir, cfg, rep / "refine",
                         viz_n=C.get("viz", 30), recursive=recursive)
    refined = res["refined"]

    # 4. refined vs inputs (agreement / change analysis)
    r = evaluate(sam, refined, iou, 0.0, ca); save_eval(r, rep / "eval", "refined_vs_sam3", plot=False)
    rows.append(("Refined", "SAM3", r["summary"]))
    yolo_thr = {k: v.subset(v.scores >= cfg.add_conf) for k, v in yolo.items()}
    r = evaluate(yolo_thr, refined, iou, 0.0, ca); save_eval(r, rep / "eval", "refined_vs_yolo", plot=False)
    rows.append(("Refined", f"YOLO (conf>={cfg.add_conf:.2f})", r["summary"]))

    # 5. manual ground truth subset
    gt_dir = P.get("gt_labels")
    if gt_dir:
        gt_imgs = [p for p in imgs if label_path_for(p, img_dir, Path(gt_dir)).exists()]
        keys = {str(p.relative_to(img_dir).with_suffix("")) for p in gt_imgs}
        gt, _ = load_label_dir(gt_imgs, img_dir, gt_dir)
        sub = lambda d: {k: v for k, v in d.items() if k in keys}  # noqa: E731
        for name, d, c in [("SAM3", sam, 0.0), ("YOLO", yolo, conf), ("Refined", refined, 0.0)]:
            r = evaluate(gt, sub(d), iou, c, ca)
            save_eval(r, rep / "eval", f"{name.lower()}_vs_gt", plot=(name == "YOLO"))
            rows.append((name, f"manual GT ({len(gt_imgs)} tiles)", r["summary"]))

    md = ("# Label refinement report\n\n"
          f"IoU threshold {iou}; YOLO evaluated at conf {conf}. SAM3 is a pseudo-label: rows with SAM3 "
          "as reference measure agreement, only rows against manual GT measure accuracy.\n\n"
          + comparison_markdown(rows) + "\n")
    (rep / "comparison.md").write_text(md)
    print("\n" + comparison_markdown(rows))
    print(f"\nRefined labels: {out_dir}\nReports: {rep}")


if __name__ == "__main__":
    main()
