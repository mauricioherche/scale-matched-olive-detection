"""Dataset-level orchestration: refine a whole folder of SAM3 labels with YOLO predictions."""
from __future__ import annotations

import logging
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .boxes import box_area
from .config import RefineConfig
from .fusion import STAT_KEYS, refine_image
from .io_yolo import (image_key, image_size, label_path_for, list_images, load_label_dir,
                      write_yolo_label)
from .report import write_csv, write_json
from .visualize import draw_comparison

log = logging.getLogger(__name__)

COPY_ALONG = ("classes.txt", "notes.json", "data.yaml", "dataset.yaml")


def _check_paths(sam_dir: Path, out_dir: Path):
    if sam_dir.resolve() == out_dir.resolve():
        raise ValueError("Output label folder must differ from the SAM3 label folder (originals stay untouched).")
    if out_dir.resolve().is_relative_to(sam_dir.resolve()):
        raise ValueError("Output label folder must not be inside the SAM3 label folder.")


def refine_dataset(image_dir, sam_dir, pred_dir, out_label_dir, cfg: RefineConfig,
                   report_dir, viz_n: int = 30, recursive: bool = True) -> dict:
    image_dir, sam_dir, pred_dir = Path(image_dir), Path(sam_dir), Path(pred_dir)
    out_label_dir, report_dir = Path(out_label_dir), Path(report_dir)
    _check_paths(sam_dir, out_label_dir)

    imgs = list_images(image_dir, recursive)
    if not imgs:
        raise FileNotFoundError(f"No images in {image_dir}")
    sam, sam_fmts = load_label_dir(imgs, image_dir, sam_dir, source="sam")
    yolo, yolo_fmts = load_label_dir(imgs, image_dir, pred_dir, source="yolo")

    fmt_count = Counter(sam_fmts.values())
    n_missing_pred = sum(1 for f in yolo_fmts.values() if f == "missing")
    log.info("%d images | SAM3 label formats %s | %d images without YOLO prediction file",
             len(imgs), dict(fmt_count), n_missing_pred)
    if n_missing_pred:
        log.warning("Run inference first for all images; missing predictions are treated as empty.")

    out_fmt = cfg.output_format
    if out_fmt == "auto":
        out_fmt = "polygon" if fmt_count.get("polygon", 0) > fmt_count.get("bbox", 0) else "bbox"
    log.info("Writing refined labels as %s to %s", out_fmt, out_label_dir)

    all_areas = np.concatenate([box_area(d.boxes) for d in sam.values()] or [np.zeros(0)])
    median_area = float(np.median(all_areas)) if len(all_areas) else None

    refined, rows, dropped_rows, cache = {}, [], [], {}
    totals = Counter()
    for p in imgs:
        k = image_key(p, image_dir)
        w, h = image_size(p)
        out, st, dropped = refine_image(sam[k], yolo[k], w, h, cfg, median_area)
        write_yolo_label(label_path_for(p, image_dir, out_label_dir), out, w, h, fmt=out_fmt,
                         write_score=cfg.write_scores)
        refined[k] = out
        uncertain = st["sam_only"] + st["sam_only_dropped"] + st["added_yolo"] + st["yolo_hc_blocked"]
        st_row = dict(image=k, sam_format=sam_fmts[k], **{x: st.get(x, 0) for x in STAT_KEYS},
                      mean_match_iou=st["mean_match_iou"], n_uncertain=uncertain,
                      disagreement=uncertain / max(1, st["final"] + st["sam_only_dropped"]))
        rows.append(st_row)
        totals.update({x: st.get(x, 0) for x in STAT_KEYS})
        for d in dropped:
            dropped_rows.append(dict(image=k, **d))
        cache[k] = (p, dropped)

    for name in COPY_ALONG:
        if (sam_dir / name).exists():
            shutil.copy2(sam_dir / name, out_label_dir / name)

    queue = sorted(rows, key=lambda r: (-r["disagreement"], -r["n_uncertain"]))
    write_csv(rows, report_dir / "refine_per_image.csv")
    write_csv(dropped_rows, report_dir / "removed_boxes.csv")
    write_csv([dict(rank=i + 1, image=r["image"], disagreement=r["disagreement"],
                    n_uncertain=r["n_uncertain"], final=r["final"]) for i, r in enumerate(queue)],
              report_dir / "review_queue.csv")
    summary = dict(n_images=len(imgs), output_format=out_fmt, sam_formats=dict(fmt_count),
                   images_without_prediction=n_missing_pred, sam_median_box_area_px=median_area,
                   totals=dict(totals), config=cfg.to_dict(),
                   output_labels=str(out_label_dir))
    write_json(summary, report_dir / "refine_summary.json")

    for r in queue[:viz_n]:
        if r["n_uncertain"] == 0 and r["filtered"] == 0:
            continue
        p, dropped = cache[r["image"]]
        draw_comparison(p, sam[r["image"]], yolo[r["image"]], refined[r["image"]], dropped,
                        report_dir / "viz" / (r["image"].replace("/", "__") + ".jpg"),
                        yolo_min_conf=cfg.add_conf)
    return dict(refined=refined, sam=sam, yolo=yolo, summary=summary, images=imgs)
