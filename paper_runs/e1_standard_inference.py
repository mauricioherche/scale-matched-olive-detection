"""E1: standard (unsliced) inference for the tile and full-image models, scored with the
same matcher and AP routine as the SAHI evaluation (olive_nas/evaluate_sahi.py).

Standard inference = SAHI get_prediction: the whole image letterboxed to 640, one pass.
This is the same call SAHI makes for its extra full-image pass, so the only difference
from the sliced numbers is the slicing.

Writes outputs/full_vs_tiles/standard_eval/:
    <regime>_s<seed>_<split>.json   one result per checkpoint and split
    table_2x2.csv                   standard and SAHI, mean and std over the available seeds
Missing checkpoints are skipped. Run E2 first so the full-image regime has 3 seeds.
A few minutes in total.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from common import FULL_DIR, NAS, SEEDS, TILE_KEY, TRIALS, versions, write_json
from config import load_config
from evaluate_sahi import IMG_EXT, load_sahi_model, match, read_yolo_labels

OUT = FULL_DIR / "standard_eval"
METRICS = ("map50", "map5095", "precision", "recall", "f1", "ms_per_image")
REGIMES = ("tiles", "full")


def run_dir(regime: str, seed: int) -> Path:
    return TRIALS / TILE_KEY / f"full_s{seed}" if regime == "tiles" else FULL_DIR / f"full_s{seed}"


def evaluate_standard(weights: Path, images: Path, conf_thr: float, imgsz: int, device: str) -> dict:
    """Mirror of evaluate_sahi.evaluate() with get_prediction instead of get_sliced_prediction."""
    from PIL import Image, ImageOps
    from sahi.predict import get_prediction
    from ultralytics.utils.metrics import ap_per_class

    labels = images.parent / "labels"
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    model = load_sahi_model(weights, conf_thr, device, imgsz)
    stats, times = [], []
    for i, f in enumerate(files):
        with Image.open(f) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        w, h = img.size
        t0 = time.perf_counter()
        res = get_prediction(img, model)
        if i > 0:  # first image is warm-up
            times.append(time.perf_counter() - t0)
        preds = res.object_prediction_list
        conf_arr = np.array([p.score.value for p in preds], float)
        order = np.argsort(-conf_arr)
        p_cls = np.array([p.category.id for p in preds], int)[order]
        p_box = np.array([p.bbox.to_xyxy() for p in preds], float).reshape(-1, 4)[order]
        g_cls, g_box = read_yolo_labels(labels / f"{f.stem}.txt", w, h)
        stats.append((match(p_cls, p_box, g_cls, g_box), conf_arr[order], p_cls, g_cls))

    tp = np.concatenate([s[0] for s in stats])
    confs = np.concatenate([s[1] for s in stats])
    pcls = np.concatenate([s[2] for s in stats])
    tcls = np.concatenate([s[3] for s in stats])
    out = {"images": len(files), "instances": int(len(tcls)), "ms_per_image": 1000 * float(np.mean(times))}
    _, _, p, r, f1, ap, *_ = ap_per_class(tp, confs, pcls, tcls)
    return {**out, "map50": float(ap[:, 0].mean()), "map5095": float(ap.mean()),
            "precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f1.mean())}


def summarize(rows: list[dict]) -> list[dict]:
    table = []
    for regime in REGIMES:
        for inference in ("standard", "sahi"):
            for split in ("val", "test"):
                sel = [r for r in rows if (r["regime"], r["inference"], r["split"]) == (regime, inference, split)]
                if not sel:
                    continue
                row = {"regime": regime, "inference": inference, "split": split, "n_seeds": len(sel),
                       "seeds": " ".join(str(r["seed"]) for r in sel)}
                for m in METRICS:
                    v = [r[m] for r in sel if r.get(m) is not None]
                    row[f"{m}_mean"] = round(statistics.mean(v), 4) if v else None
                    row[f"{m}_std"] = round(statistics.stdev(v), 4) if len(v) > 1 else None
                table.append(row)
    return table


def main() -> None:
    conf = load_config(NAS / "nas_config.yaml")
    s, dev = conf["sahi"], conf.get("device", 0)
    device = f"cuda:{dev}" if str(dev).isdigit() else str(dev)
    images = {"val": Path(conf["sahi_val_images"]), "test": Path(conf["test_images"])}
    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            rd = run_dir(regime, seed)
            weights = rd / "train" / "weights" / "best.pt"
            if not weights.exists():
                print(f"missing, skipped: {regime} seed {seed} ({weights})")
                continue
            sahi_res = json.loads((rd / "result.json").read_text())
            for split in ("val", "test"):
                out = OUT / f"{regime}_s{seed}_{split}.json"
                if out.exists():
                    r = json.loads(out.read_text())
                else:
                    print(f"=== {regime} seed {seed} {split}: standard inference", flush=True)
                    r = evaluate_standard(weights, images[split], s["conf"], conf["imgsz"], device)
                    r.update(weights=str(weights), versions=versions())
                    write_json(out, r)
                print(f"    {regime} s{seed} {split}: standard mAP50-95 {r['map5095']:.4f} | "
                      f"SAHI {sahi_res[f'eval_{split}']['map5095']:.4f}")
                rows.append({"regime": regime, "inference": "standard", "split": split, "seed": seed, **r})
                rows.append({"regime": regime, "inference": "sahi", "split": split, "seed": seed,
                             **sahi_res[f"eval_{split}"]})
    table = summarize(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "table_2x2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print("\n" + "\n".join(f"{t['regime']:<6} {t['inference']:<9} {t['split']:<5} n={t['n_seeds']} "
                           f"mAP50 {t['map50_mean']}  mAP50-95 {t['map5095_mean']} ± {t['map5095_std']}"
                           for t in table))
    print("saved", OUT / "table_2x2.csv")


if __name__ == "__main__":
    main()
