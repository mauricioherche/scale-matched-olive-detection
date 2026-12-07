"""E9a: build the blinded error audit on the test frames.

For each model, SAHI predictions (paper protocol) are matched to the labels at IoU 0.5 and kept at
the confidence that maximises F1. Only errors are kept: false positives (detection without a label,
drawn in red) and false negatives (label without a detection, drawn in cyan). Correct detections are
never shown. A random sample of each error type and model is cut into crops, shuffled and numbered,
so the crops do not reveal which model produced them.

    python e9a_make_audit.py
    python e9a_make_audit.py --per-type 40 --seed 1 --overlays

Output (--out, default outputs/error_audit):
    crops/        001.jpg, 002.jpg, ...   the crops to review
    audit.csv     id;type;verdict;note    fill in the verdict column (semicolon-separated, opens in Excel)
    key.csv       which model, frame, box and automatic flag each id belongs to (do not open before reviewing)
    run.json      thresholds, precision, recall, F1, error counts and flags per model
    README.txt    the verdict codes
    overlays/     only with --overlays: full frames with all false positives and negatives per model
Verdict codes: 1 = a real olive, 2 = cannot tell, 3 = not an olive.
Seed 1 by default: seed-0 checkpoints helped pre-label the test frames.
Environment: the same one as the other runs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import FULL_DIR, NAS, OUTPUTS, ROOT, TILE_KEY, TRIALS, versions
from config import load_config
from error_audit import FN_COLOR, FP_COLOR, best_f1_threshold, classify, error_crop, greedy_match, overlay, sahi_predict
from evaluate_sahi import load_sahi_model, read_yolo_labels
from newtest_io import list_images, open_rgb

README = """Error audit: how to fill in audit.csv

Each crop shows one error of a detector on the test frames, numbered in the top-left corner.
  red box   false positive: the model detected something that has no label
  cyan box  false negative: a labelled olive the model did not detect
  white     other labelled olives near the error (for context)

Write one code in the verdict column of audit.csv for every id:
  1  a real olive        (red: an olive missing from the labels; cyan: a clear olive the model missed)
  2  cannot tell
  3  not an olive        (red: background, leaf, branch; cyan: the label itself is wrong)
The note column is optional. Do not open key.csv before you finish.
Then run: python e9b_score_audit.py
"""


def default_models(seed: int) -> dict[str, Path]:
    return {
        "tile-trained": TRIALS / TILE_KEY / f"full_s{seed}" / "train" / "weights" / "best.pt",
        "full-image": FULL_DIR / f"full_s{seed}" / "train" / "weights" / "best.pt",
    }


def collect_errors(name: str, weights: Path, files: list[Path], labels_dir: Path, conf: dict, device: str) -> tuple[list, dict]:
    s = conf["sahi"]
    model = load_sahi_model(weights, s["conf"], device, conf["imgsz"])
    per_image, scores, tps, n_labels = [], [], [], 0
    print(f"=== {name}: SAHI on {len(files)} test frames ({weights})", flush=True)
    for f in files:
        img = open_rgb(f)
        boxes, sc = sahi_predict(model, img, s)
        _, g = read_yolo_labels(labels_dir / f"{f.stem}.txt", *img.size)
        m = greedy_match(boxes, g)
        per_image.append((f, boxes, sc, m, g))
        scores.append(sc)
        tps.append(m >= 0)
        n_labels += len(g)
    del model
    op = best_f1_threshold(scores, tps, n_labels)
    errors = []
    for f, boxes, sc, m, g in per_image:
        fps, fns = classify(boxes, sc, m, g, op["threshold"])
        for e in fps + fns:
            errors.append({**e, "model": name, "image": f.name})
    count = lambda t, fl=None: sum(1 for e in errors if e["type"] == t and (fl is None or e["flag"] == fl))
    stats = {**op, "labels": n_labels, "false_positives": count("FP"), "false_negatives": count("FN"),
             "fp_flags": {fl: count("FP", fl) for fl in ("isolated", "near_label", "duplicate")},
             "fn_flags": {fl: count("FN", fl) for fl in ("missed", "near_detection")}, "weights": str(weights)}
    print(f"    threshold {op['threshold']:.3f}: P {op['precision']:.3f} R {op['recall']:.3f} F1 {op['f1']:.3f} | "
          f"{stats['false_positives']} FP {stats['fp_flags']}, {stats['false_negatives']} FN {stats['fn_flags']}")
    return errors, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, default=ROOT / "datasets" / "test_heldout", help="test folder (images/, labels/)")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "error_audit", help="output folder")
    ap.add_argument("--seed", type=int, default=1, help="training seed of the default models (default 1)")
    ap.add_argument("--model", nargs="*", default=[], metavar="NAME=WEIGHTS", help="replace the default models")
    ap.add_argument("--per-type", type=int, default=40, help="crops per error type and model (default 40)")
    ap.add_argument("--rng", type=int, default=0, help="random seed of the sampling")
    ap.add_argument("--size", type=int, default=256, help="crop size in pixels")
    ap.add_argument("--context", type=float, default=4.0, help="crop side as a multiple of the box size")
    ap.add_argument("--overlays", action="store_true", help="also write full frames with all errors per model")
    a = ap.parse_args()

    if (a.out / "audit.csv").exists():
        raise SystemExit(f"{a.out / 'audit.csv'} already exists and may hold your answers; choose a new --out")
    models = default_models(a.seed)
    if a.model:
        models = {}
        for item in a.model:
            n, sep, p = item.partition("=")
            if not sep:
                raise SystemExit(f"--model expects NAME=WEIGHTS, got {item!r}")
            models[n] = Path(p)
    missing = [f"{n}: {p}" for n, p in models.items() if not p.exists()]
    if missing:
        raise SystemExit("weights not found:\n  " + "\n  ".join(missing))

    conf = load_config(NAS / "nas_config.yaml")
    dev = conf.get("device", 0)
    device = f"cuda:{dev}" if str(dev).isdigit() else str(dev)
    files = list_images(a.test / "images")
    if not files:
        raise SystemExit(f"no images in {a.test / 'images'}")

    errors, stats = [], {}
    for name, w in models.items():
        e, st = collect_errors(name, w, files, a.test / "labels", conf, device)
        errors += e
        stats[name] = st

    rng = np.random.default_rng(a.rng)
    sample = []
    for name in models:
        for t in ("FP", "FN"):
            pool = [e for e in errors if e["model"] == name and e["type"] == t]
            pick = rng.choice(len(pool), size=min(a.per_type, len(pool)), replace=False) if pool else []
            sample += [pool[i] for i in pick]
    order = rng.permutation(len(sample))
    sample = [sample[i] for i in order]
    for i, e in enumerate(sample, 1):
        e["id"] = i

    crops = a.out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    by_image: dict[str, list[dict]] = {}
    for e in sample:
        by_image.setdefault(e["image"], []).append(e)
    for image, items in by_image.items():
        img = open_rgb(a.test / "images" / image)
        _, g = read_yolo_labels(a.test / "labels" / f"{Path(image).stem}.txt", *img.size)
        for e in items:
            color = FP_COLOR if e["type"] == "FP" else FN_COLOR
            error_crop(img, e["box"], g, color, e["id"], a.size, a.context,
                       skip_label=e.get("label_index")).save(crops / f"{e['id']:03d}.jpg", quality=95)

    with open(a.out / "audit.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["id", "type", "verdict", "note"])
        for e in sample:
            w.writerow([e["id"], "FP (red)" if e["type"] == "FP" else "FN (cyan)", "", ""])
    with open(a.out / "key.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["id", "model", "type", "flag", "image", "score", "x1", "y1", "x2", "y2"])
        for e in sorted(sample, key=lambda e: e["id"]):
            sc = "" if e["score"] is None else f"{e['score']:.4f}"
            w.writerow([e["id"], e["model"], e["type"], e["flag"], e["image"], sc,
                        *[f"{float(v):.1f}" for v in e["box"]]])
    (a.out / "README.txt").write_text(README, encoding="utf-8")
    (a.out / "run.json").write_text(json.dumps({
        "test": str(a.test), "seed": a.seed, "per_type": a.per_type, "rng": a.rng, "models": stats,
        "sampled": len(sample), "versions": versions()}, indent=2))

    if a.overlays:
        ov = a.out / "overlays"
        ov.mkdir(exist_ok=True)
        for name in models:
            for f in files:
                fps = [e for e in errors if e["model"] == name and e["image"] == f.name and e["type"] == "FP"]
                fns = [e for e in errors if e["model"] == name and e["image"] == f.name and e["type"] == "FN"]
                overlay(open_rgb(f), fps, fns).save(ov / f"{name}__{f.stem}.jpg", quality=90)

    print(f"\n{len(sample)} crops in {crops}")
    print(f"fill in the verdict column of {a.out / 'audit.csv'} (1 real olive, 2 cannot tell, 3 not an olive)")
    print("then run: python e9b_score_audit.py")


if __name__ == "__main__":
    main()
