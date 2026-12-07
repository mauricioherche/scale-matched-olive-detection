"""What do the P2 (stride 4) and P5 (stride 32) outputs actually do on the olive tiles?

Two analyses, both in NETWORK-INPUT pixels (after the resize Ultralytics applies,
which is none for full 640x640 tiles):

1. boxes: object-size statistics of the labels and, for each stride, how many
   grid points fall inside each object. YOLO26's label assigner only considers
   grid points whose centre lies inside the object box, so an object with 0
   points at a stride cannot be learned by that output at all.

       python scale_analysis.py boxes --split train,val

2. heads: run trained models on tiles and record which output level (stride)
   produced every final detection, how many of those are correct (IoU >= 0.5),
   and which level found the objects of each size. With several models it also
   prints recall per object size, averaged over seeds, for each architecture.

       python scale_analysis.py heads --weights path/to/best.pt --split val
       python scale_analysis.py heads --archs yolo26s yolo26s-p2 yolo26s-p2p4 --seeds 3

Results go to <runs_dir>/scale_analysis/. Uses the tile dataset from nas_config.yaml.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import VERSION, load_config
from evaluate_sahi import box_iou, read_yolo_labels

STRIDES = (4, 8, 16, 32)
SIZE_BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 1e9)]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def bin_name(lo, hi):
    return f">={lo:g}px" if hi >= 1e9 else f"{lo:g}-{hi:g}px"


def size_bin(s: float) -> str:
    for lo, hi in SIZE_BINS:
        if lo <= s < hi:
            return bin_name(lo, hi)
    return bin_name(*SIZE_BINS[-1])


def split_images(data_yaml: str, split: str) -> list[Path]:
    from ultralytics.data.utils import check_det_dataset

    d = check_det_dataset(data_yaml)
    entries = d[split] if isinstance(d[split], list) else [d[split]]
    files = []
    for e in entries:
        p = Path(e)
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    return files


def label_path(img: Path) -> Path:
    from ultralytics.data.utils import img2label_paths

    return Path(img2label_paths([str(img)])[0])


# Small-target-aware assignment (STAL, YOLO26; ultralytics/utils/tal.py, select_candidates_in_gts):
# box sides shorter than the model's second stride are enlarged to that length about the box centre,
# for candidate selection only. Second stride = 8 px with a P2 output, 16 px when the finest level is P3.
STAL_MIN_SIDE = {4: 8, 8: 16, 16: 16, 32: 16}


def stal_box(box: np.ndarray, min_side: float) -> np.ndarray:
    """The box the assigner uses: sides below min_side enlarged to min_side, same centre."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, min_side), max(y2 - y1, min_side)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def points_inside(box: np.ndarray, stride: int, min_side: float | None = None) -> int:
    """Grid points (cell centres at (k + 0.5) * stride) inside an xyxy box (the STAL box if min_side)."""
    if min_side:
        box = stal_box(np.asarray(box, float), min_side)
    x1, y1, x2, y2 = box / stride - 0.5
    nx = max(0, int(np.floor(x2)) - int(np.ceil(x1)) + 1)
    ny = max(0, int(np.floor(y2)) - int(np.ceil(y1)) + 1)
    return nx * ny


def input_scale(w: int, h: int, imgsz: int) -> float:
    """Ultralytics resizes so that the long side equals imgsz."""
    return imgsz / max(w, h)


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- boxes
def cmd_boxes(conf: dict, a, out: Path) -> None:
    from PIL import Image

    imgsz = conf["imgsz"]
    for split in a.split.split(","):
        files = split_images(conf["data"], split)
        sizes, pts = [], {s: [] for s in STRIDES}
        rescaled = 0
        for f in files:
            with Image.open(f) as im:
                w, h = im.size
            r = input_scale(w, h, imgsz)
            rescaled += abs(r - 1) > 1e-6
            _, boxes = read_yolo_labels(label_path(f), w, h)
            for b in boxes * r:
                sizes.append(float(np.sqrt(max(b[2] - b[0], 0) * max(b[3] - b[1], 0))))
                for s in STRIDES:
                    pts[s].append(points_inside(b, s, None if a.raw else STAL_MIN_SIDE[s]))
        sizes = np.array(sizes)
        if len(sizes) == 0:
            print(f"{split}: no labels found")
            continue

        print(f"\n=== {split}: {len(files)} tiles, {len(sizes)} objects, "
              f"{rescaled} tiles rescaled to the network input (the rest enter at native resolution)")
        q = np.percentile(sizes, [5, 25, 50, 75, 95])
        print("object size sqrt(w*h) in input px:  "
              + "  ".join(f"p{p}={v:.1f}" for p, v in zip((5, 25, 50, 75, 95), q)))
        rows = []
        cnt = Counter(size_bin(s) for s in sizes)
        print(f"{'size':>11} {'objects':>8} {'share':>6}")
        for lo, hi in SIZE_BINS:
            n = cnt.get(bin_name(lo, hi), 0)
            print(f"{bin_name(lo, hi):>11} {n:>8} {n / len(sizes):6.1%}")
            rows.append({"split": split, "kind": "size_bin", "name": bin_name(lo, hi), "objects": n,
                         "share": round(n / len(sizes), 4)})
        print(f"\n{'stride':>6} {'level':>5} {'mean pts/obj':>12} {'objects with 0 pts':>19} {'with <=1 pt':>12}")
        for s, lvl in zip(STRIDES, ("P2", "P3", "P4", "P5")):
            p = np.array(pts[s])
            zero, le1 = float((p == 0).mean()), float((p <= 1).mean())
            print(f"{s:>6} {lvl:>5} {p.mean():12.1f} {zero:19.1%} {le1:12.1%}")
            rows.append({"split": split, "kind": "stride", "name": f"{lvl} (stride {s})",
                         "mean_points_per_object": round(float(p.mean()), 2),
                         "share_zero_points": round(zero, 4), "share_le1_point": round(le1, 4)})
        rows.append({"split": split, "kind": "summary", "name": "tiles", "objects": len(sizes),
                     "tiles": len(files), "tiles_rescaled": rescaled,
                     **{f"size_p{p}": round(float(v), 2) for p, v in zip((5, 25, 50, 75, 95), q)}})
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
        write_csv([{k: r.get(k, "") for k in keys} for r in rows], out / f"boxes_{split}{'_raw' if a.raw else ''}.csv")
    print("\nsaved to", out)


# --------------------------------------------------------------------------- heads
def letterbox(img, imgsz: int):
    """Resize long side to imgsz (Ultralytics rule), pad bottom/right to imgsz x imgsz."""
    from PIL import Image

    w, h = img.size
    r = input_scale(w, h, imgsz)
    if abs(r - 1) > 1e-6:
        img = img.resize((round(w * r), round(h * r)), Image.BILINEAR)
    canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
    canvas.paste(img, (0, 0))
    return np.asarray(canvas), r


def weights_label(weights: str) -> tuple[str, str, str]:
    """(architecture name or key, run folder, file tag) from .../trials/<key>/<run>/train/weights/best.pt."""
    from search_space import REFERENCES as BASELINES, config_key

    p = Path(weights).resolve()
    try:
        key, run = p.parents[3].name, p.parents[2].name
    except IndexError:
        return p.stem, "", p.stem
    names = {config_key(c): n for n, c in BASELINES.items()}
    return names.get(key, key), run, f"{key}_{run}"


def resolve_weights(conf: dict, archs: list[str], seeds: int) -> list[str]:
    from search_space import REFERENCES as BASELINES, config_key

    out = []
    for name in archs:
        key = config_key(BASELINES[name]) if name in BASELINES else name
        for seed in range(seeds):
            w = Path(conf["runs_dir"]) / "trials" / key / f"proxy_s{seed}" / "train" / "weights" / "best.pt"
            if w.exists():
                out.append(str(w))
            else:
                print(f"  missing, skipped: {w}")
    return out


def cmd_heads(conf: dict, a, out: Path) -> None:
    weights = list(a.weights or []) + resolve_weights(conf, a.archs or [], a.seeds)
    if not weights:
        raise SystemExit("give --weights and/or --archs")
    results = [heads_one(conf, w, a, out) for w in weights]
    if len(results) > 1:
        compare_heads(results, out, a.split)


def compare_heads(results: list[dict], out: Path, split: str) -> None:
    """Mean (and std over seeds) recall per olive size, per architecture."""
    by_arch = defaultdict(list)
    for r in results:
        by_arch[r["arch"]].append(r)
    bins = [bin_name(lo, hi) for lo, hi in SIZE_BINS]
    bins = [b for b in bins if any(r["objects"].get(b, 0) for r in results)]
    print(f"\n=== comparison on {split} (recall = share of olives found, IoU >= 0.5, mean ± std over runs)")
    print(f"{'architecture':<22} {'runs':>4} {'recall':>13} {'precision':>13}  " + "  ".join(f"{b:>13}" for b in bins))
    rows = []
    for arch, rs in by_arch.items():
        def ms(v):
            v = np.array(v, float)
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
        rec, prec = ms([r["recall"] for r in rs]), ms([r["precision"] for r in rs])
        per_bin = {b: ms([r["found_total"].get(b, 0) / max(r["objects"].get(b, 0), 1) for r in rs]) for b in bins}
        print(f"{arch:<22} {len(rs):>4} {rec[0]:7.3f}±{rec[1]:.3f} {prec[0]:7.3f}±{prec[1]:.3f}  "
              + "  ".join(f"{per_bin[b][0]:7.3f}±{per_bin[b][1]:.3f}" for b in bins))
        row = {"architecture": arch, "runs": len(rs), "recall_mean": round(rec[0], 4), "recall_std": round(rec[1], 4),
               "precision_mean": round(prec[0], 4), "precision_std": round(prec[1], 4)}
        for b in bins:
            row[f"recall_{b}_mean"], row[f"recall_{b}_std"] = round(per_bin[b][0], 4), round(per_bin[b][1], 4)
        rows.append(row)
    print(f"\nobjects per size range: " + ", ".join(f"{b}: {results[0]['objects'].get(b, 0)}" for b in bins))
    write_csv(rows, out / f"heads_compare_{split}.csv")
    print("saved", out / f"heads_compare_{split}.csv")


def heads_one(conf: dict, weights: str, a, out: Path) -> dict:
    import torch
    from PIL import Image, ImageOps
    from ultralytics import YOLO
    from ultralytics.utils.nms import non_max_suppression

    imgsz = conf["imgsz"]
    dev = conf.get("device", 0)
    device = torch.device(f"cuda:{dev}" if str(dev).isdigit() and torch.cuda.is_available() else
                          ("cpu" if str(dev).isdigit() else str(dev)))
    arch, run, tag = weights_label(weights)
    print(f"\n##### {arch} {run}: {weights}")
    model = YOLO(weights).model.float().eval().to(device)
    model.end2end = False  # Ultralytics' default inference (nms=None): one-to-many head + NMS, as SAHI uses it
    head = model.model[-1]
    strides = [int(s) for s in head.stride.tolist()]
    names = [f"P{int(np.log2(s))} (stride {s})" for s in strides]
    print(f"model outputs: {', '.join(names)}  | default inference (one-to-many head + NMS iou {a.iou}) "
          f"| conf >= {a.conf}")

    det = Counter()                     # detections per level
    tp = Counter()                      # correct detections per level
    found = defaultdict(Counter)        # size bin -> level -> GT objects found
    n_gt_bin = Counter()
    files = split_images(conf["data"], a.split)
    for i, f in enumerate(files):
        with Image.open(f) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        w, h = img.size
        arr, r = letterbox(img, imgsz)
        x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.no_grad():
            y, preds = model(x)
            sizes = [fm.shape[2] * fm.shape[3] for fm in preds["one2many"]["feats"]]
            res, keep = non_max_suppression(y, conf_thres=a.conf, iou_thres=a.iou, max_det=300, return_idxs=True)
        boxes = res[0][:, :4].cpu().numpy()                 # xyxy in input px, sorted by confidence
        level = np.searchsorted(np.cumsum(sizes), keep[0].cpu().numpy(), side="right")

        _, gt = read_yolo_labels(label_path(f), w, h)
        gt = gt * r
        gt_size = np.sqrt(np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(gt[:, 3] - gt[:, 1], 0, None))
        for s in gt_size:
            n_gt_bin[size_bin(s)] += 1
        # greedy matching at IoU 0.5, detections already sorted by confidence
        iou = box_iou(gt, boxes) if len(gt) and len(boxes) else np.zeros((len(gt), len(boxes)))
        taken = np.zeros(len(gt), bool)
        for j in range(len(boxes)):
            det[level[j]] += 1
            if len(gt) == 0:
                continue
            cand = np.where(taken, 0, iou[:, j])
            g = int(cand.argmax())
            if cand[g] >= 0.5:
                taken[g] = True
                tp[level[j]] += 1
                found[size_bin(gt_size[g])][level[j]] += 1
        if (i + 1) % max(1, len(files) // 10) == 0:
            print(f"  {i + 1}/{len(files)} tiles", flush=True)

    n_det, n_tp, n_gt = sum(det.values()), sum(tp.values()), sum(n_gt_bin.values())
    print(f"\n{a.split}: {len(files)} tiles, {n_gt} objects, {n_det} detections, {n_tp} correct "
          f"(recall {n_tp / max(n_gt, 1):.3f}, precision {n_tp / max(n_det, 1):.3f})")
    print(f"\n{'output':>16} {'detections':>11} {'share':>6} {'correct':>8} {'share of correct':>17} {'precision':>9}")
    rows = []
    for li, nm in enumerate(names):
        d, t = det[li], tp[li]
        print(f"{nm:>16} {d:>11} {d / max(n_det, 1):6.1%} {t:>8} {t / max(n_tp, 1):17.1%} "
              f"{(t / d if d else float('nan')):9.3f}")
        rows.append({"kind": "level", "name": nm, "detections": d, "share_detections": round(d / max(n_det, 1), 4),
                     "correct": t, "share_correct": round(t / max(n_tp, 1), 4),
                     "precision": round(t / d, 4) if d else ""})

    print(f"\nWhich output found the objects of each size (share of found objects in that size range):")
    print(f"{'size':>11} {'objects':>8} {'found':>6}  " + "  ".join(f"{nm.split()[0]:>6}" for nm in names))
    for lo, hi in SIZE_BINS:
        b = bin_name(lo, hi)
        tot = sum(found[b].values())
        shares = [found[b][li] / tot if tot else 0.0 for li in range(len(names))]
        print(f"{b:>11} {n_gt_bin[b]:>8} {tot:>6}  " + "  ".join(f"{s:6.1%}" for s in shares))
        rows.append({"kind": "size_bin", "name": b, "objects": n_gt_bin[b], "found": tot,
                     **{f"share_{nm.split()[0]}": round(s, 4) for nm, s in zip(names, shares)}})
    keys = []
    for r_ in rows:
        keys += [k for k in r_ if k not in keys]
    write_csv([{k: r_.get(k, "") for k in keys} for r_ in rows], out / f"heads_{a.split}_{tag}_conf{a.conf:g}.csv")
    print("\nsaved to", out)
    return {"arch": arch, "run": run, "recall": n_tp / max(n_gt, 1), "precision": n_tp / max(n_det, 1),
            "objects": dict(n_gt_bin), "found_total": {b: sum(found[b].values()) for b in found},
            "share_correct": {nm: tp[li] / max(n_tp, 1) for li, nm in enumerate(names)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="nas_config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boxes")
    b.add_argument("--split", default="train,val", help="comma-separated: train,val,test")
    b.add_argument("--raw", action="store_true", help="count grid points in the raw boxes (no STAL enlargement)")
    h = sub.add_parser("heads")
    h.add_argument("--weights", nargs="*", default=[], help="one or more best.pt files")
    h.add_argument("--archs", nargs="*", default=[],
                   help="architecture names (e.g. yolo26s yolo26s-p2) or keys; uses their proxy runs")
    h.add_argument("--seeds", type=int, default=3, help="with --archs: proxy seeds 0..N-1")
    h.add_argument("--split", default="val")
    h.add_argument("--conf", type=float, default=0.25, help="confidence threshold for counting detections")
    h.add_argument("--iou", type=float, default=0.7, help="NMS IoU (Ultralytics predict default)")
    a = ap.parse_args()
    print(f"olive_nas {VERSION}")
    conf = load_config(a.config)
    out = Path(conf["runs_dir"]) / "scale_analysis"
    out.mkdir(parents=True, exist_ok=True)
    {"boxes": cmd_boxes, "heads": cmd_heads}[a.cmd](conf, a, out)


if __name__ == "__main__":
    main()
