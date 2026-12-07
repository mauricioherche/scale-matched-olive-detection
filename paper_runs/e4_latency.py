"""E4: network latency of the final models (plain inference, without the SAHI library overhead).

Two operating points, fp16, fused models, CUDA-event timing:
    batch 1   one 640 x 640 input (one tile, or standard inference of a whole image)
    batch 19  the 18 slices + full-image pass of one 2720 x 1530 frame (the network part of sliced inference)
Inputs are real 640 x 640 validation tiles. Only the network forward pass is timed (no decoding,
letterbox, NMS or merging). YOLO26 runs in the one-to-many output mode used in the evaluation.
Models are measured in interleaved rounds (random order per round) to spread thermal drift.
Reported: median and p95 over all timed iterations.

Run with the laptop on AC power, in its performance mode, with other GPU programs closed.
Pass the mode with --power-mode so it is logged.

    python e4_latency.py --power-mode "AC, Windows Best performance"
    python e4_latency.py --dry-run          # only list models and inputs

Output: outputs/latency/latency.csv, latency_raw.json, versions.json. A few minutes.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from common import NAS, OUTPUTS, TRIALS, versions, write_json
from config import load_config

OUT = OUTPUTS / "latency"
SUMMARY = OUTPUTS / "olive_nas" / "final" / "summary.csv"
YOLO12S_RUN = OUTPUTS / "yolo12s_tiles" / "full_s0"
BATCHES = {1: 200, 19: 100}  # batch size -> timed iterations per round
WARMUP = 30
ROUNDS = 3
IMGSZ = 640


def model_list() -> list[dict]:
    """The 10 finalists (seed-0 checkpoints) + YOLO12s, with their GFLOPs and parameters."""
    out = []
    for r in csv.DictReader(open(SUMMARY)):
        out.append({"name": r["name"] or f"searched_{r['key']}", "key": r["key"], "gflops": float(r["gflops"]),
                    "params": int(r["params"]), "weights": TRIALS / r["key"] / "full_s0" / "train" / "weights" / "best.pt"})
    y12 = json.loads((YOLO12S_RUN / "result.json").read_text())
    out.append({"name": "yolo12s", "key": "yolo12s", "gflops": y12["gflops"], "params": y12["params"],
                "weights": YOLO12S_RUN / "train" / "weights" / "best.pt"})
    return out


def tile_files(n: int) -> list[Path]:
    """The first n validation tiles that are exactly 640 x 640."""
    from PIL import Image

    conf = load_config(NAS / "nas_config.yaml")
    tile_dir = Path(conf["data"]).parent / "valid" / "images"
    files = []
    for f in sorted(tile_dir.iterdir()):
        with Image.open(f) as im:
            if im.size == (IMGSZ, IMGSZ):
                files.append(f)
        if len(files) == n:
            return files
    raise SystemExit(f"only {len(files)} tiles of {IMGSZ} px in {tile_dir}")


def load_inputs(files: list[Path], device):
    import torch
    from PIL import Image

    arrs = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()
    return x.to(device).half().div(255)


def load_model(weights: Path, device):
    from ultralytics import YOLO

    m = YOLO(str(weights)).model
    head = m.model[-1]
    if hasattr(head, "end2end"):
        head.end2end = False  # one-to-many output, as in the evaluation (set before fuse)
    if hasattr(m, "end2end"):
        m.end2end = False
    m = m.fuse(verbose=False)
    return m.to(device).eval().half()


def time_forward(model, x, iters: int) -> list[float]:
    import torch

    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    return times


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power-mode", default="not recorded", help="logged with the results")
    ap.add_argument("--dry-run", action="store_true", help="list models and inputs, no timing")
    a = ap.parse_args()

    models = model_list()
    files = tile_files(max(BATCHES))
    missing = [m["name"] for m in models if not Path(m["weights"]).exists()]
    print(f"{len(models)} models, {len(files)} input tiles ({files[0].name} ...)")
    for m in models:
        print(f"  {m['name']:<26} {m['gflops']:6.2f} GFLOPs  {m['params'] / 1e6:5.2f} M  {Path(m['weights']).exists()}")
    if missing:
        raise SystemExit(f"missing weights: {missing}")
    if a.dry_run:
        return

    import torch

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    x_all = load_inputs(files, device)
    inputs = {b: x_all[:b] for b in BATCHES}
    loaded = {m["name"]: load_model(Path(m["weights"]), device) for m in models}

    raw = {(m["name"], b): [] for m in models for b in BATCHES}
    rng = random.Random(0)
    for rnd in range(ROUNDS):
        order = list(loaded)
        rng.shuffle(order)
        print(f"\n=== round {rnd + 1}/{ROUNDS}", flush=True)
        for name in order:
            for b, iters in BATCHES.items():
                t = time_forward(loaded[name], inputs[b], iters)
                raw[(name, b)] += t
                print(f"  {name:<26} batch {b:>2}: median {np.median(t):7.2f} ms", flush=True)

    rows = []
    for m in models:
        for b in BATCHES:
            t = np.array(raw[(m["name"], b)])
            med = float(np.median(t))
            rows.append({"model": m["name"], "key": m["key"], "gflops": m["gflops"], "params": m["params"],
                         "batch": b, "precision": "fp16", "iterations": len(t),
                         "median_ms": round(med, 3), "p95_ms": round(float(np.percentile(t, 95)), 3),
                         "mean_ms": round(float(t.mean()), 3), "per_input_ms": round(med / b, 3),
                         "throughput_per_s": round(1000 * b / med, 1)})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "latency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_json(OUT / "latency_raw.json", {f"{k[0]}|batch{k[1]}": v for k, v in raw.items()})
    write_json(OUT / "versions.json", {**versions(), "power_mode": a.power_mode, "rounds": ROUNDS,
                                        "warmup": WARMUP, "iterations": BATCHES, "imgsz": IMGSZ,
                                        "inputs": [p.name for p in files]})
    print(f"\n{'model':<26} {'GFLOPs':>7} {'b1 ms':>8} {'b19 ms':>8} {'frames/s':>9}")
    for m in models:
        r1 = next(r for r in rows if r["model"] == m["name"] and r["batch"] == 1)
        r19 = next(r for r in rows if r["model"] == m["name"] and r["batch"] == 19)
        print(f"{m['name']:<26} {m['gflops']:7.2f} {r1['median_ms']:8.2f} {r19['median_ms']:8.2f} {r19['throughput_per_s'] / 19:9.1f}")
    print("saved", OUT / "latency.csv")


if __name__ == "__main__":
    main()
