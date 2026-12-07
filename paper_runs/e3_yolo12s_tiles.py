"""E3: YOLO12s baseline on the tile dataset (no NAS), same recipe as the YOLO26 final runs.

COCO-pretrained yolo12s.pt (whole model, downloaded on first use), the train + full_train
arguments of nas_config.yaml (pinned AdamW lr 0.002, 300 epochs, patience 50, batch 16),
the same Albumentations list, seeds 0 to 2. Each run is scored with the SAHI protocol on
the full validation and test images (olive_nas/evaluate.py), like the NAS final evaluation.
GFLOPs and parameters are computed as in olive_nas/cost.py, with nc = 1.

Output: outputs/yolo12s_tiles/full_s<seed>/ (train/, result.json, versions.json).
Probably 30 to 60 minutes per seed on the laptop.
"""

from __future__ import annotations

import contextlib
import csv
import io
import time

from common import NAS, OUTPUTS, SEEDS, done, versions, write_json
from config import load_config, train_args
from evaluate import evaluate_split

OUT = OUTPUTS / "yolo12s_tiles"
MODEL = "yolo12s"


def model_cost(imgsz: int) -> dict:
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops

    with contextlib.redirect_stdout(io.StringIO()):
        m = DetectionModel(f"{MODEL}.yaml", nc=1, verbose=False)
    return {"gflops": round(float(get_flops(m, imgsz=imgsz)), 2), "params": int(sum(p.numel() for p in m.parameters()))}


def train_seed(conf: dict, seed: int) -> None:
    from ultralytics import YOLO

    run = OUT / f"full_s{seed}"
    if done(run):
        print(f"seed {seed}: already done, skipping ({run})")
        return
    args = train_args(conf, "full")
    if conf.get("albumentations"):
        from augmentations import build_augmentations

        args["augmentations"] = build_augmentations()
    print(f"\n=== {MODEL} seed {seed}", flush=True)
    t0 = time.time()
    YOLO(f"{MODEL}.pt").train(data=conf["data"], imgsz=conf["imgsz"], device=conf.get("device", 0), seed=seed,
                              project=str(run), name="train", exist_ok=True, plots=False, verbose=False, **args)
    train_time = round(time.time() - t0, 1)
    best = run / "train" / "weights" / "best.pt"
    with open(run / "train" / "results.csv") as f:
        epochs = sum(1 for _ in csv.DictReader(f))
    result = {"status": "ok", "model": MODEL, "seed": seed, "epochs_run": epochs, "train_time_s": train_time,
              "weights": str(best), **model_cost(conf["imgsz"])}
    for split in ("val", "test"):
        print(f"    evaluating {split} (SAHI on full images)", flush=True)
        result[f"eval_{split}"] = evaluate_split(best, conf, split, run)
    write_json(run / "result.json", result)
    write_json(run / "versions.json", versions())
    print(f"seed {seed}: SAHI mAP50-95 val {result['eval_val']['map5095']:.4f}, "
          f"test {result['eval_test']['map5095']:.4f} ({epochs} epochs, {train_time / 60:.0f} min)")


def main() -> None:
    conf = load_config(NAS / "nas_config.yaml")
    for seed in SEEDS:
        train_seed(conf, seed)


if __name__ == "__main__":
    main()
