"""Train and evaluate ONE candidate. Runs in its own process (launched by trial_runner).

Writes into --run-dir:
    model.yaml       generated architecture
    progress.jsonl   one line per epoch with the tile-validation mAP (read by the parent for pruning)
    result.json      final status and metrics

Exit codes: 0 = ok, 3 = CUDA out of memory (parent retries with a smaller batch).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EXIT_OOM = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cfg", required=True, help="candidate config as JSON")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--schedule", default="proxy", choices=["proxy", "full"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--eval", default="val", help="comma-separated: val,test")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    from config import load_config, num_classes, train_args
    from evaluate import evaluate_split
    from weights import seed_backbone
    from yaml_builder import scaled_backbone, write_yaml

    conf = load_config(a.config)
    cand = json.loads(a.cfg)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    progress = run_dir / "progress.jsonl"
    progress.unlink(missing_ok=True)

    yaml_path = write_yaml(cand, run_dir / "model.yaml", nc=num_classes(conf["data"]))
    model = YOLO(str(yaml_path), task="detect")
    _, last_bb = scaled_backbone(cand["scale"])
    seed_backbone(model, cand["scale"], last_bb, conf.get("weights_dir"))

    trained_epoch = {"last": None}

    def on_train_epoch_end(trainer):
        trained_epoch["last"] = trainer.epoch

    def on_fit_epoch_end(trainer):
        # Ultralytics fires this once more after training (final validation of best.pt,
        # logged as epoch N+1). That is not a training epoch: skip it.
        if trainer.epoch != trained_epoch["last"]:
            return
        m = trainer.metrics or {}
        line = {
            "epoch": trainer.epoch + 1,
            "map5095": float(m.get("metrics/mAP50-95(B)", 0.0)),
            "map50": float(m.get("metrics/mAP50(B)", 0.0)),
        }
        with open(progress, "a") as f:
            f.write(json.dumps(line) + "\n")

    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    args = train_args(conf, a.schedule)
    if a.batch:
        args["batch"] = a.batch
    if conf.get("albumentations"):
        from augmentations import build_augmentations

        args["augmentations"] = build_augmentations()
    t0 = time.time()
    try:
        model.train(
            data=conf["data"],
            imgsz=conf["imgsz"],
            device=conf.get("device", 0),
            seed=a.seed,
            project=str(run_dir),
            name="train",
            exist_ok=True,
            plots=False,
            verbose=False,
            **args,
        )
    except torch.cuda.OutOfMemoryError:
        (run_dir / "result.json").write_text(json.dumps({"status": "oom", "batch": args["batch"]}))
        sys.exit(EXIT_OOM)
    train_time = time.time() - t0

    wdir = run_dir / "train" / "weights"
    best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    epochs = [json.loads(l) for l in progress.read_text().splitlines()] if progress.exists() else []

    result = {
        "status": "ok",
        # Ultralytics may already have halved the batch on a first-epoch OOM
        "batch": int(getattr(model.trainer, "batch_size", args["batch"])),
        "epochs_run": len(epochs),
        "tile_val_best_map5095": max((e["map5095"] for e in epochs), default=None),
        "train_time_s": round(train_time, 1),
        "weights": str(best),
    }
    def event(msg: str) -> None:
        with open(progress, "a") as f:
            f.write(json.dumps({"event": msg}) + "\n")

    objective = conf.get("objective", "tiles")
    for split in [x.strip() for x in a.eval.split(",") if x.strip()]:
        how = "SAHI on full images" if objective == "sahi" else "tile split"
        event(f"training finished; evaluating {split} ({how})")
        result[f"eval_{split}"] = evaluate_split(
            best, conf, split, run_dir, progress=lambda i, n, sp=split: event(f"  {sp}: {i}/{n} images"))
    result["objective"] = conf.get("objective", "tiles")

    keep = conf.get("keep_weights", "best")
    if keep in ("best", "none"):
        (wdir / "last.pt").unlink(missing_ok=True)
    if keep == "none":
        best.unlink(missing_ok=True)
        result["weights"] = None
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
