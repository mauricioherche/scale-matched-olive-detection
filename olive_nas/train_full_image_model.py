"""Train the full-image counterpart of the NAS tile model (trial 9db45cd24d42, seed 2).

The tile model was trained by train_candidate.py with the "full" schedule. This script runs that
same file, unchanged, so the new model gets exactly the same treatment:
  - the same architecture, regenerated from the trial's config and checked byte for byte
    against the trial's model.yaml;
  - the same COCO backbone seeding (weights.seed_backbone) and Albumentations list;
  - the same Ultralytics arguments (nas_config.yaml: train + full_train), checked against the
    trial's args.yaml before starting; the same seed and imgsz 640.
The ONLY change is the data: the untiled olive_dataset images (datasets/olive_dataset/data_full.yaml),
which Ultralytics resizes to 640, instead of the 640 px tiles of olive_tiles640.

After training, train_candidate evaluates the model with SAHI on olive_dataset valid and test
(the NAS protocol), so result.json can be compared with the tile model's.

Run from this folder:
    python train_full_image_model.py

Output weights: ../outputs/full_vs_tiles/full_s2/train/weights/best.pt
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRIAL = ROOT / "outputs" / "olive_nas" / "trials" / "9db45cd24d42" / "full_s2"
DATA_FULL = ROOT / "datasets" / "olive_dataset" / "data_full.yaml"
RUN_DIR = ROOT / "outputs" / "full_vs_tiles" / "full_s2"
EXIT_OOM = 3
CHECK_KEYS = ["epochs", "patience", "batch", "optimizer", "lr0", "momentum", "warmup_epochs", "warmup_bias_lr",
              "amp", "workers", "hsv_v", "cache"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", default=str(TRIAL), help="Run folder of the tile model (model.yaml, train/args.yaml).")
    ap.add_argument("--data", default=str(DATA_FULL), help="Data YAML of the untiled images.")
    ap.add_argument("--run-dir", default=str(RUN_DIR), help="Where the new model is written.")
    ap.add_argument("--eval", default="val,test", help="SAHI evaluation after training ('' to skip).")
    ap.add_argument("--dry-run", action="store_true", help="Run every check, print the command, do not train.")
    ap.add_argument("--force", action="store_true", help="Train even if a hyper-parameter differs from the trial.")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from config import load_config, train_args
    from yaml_builder import write_yaml

    trial, run_dir, data = Path(a.trial), Path(a.run_dir), Path(a.data)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. architecture: the candidate config in the trial's model.yaml header, regenerated and compared
    trial_yaml = (trial / "model.yaml").read_text()
    header = next(l for l in trial_yaml.splitlines() if l.startswith("# config:"))
    cand = ast.literal_eval(header.split("config:", 1)[1].strip())
    check = write_yaml(cand, run_dir / "_check_model.yaml", nc=1)
    if check.read_text() != trial_yaml:
        sys.exit(f"The regenerated architecture differs from {trial / 'model.yaml'}; not training.")
    check.unlink()
    print(f"architecture: {cand} (identical to the trial)")

    # 2. hyper-parameters: nas_config.yaml with only `data` changed, compared with the trial's args.yaml
    targs = yaml.safe_load(open(trial / "train" / "args.yaml", encoding="utf-8"))
    cfg = yaml.safe_load(open(HERE / "nas_config.yaml", encoding="utf-8"))
    cfg["data"] = str(data).replace("\\", "/")
    out_cfg = HERE / "nas_config_fullimages.yaml"
    with open(out_cfg, "w", encoding="utf-8") as f:
        f.write("# Copy of nas_config.yaml written by train_full_image_model.py; only `data` differs.\n")
        yaml.safe_dump(cfg, f, sort_keys=False)
    conf = load_config(out_cfg)
    args = train_args(conf, "full")
    diffs = [f"  {k}: trial {targs.get(k)!r} vs now {args.get(k)!r}" for k in CHECK_KEYS
             if k in args and str(args.get(k)) != str(targs.get(k))]
    if int(conf["imgsz"]) != int(targs["imgsz"]):
        diffs.append(f"  imgsz: trial {targs['imgsz']} vs now {conf['imgsz']}")
    seed = int(targs["seed"])
    if diffs:
        print("Hyper-parameters that differ from the trial:\n" + "\n".join(diffs))
        if not a.force:
            sys.exit("Not training (use --force to train anyway).")
    print(f"hyper-parameters: {json.dumps({k: args.get(k) for k in CHECK_KEYS})}, imgsz {conf['imgsz']}, seed {seed}")
    print(f"albumentations: {conf.get('albumentations')} | data: {conf['data']}")

    # 3. train with the NAS's own train_candidate.py (OOM: halve the batch, as trial_runner does)
    batch = int(args["batch"])
    while True:
        cmd = [sys.executable, str(HERE / "train_candidate.py"), "--config", str(out_cfg), "--cfg", json.dumps(cand),
               "--run-dir", str(run_dir), "--schedule", "full", "--seed", str(seed), "--eval", a.eval]
        if batch != int(args["batch"]):
            cmd += ["--batch", str(batch)]
        print("running:", " ".join(cmd))
        if a.dry_run:
            return
        rc = subprocess.call(cmd, cwd=str(HERE))
        if rc == EXIT_OOM and batch > int(conf.get("min_batch", 4)):
            batch //= 2
            print(f"CUDA out of memory: retrying with batch {batch} (the trial used {args['batch']})")
            continue
        break
    if rc != 0:
        sys.exit(f"train_candidate.py failed with exit code {rc}")
    res = json.loads((run_dir / "result.json").read_text())
    print(json.dumps(res, indent=2))
    print(f"\nWeights: {res.get('weights')}")


if __name__ == "__main__":
    main()
