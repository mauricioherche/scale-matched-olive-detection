"""E2: seeds 0 and 1 of the full-image model (YOLO26n-P3P4 trained on untiled images).

Same procedure as olive_nas/train_full_image_model.py, which only runs the trial's seed 2:
the trial's architecture and nas_config_fullimages.yaml (nas_config.yaml with only `data`
changed), trained and evaluated (SAHI on full valid + test images) by train_candidate.py,
unchanged. On CUDA out of memory the batch is halved, as in the NAS.

Output: outputs/full_vs_tiles/full_s0, full_s1 (train/, result.json, versions.json).
About 15 minutes per seed on the laptop.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys

from common import FULL_DIR, NAS, TILE_KEY, TRIALS, done, versions, write_json

CFG = NAS / "nas_config_fullimages.yaml"
EXIT_OOM = 3
BATCH, MIN_BATCH = 16, 4


def trial_config() -> dict:
    """Architecture config from the header of the tile model's model.yaml."""
    text = (TRIALS / TILE_KEY / "full_s2" / "model.yaml").read_text()
    header = next(line for line in text.splitlines() if line.startswith("# config:"))
    return ast.literal_eval(header.split("config:", 1)[1].strip())


def train_seed(cand: dict, seed: int) -> None:
    run = FULL_DIR / f"full_s{seed}"
    if done(run):
        print(f"seed {seed}: already done, skipping ({run})")
        return
    batch = BATCH
    while True:
        cmd = [sys.executable, str(NAS / "train_candidate.py"), "--config", str(CFG), "--cfg", json.dumps(cand),
               "--run-dir", str(run), "--schedule", "full", "--seed", str(seed), "--eval", "val,test"]
        if batch != BATCH:
            cmd += ["--batch", str(batch)]
        print(f"\n=== seed {seed}, batch {batch}", flush=True)
        rc = subprocess.call(cmd, cwd=str(NAS))
        if rc == EXIT_OOM and batch > MIN_BATCH:
            batch //= 2
            continue
        break
    if rc != 0:
        sys.exit(f"seed {seed}: train_candidate.py failed with exit code {rc}")
    write_json(run / "versions.json", versions())
    r = json.loads((run / "result.json").read_text())
    print(f"seed {seed}: SAHI mAP50-95 val {r['eval_val']['map5095']:.4f}, test {r['eval_test']['map5095']:.4f}")


def main() -> None:
    cand = trial_config()
    print(f"architecture: {cand}")
    for seed in (0, 1):
        train_seed(cand, seed)


if __name__ == "__main__":
    main()
