"""Shared paths and helpers for the Paper Olive runs (E1 to E3).

Importing this module puts olive_nas on sys.path, so its modules (config, evaluate,
evaluate_sahi, augmentations) are used unchanged.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(os.environ.get("OLIVE_ROOT", Path(__file__).resolve().parents[1]))
NAS = ROOT / "olive_nas"
OUTPUTS = ROOT / "outputs"
TRIALS = OUTPUTS / "olive_nas" / "trials"
FULL_DIR = OUTPUTS / "full_vs_tiles"
TILE_KEY = "9db45cd24d42"  # YOLO26n-P3P4, the selected model
SEEDS = (0, 1, 2)
DATASET = "olive dataset (tiles: olive_tiles640)"

if str(NAS) not in sys.path:
    sys.path.insert(0, str(NAS))


def versions() -> dict:
    """Software, hardware and dataset version, written next to every result."""
    out = {}
    for pkg in ("ultralytics", "torch", "sahi", "optuna", "albumentations"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    try:
        import torch

        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["gpu"] = None
    out["python"] = platform.python_version()
    out["dataset"] = DATASET
    return out


def done(run_dir: Path) -> bool:
    """True if the run finished and was evaluated on test (so it can be skipped)."""
    f = run_dir / "result.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return r.get("status") == "ok" and "eval_test" in r


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
