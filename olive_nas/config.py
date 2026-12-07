"""Load nas_config.yaml and resolve paths."""

from __future__ import annotations

from pathlib import Path

import yaml

VERSION = "v9.3 (2026-10-22)"

PATH_KEYS = ("data", "sahi_val_images", "sahi_val_labels", "test_images", "test_labels", "weights_dir", "runs_dir")


def load_config(path: str | Path = "nas_config.yaml") -> dict:
    path = Path(path).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in PATH_KEYS:
        if cfg.get(k):
            p = Path(cfg[k])
            cfg[k] = str(p if p.is_absolute() else (path.parent / p).resolve())
    cfg["_config_path"] = str(path)
    _check_paths(cfg)
    return cfg


def _check_paths(cfg: dict) -> None:
    """Fail at start-up, not after a training run, if a data path is wrong."""
    need = {"data": cfg.get("data")}
    if cfg.get("objective", "tiles") == "sahi":
        need["sahi_val_images"] = cfg.get("sahi_val_images")
        need["test_images"] = cfg.get("test_images")
    missing = [f"  {k}: {v}" for k, v in need.items() if not v or not Path(v).exists()]
    for k in ("sahi_val_images", "test_images"):
        if k in need and need[k] and Path(need[k]).exists():
            labels = cfg.get(k.replace("images", "labels")) or str(Path(need[k]).parent / "labels")
            if not Path(labels).exists():
                missing.append(f"  labels for {k}: {labels}")
    if missing:
        raise SystemExit("These paths in " + cfg["_config_path"] + " do not exist:\n" + "\n".join(missing))


def train_args(cfg: dict, schedule: str = "proxy") -> dict:
    """Ultralytics train() kwargs for the proxy or the full schedule."""
    args = dict(cfg["train"])
    if schedule == "full":
        args.update(cfg.get("full_train", {}))
    elif schedule != "proxy":
        raise ValueError(f"unknown schedule {schedule!r}")
    return args


def num_classes(data_yaml: str | Path) -> int:
    with open(data_yaml) as f:
        d = yaml.safe_load(f)
    names = d.get("names")
    return len(names) if names is not None else int(d["nc"])
