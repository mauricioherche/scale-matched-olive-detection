"""Score trained weights on the validation or test set, with the objective chosen in the config.

objective: tiles -> Ultralytics val on the `val` / `test` split of the tile data YAML
objective: sahi  -> SAHI on full images (sahi_val_images / test_images)

Both return the same keys: map50, map5095, precision, recall, f1, ms_per_image, images, instances.
"""

from __future__ import annotations

from pathlib import Path


def evaluate_split(weights: str | Path, conf: dict, split: str, out_dir: str | Path | None = None,
                   progress=None) -> dict:
    if split not in ("val", "test"):
        raise ValueError(split)
    if conf.get("objective", "tiles") == "sahi":
        return _sahi(weights, conf, split, progress)
    return _tiles(weights, conf, split, out_dir)


def _tiles(weights, conf, split, out_dir) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(
        data=conf["data"],
        split=split,
        imgsz=conf["imgsz"],
        batch=conf["train"].get("batch", 16),
        device=conf.get("device", 0),
        workers=conf["train"].get("workers", 4),
        plots=False,
        verbose=False,
        project=str(out_dir) if out_dir else None,
        name=f"eval_{split}",
        exist_ok=True,
    )
    p, r = float(m.box.mp), float(m.box.mr)
    return {
        "map50": float(m.box.map50),
        "map5095": float(m.box.map),
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "ms_per_image": float(m.speed.get("inference", 0.0)),
        "images": int(getattr(m, "seen", 0)) or None,
        "instances": int(m.nt_per_class.sum()) if getattr(m, "nt_per_class", None) is not None else None,
    }


def _sahi(weights, conf, split, progress=None) -> dict:
    from evaluate_sahi import evaluate

    img_key, lbl_key = ("sahi_val_images", "sahi_val_labels") if split == "val" else ("test_images", "test_labels")
    if not conf.get(img_key):
        raise ValueError(f"objective is 'sahi' but {img_key} is not set in the config")
    s, dev = conf["sahi"], conf.get("device", 0)
    return evaluate(
        weights, conf[img_key], conf.get(lbl_key),
        slice_size=s["slice_size"], overlap=s["overlap"], full_image_pass=s["full_image_pass"],
        postprocess=s["postprocess"], match_metric=s["match_metric"], match_threshold=s["match_threshold"],
        conf=s["conf"], imgsz=conf["imgsz"],
        device=f"cuda:{dev}" if str(dev).isdigit() else str(dev), slice_batch=s["slice_batch"], progress=progress,
    )
