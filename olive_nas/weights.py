"""Backbone-only weight transfer from the COCO-pretrained YOLO26 checkpoints.

Every candidate (baselines included) gets exactly the same initialization: the
pretrained backbone of its scale, and a randomly initialized neck and head.
This keeps comparisons fair: no candidate gets an accidental head-start from
neck tensors that happen to match a checkpoint key and shape.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import torch

_LAYER_RE = re.compile(r"^model\.(\d+)\.")


def backbone_state_dict(scale: str, last_backbone_idx: int, weights_dir: str | Path | None = None) -> dict:
    """State dict of the pretrained yolo26{scale}.pt, restricted to backbone layers."""
    from ultralytics.nn.tasks import load_checkpoint

    name = f"yolo26{scale}.pt"
    local = Path(weights_dir) / name if weights_dir else None
    # a bare name makes Ultralytics download the official checkpoint if needed
    model, _ = load_checkpoint(str(local) if local and local.exists() else name)
    sd = model.float().state_dict()
    out = {}
    for k, v in sd.items():
        m = _LAYER_RE.match(k)
        if m and int(m.group(1)) <= last_backbone_idx:
            out[k] = v
    return out


def seed_backbone(yolo, scale: str, last_backbone_idx: int, weights_dir: str | Path | None = None) -> int:
    """Load the pretrained backbone into an Ultralytics `YOLO` object built from YAML.

    Returns the number of tensors transferred. Raises if any backbone tensor is
    missing or has a different shape (that would mean the YAML backbone drifted
    from the stock one).
    """
    src = backbone_state_dict(scale, last_backbone_idx, weights_dir)
    dst = yolo.model.state_dict()
    bad = [k for k, v in src.items() if k not in dst or dst[k].shape != v.shape]
    if bad:
        raise RuntimeError(f"backbone mismatch for {len(bad)} tensors, e.g. {bad[:3]}")

    # Load into a copy and hand it to YOLO.load(), so that YOLO.train() seeds the
    # trainer's model from these weights (it only does so after a load()).
    donor = copy.deepcopy(yolo.model)
    donor.load_state_dict(src, strict=False)
    yolo.load(donor)
    return len(src)


def count_backbone_params_equal(yolo, scale: str, last_backbone_idx: int, weights_dir=None) -> bool:
    """Sanity helper: True if the model's backbone equals the pretrained one."""
    src = backbone_state_dict(scale, last_backbone_idx, weights_dir)
    dst = yolo.model.state_dict()
    return all(torch.equal(dst[k].float().cpu(), v.cpu()) for k, v in src.items())
