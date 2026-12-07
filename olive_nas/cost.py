"""Cost of a candidate, computed before any training."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path


def model_cost(yaml_path: str | Path, imgsz: int = 640) -> dict:
    """GFLOPs (at `imgsz`), parameter count and layer count of a model YAML.

    Built on CPU; takes a second or two.
    """
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops

    with contextlib.redirect_stdout(io.StringIO()):
        model = DetectionModel(str(yaml_path), verbose=False)
    params = sum(p.numel() for p in model.parameters())
    gflops = get_flops(model, imgsz=imgsz)
    return {"gflops": float(gflops), "params": int(params), "layers": len(list(model.modules()))}
