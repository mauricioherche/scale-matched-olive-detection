"""Turn a search-space config into an Ultralytics model YAML.

The generated YAML is "flattened": channel counts and repeats are written as
absolute values (depth_multiple = width_multiple = 1, no `scales` block). The
backbone is copied from the YOLO26 YAML shipped with the installed Ultralytics
package and scaled exactly the way Ultralytics' parse_model would scale it, so
its layer indices, names and tensor shapes are identical to the pretrained
yolo26{n,s,m}.pt checkpoints. That is what makes backbone weight transfer work.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

from search_space import LEVEL_SETS, normalize

ATTENTION_OPS = {"c3k2_attn", "a2c2f"}
BACKBONE_FEATURES = {2: 2, 3: 4, 4: 6, 5: 10}  # level -> backbone layer index (YOLO26)
NECK_BASE_CHANNELS = {2: 128, 3: 256, 4: 512, 5: 1024}  # before width scaling (YOLO26 values)


def _stock_yaml(name: str = "yolo26.yaml") -> dict:
    import ultralytics

    path = Path(ultralytics.__file__).parent / "cfg" / "models" / "26" / name
    with open(path) as f:
        return yaml.safe_load(f)


def _ceil_to(x: float, multiple: int) -> int:
    return int(math.ceil(x / multiple) * multiple)


def _make_divisible(x: float, divisor: int = 8) -> int:
    # same rounding as ultralytics.utils.ops.make_divisible
    return int(math.ceil(x / divisor) * divisor)


def scaled_backbone(scale: str) -> tuple[list, int]:
    """Stock YOLO26 backbone at `scale`, with absolute channels and repeats.

    Returns (layers, index_of_last_backbone_layer).
    """
    d = _stock_yaml()
    depth, width, max_ch = d["scales"][scale]
    layers = []
    for f, n, m, args in copy.deepcopy(d["backbone"]):
        n_eff = max(round(n * depth), 1) if n > 1 else n
        if m in {"Conv", "C3k2", "SPPF", "C2PSA"}:
            args[0] = _make_divisible(min(args[0], max_ch) * width, 8)
        if m == "C3k2" and scale in {"m", "l", "x"}:
            # parse_model forces c3k=True for C3k2 at m/l/x scales
            args = [args[0], True, *args[2:]] if len(args) > 1 else [args[0], True]
        layers.append([f, n_eff, m, args])
    return layers, len(layers) - 1


def _neck_channels(level: int, scale: str, neck_width: float, op: str) -> int:
    _, width, max_ch = _stock_yaml()["scales"][scale]
    c = min(NECK_BASE_CHANNELS[level], max_ch) * width * neck_width
    # attention blocks need hidden channels (c/2) divisible by 32
    return _ceil_to(c, 64) if op in ATTENTION_OPS else _make_divisible(c, 8)


def _block(op: str, c: int, n: int, frm: int = -1) -> list:
    if op == "c3k2":
        return [frm, n, "C3k2", [c, False]]
    if op == "c3k2_c3k":
        return [frm, n, "C3k2", [c, True]]
    if op == "c3k2_attn":
        return [frm, n, "C3k2", [c, True, 0.5, True]]
    if op == "c2f":
        return [frm, n, "C2f", [c]]
    if op == "c2fcib":
        return [frm, n, "C2fCIB", [c, True]]
    if op == "a2c2f":
        return [frm, n, "A2C2f", [c, True, 1]]
    raise ValueError(f"unknown op {op!r}")


def _op_for(level: int, cfg: dict) -> str:
    if level <= 3:
        return cfg["op_hi"]
    if level == 4:
        return cfg["op_p4"]
    return cfg["op_p5"]


def build_model_dict(cfg: dict, nc: int = 1) -> dict:
    """Full Ultralytics model dict for a config."""
    cfg = normalize(cfg)
    scale, levels = cfg["scale"], LEVEL_SETS[cfg["levels"]]
    backbone, last_bb = scaled_backbone(scale)
    lo, hi = min(levels), max(levels)

    head = []
    idx = last_bb  # index of the most recent layer

    def add(layer):
        nonlocal idx
        head.append(layer)
        idx += 1
        return idx

    # top-down path: P5 (end of backbone) -> lowest level
    td = {5: last_bb}
    for lvl in range(4, lo - 1, -1):
        op = _op_for(lvl, cfg)
        add([-1, 1, "nn.Upsample", [None, 2, "nearest"]])
        add([[-1, BACKBONE_FEATURES[lvl]], 1, "Concat", [1]])
        td[lvl] = add(_block(op, _neck_channels(lvl, scale, cfg["neck_width"], op), cfg["n_td"]))

    # bottom-up path: lowest level -> highest detected level
    out = {lo: td[lo]}
    for lvl in range(lo + 1, hi + 1):
        op = _op_for(lvl, cfg)
        prev_op = _op_for(lvl - 1, cfg)
        c_down = _neck_channels(lvl - 1, scale, cfg["neck_width"], prev_op)
        down = "Conv" if cfg["downsample"] == "conv" else "SCDown"
        add([-1, 1, down, [c_down, 3, 2]])
        add([[-1, td[lvl]], 1, "Concat", [1]])
        out[lvl] = add(_block(op, _neck_channels(lvl, scale, cfg["neck_width"], op), cfg["n_bu"]))

    head.append([[out[l] for l in levels], 1, "Detect", ["nc"]])

    return {
        "nc": nc,
        "end2end": True,
        "reg_max": 1,
        "depth_multiple": 1.0,
        "width_multiple": 1.0,
        "backbone": backbone,
        "head": head,
    }


def write_yaml(cfg: dict, path: str | Path, nc: int = 1) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# generated by olive_nas.yaml_builder\n# config: {normalize(cfg)}\n")
        yaml.safe_dump(build_model_dict(cfg, nc), f, sort_keys=False, default_flow_style=None)
    return path
