"""Search space for the YOLO26 neck/head search.

The backbone is always the stock YOLO26 backbone at a chosen scale (n/s/m), so its
COCO-pretrained weights can be transferred. Everything after the backbone (neck
topology, detection levels, block types, depth, width, downsampling) is searched.

A candidate is a plain dict ("config"). Use `suggest_config` inside an Optuna
objective, `config_key` to identify duplicates, and `BASELINES` for known
reference architectures that are enqueued at the start of every study.
"""

from __future__ import annotations

import hashlib
import json

# ---------------------------------------------------------------------------
# Choices
# ---------------------------------------------------------------------------
SCALES = ["n", "s", "m"]

# Detection levels. P2 = stride 4, P3 = 8, P4 = 16, P5 = 32.
LEVEL_SETS = {
    "P3-P5": [3, 4, 5],  # stock YOLO26 head
    "P2-P5": [2, 3, 4, 5],  # stock YOLO26-P2 head
    "P2-P4": [2, 3, 4],  # P2 head without the stride-32 output
    "P3-P4": [3, 4],  # neither P2 nor P5 (reference models only, see SEARCH_LEVELS)
}
# Level sets the search samples from. Kept unchanged so existing Optuna studies
# stay valid (a categorical parameter cannot change its choices within a study).
SEARCH_LEVELS = ["P3-P5", "P2-P5", "P2-P4"]

# Block operators available in the neck. Keys are the names stored in Optuna.
# Attention operators are excluded from the high-resolution nodes (P2/P3),
# where they are expensive in memory and latency.
OPS_HI_RES = ["c3k2", "c3k2_c3k", "c2f", "c2fcib"]
OPS_LO_RES = ["c3k2", "c3k2_c3k", "c3k2_attn", "c2f", "c2fcib", "a2c2f"]

NECK_REPEATS = [1, 2, 3]
NECK_WIDTH = [0.5, 0.75, 1.0]
DOWNSAMPLE = ["conv", "scdown"]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def suggest_config(trial) -> dict:
    """Sample one candidate from an Optuna trial.

    `op_p5` only exists when P5 is a detection level, so it is a conditional
    parameter (the sampler is created with group=True to handle that).
    """
    cfg = {
        "scale": trial.suggest_categorical("scale", SCALES),
        "levels": trial.suggest_categorical("levels", SEARCH_LEVELS),
        "op_hi": trial.suggest_categorical("op_hi", OPS_HI_RES),
        "op_p4": trial.suggest_categorical("op_p4", OPS_LO_RES),
        "n_td": trial.suggest_categorical("n_td", NECK_REPEATS),
        "n_bu": trial.suggest_categorical("n_bu", NECK_REPEATS),
        "neck_width": trial.suggest_categorical("neck_width", NECK_WIDTH),
        "downsample": trial.suggest_categorical("downsample", DOWNSAMPLE),
    }
    if 5 in LEVEL_SETS[cfg["levels"]]:
        cfg["op_p5"] = trial.suggest_categorical("op_p5", OPS_LO_RES)
    return normalize(cfg)


def normalize(cfg: dict) -> dict:
    """Drop parameters that have no effect, so equal architectures get equal keys."""
    cfg = dict(cfg)
    if 5 not in LEVEL_SETS[cfg["levels"]]:
        cfg.pop("op_p5", None)
    return cfg


def config_key(cfg: dict) -> str:
    """Stable short hash of a config, used for caching results across studies."""
    blob = json.dumps(normalize(cfg), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Reference architectures (all use the YOLO26 backbone)
# ---------------------------------------------------------------------------
def _stock(scale: str, levels: str) -> dict:
    """Stock YOLO26 / YOLO26-P2 neck as configured in Ultralytics."""
    return {
        "scale": scale,
        "levels": levels,
        "op_hi": "c3k2_c3k",
        "op_p4": "c3k2_c3k",
        "op_p5": "c3k2_attn",
        "n_td": 1,
        "n_bu": 1,
        "neck_width": 1.0,
        "downsample": "conv",
    }


BASELINES = {
    # stock Ultralytics models
    "yolo26n": _stock("n", "P3-P5"),
    "yolo26s": _stock("s", "P3-P5"),
    "yolo26m": _stock("m", "P3-P5"),
    "yolo26n-p2": _stock("n", "P2-P5"),
    "yolo26s-p2": _stock("s", "P2-P5"),  # current best model
    "yolo26m-p2": _stock("m", "P2-P5"),
    # YOLO26-s-P2 backbone with necks in the style of other YOLO generations
    "yolo26s-p2_v8neck": {**_stock("s", "P2-P5"), "op_hi": "c2f", "op_p4": "c2f", "op_p5": "c2f"},
    "yolo26s-p2_v10neck": {
        **_stock("s", "P2-P5"),
        "op_hi": "c2fcib",
        "op_p4": "c2fcib",
        "op_p5": "c2fcib",
        "downsample": "scdown",
    },
    "yolo26s-p2_v12neck": {**_stock("s", "P2-P5"), "op_hi": "c3k2", "op_p4": "a2c2f", "op_p5": "a2c2f"},
    # the P2-P4 variant of the current best model
    "yolo26s-p2p4": _stock("s", "P2-P4"),
}
BASELINES = {k: normalize(v) for k, v in BASELINES.items()}

# Extra reference models: usable by pilot.py, rescreen.py, final_eval.py and
# scale_analysis.py, but NOT enqueued into searches. Together with yolo26s,
# yolo26s-p2 and yolo26s-p2p4 they complete a 2x2 ablation: with/without P2 x with/without P5.
EXTRA_REFERENCES = {
    "yolo26s-p3p4": normalize(_stock("s", "P3-P4")),
    "yolo26n-p2p4": normalize(_stock("n", "P2-P4")),
    "yolo26n-p3p4": normalize(_stock("n", "P3-P4")),
}
REFERENCES = {**BASELINES, **EXTRA_REFERENCES}


def to_optuna_params(cfg: dict) -> dict:
    """Config -> parameter dict accepted by `study.enqueue_trial`."""
    return dict(normalize(cfg))


def baseline_name(cfg: dict) -> str | None:
    key = config_key(cfg)
    for name, b in REFERENCES.items():
        if config_key(b) == key:
            return name
    return None
