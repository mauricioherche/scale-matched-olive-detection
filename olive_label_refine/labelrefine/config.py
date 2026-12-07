"""All tunable parameters in one place. Override any field from a YAML file."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class RefineConfig:
    # ---- general
    class_aware: bool = True            # match only boxes of the same class
    class_source: str = "sam"           # class of a matched pair when class_aware=False: sam | yolo

    # ---- YOLO predictions pre-processing
    yolo_min_conf: float = 0.05         # predictions below this are ignored completely
    yolo_suppression: str = "nms"       # nms | soft_nms | none (applied again on the cached predictions)
    yolo_nms_iou: float = 0.6
    soft_nms_sigma: float = 0.5

    # ---- SAM3 labels pre-processing
    sam_min_score: float = 0.0          # only used if SAM3 txt files carry a score column
    sam_nms_iou: float = 0.7            # remove SAM3 duplicates (same fruit segmented twice)

    # ---- matching SAM3 <-> YOLO
    match_iou: float = 0.5
    geometry: str = "sam"               # box kept for matched pairs: sam | yolo | wbf
    sam_weight: float = 1.0             # WBF weights when geometry == wbf
    yolo_weight: float = 1.0

    # ---- SAM3-only boxes (no YOLO match)
    sam_only_policy: str = "keep"       # keep | supported | drop
    support_conf: float = 0.10          # a weak YOLO box with conf >= this ...
    support_iou: float = 0.30           # ... and IoU >= this counts as support

    # ---- YOLO-only boxes (objects SAM3 missed)
    add_yolo: bool = True
    add_conf: float = 0.50              # minimum YOLO confidence to add a missed object
    add_max_iou: float = 0.30           # do not add if it overlaps an existing box more than this
    add_max_ioa: float = 0.60           # ... or lies inside an existing box more than this

    # ---- final de-duplication
    final_suppression: str = "nms"      # nms | none
    final_iou: float = 0.5

    # ---- geometric filters (applied to both sources and to the final set)
    min_side_px: float = 3
    min_area_px: float = 16
    max_area_frac: float = 0.25         # of the tile area
    max_aspect: float = 4.0
    use_border_filter: bool = True
    border_margin_px: float = 2
    border_min_side_px: float = 6
    use_cluster_filter: bool = True
    cluster_contain_thr: float = 0.85
    cluster_min_children: int = 2
    cluster_max_area_ratio: float = 0.6  # a child must be at most this fraction of the group box
    use_nested_filter: bool = True
    nested_contain_thr: float = 0.90
    nested_max_area_ratio: float = 0.6  # partial mask: between min and max fraction of the bigger box
    nested_min_area_ratio: float = 0.15
    size_outlier_hi: float = 8.0        # x dataset median area of SAM3 boxes
    size_outlier_lo: float = 8.0
    drop_size_outliers: bool = False    # False = only flag them in the report

    # ---- output
    output_format: str = "auto"         # auto (same as SAM3 input) | bbox | polygon
    write_scores: bool = False          # append a confidence column (not for training labels)

    @classmethod
    def from_yaml(cls, path=None, overrides: dict | None = None) -> "RefineConfig":
        data = {}
        if path:
            data = yaml.safe_load(Path(path).read_text()) or {}
            data = data.get("refine", data)
        data.update(overrides or {})
        if data.get("add_conf") == "auto":   # resolved by run_pipeline.py; standalone fallback
            logging.getLogger(__name__).warning("add_conf=auto only works in run_pipeline.py; using 0.5")
            data["add_conf"] = 0.5
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"Unknown refine options: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)
