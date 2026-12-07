"""labelrefine: compare SAM3 pseudo-labels with YOLO predictions on image tiles
and write an improved copy of the labels.

Modules can be used on their own:
    boxes      -> IoU, NMS, Soft-NMS, Weighted Boxes Fusion (numpy only)
    io_yolo    -> read/write YOLO txt labels (bbox or polygon), image listing
    inference  -> Ultralytics YOLO inference and multi-model ensembling
    matching   -> greedy and Hungarian box matching
    metrics    -> P/R/F1, AP50, AP50:95, count errors, confidence sweep
    filters    -> size, cluster-box, nested-box and border-sliver filters
    fusion     -> per-image SAM3 + YOLO label refinement
    visualize  -> overlays for manual spot checks
"""

__version__ = "0.1.0"
