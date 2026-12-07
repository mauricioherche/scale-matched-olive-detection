# olive_label_refine

Refine SAM3 pseudo-labels of image tiles with a trained YOLO model, and write an
improved **copy** of the labels (the SAM3 folder is never modified).

```
labelrefine/            importable modules (use any of them on its own)
  boxes.py              IoU / IoA, NMS, Soft-NMS, Weighted Boxes Fusion (numpy only)
  io_yolo.py            YOLO txt read/write (bbox, bbox+conf, polygon, polygon+conf)
  inference.py          Ultralytics inference cached to txt, multi-model WBF ensemble
  matching.py           greedy (COCO-style) and Hungarian matching
  metrics.py            P/R/F1, AP50, AP50:95, mean IoU, count MAE/bias, conf sweep
  filters.py            size, border sliver, group (cluster) box, partial (nested) box
  fusion.py             per-image SAM3 + YOLO decision rules
  pipeline.py           folder-level refinement + reports + review queue
  visualize.py          side-by-side overlays (inputs | decisions)
  report.py             JSON / CSV / curves / markdown table
  config.py             every threshold, overridable from YAML
scripts/
  run_inference.py      1. predict tiles (once, low conf)
  evaluate.py           2. any label folder vs any reference folder
  refine_labels.py      3. write the refined copy
  run_pipeline.py       all steps from one YAML
tests/make_synthetic.py synthetic tiles to test everything without data/GPU
config.example.yaml
```

## Install
```
pip install ultralytics numpy scipy pillow pyyaml matplotlib tqdm
```
Only `run_inference.py` needs Ultralytics; the rest runs on CPU with numpy/scipy.

## Data layout
Label folders mirror the image folder (sub-folders allowed):
```
tiles/images/tree3/DJI_0012_r0_c1.jpg
tiles/labels_sam3/tree3/DJI_0012_r0_c1.txt     # bbox or polygon, normalized
```
A tile without a SAM3 txt is treated as "SAM3 found nothing" (YOLO can still add objects).

## Quick start
```
# everything at once (edit paths first)
python scripts/run_pipeline.py --config config.example.yaml

# or step by step
python scripts/run_inference.py --images tiles/images --weights best.pt --out tiles/pred_yolo --conf 0.05 --device 0
python scripts/evaluate.py      --images tiles/images --ref tiles/labels_sam3 --pred tiles/pred_yolo --name yolo_vs_sam3
python scripts/refine_labels.py --images tiles/images --sam tiles/labels_sam3 --pred tiles/pred_yolo \
                                --out-labels tiles/labels_refined --config config.example.yaml --set add_conf=0.55
```
Run inference once at a low confidence; all thresholds are applied afterwards, so you can
re-run the refinement with different settings in seconds.

## Decision rules (per tile)
1. **Clean each source**: size/aspect limits, thin boxes cut by the tile border, SAM3 self-NMS
   (duplicate masks), YOLO NMS or Soft-NMS, **group boxes** (a box containing >= 2 clearly smaller
   boxes from either source: SAM3 often segments a whole bunch), **partial boxes** (a box mostly inside
   another of comparable size: highlight or half-fruit masks).
2. **Match SAM3 <-> YOLO** one-to-one with the Hungarian algorithm (IoU >= `match_iou`).
   - matched: confirmed object; geometry from SAM3 (default, tighter), YOLO, or WBF of both.
   - SAM3 only: `keep` (default), keep only if a weak YOLO box overlaps (`supported`), or `drop`.
   - YOLO only: added when conf >= `add_conf` and it does not overlap an existing box.
3. **Final NMS** with priority confirmed > SAM3-only > YOLO-added, then the group/partial filters again.

Polygons are preserved for SAM3 objects; objects added from YOLO are written as rectangles
(as 4-point polygons when the output format is polygon).

## Outputs
```
<refined_labels>/...                    the improved copy (+ classes.txt / data.yaml copied along)
<reports>/comparison.md                 table of all evaluations
<reports>/eval/<name>/                  summary.json, per_image.csv, conf_sweep.csv, curves.png
<reports>/refine/refine_per_image.csv   per tile: matched, SAM3-only, added, removed, final
<reports>/refine/removed_boxes.csv      every removed box with stage and reason
<reports>/refine/review_queue.csv       tiles sorted by disagreement: check these first
<reports>/refine/viz/                   overlays of the most uncertain tiles
```

## How to tune it (and how not to fool yourself)
- Rows with SAM3 as reference measure **agreement**, not accuracy. To know whether the refined labels
  are better, manually correct ~10 to 20 tiles (pick some from the top of `review_queue.csv` and some at
  random), put them in `gt_labels`, and compare SAM3 vs YOLO vs refined against them.
- Tune `add_conf`, `sam_only_policy` and `geometry` on that subset. `add_conf: auto` uses the best-F1
  confidence of YOLO vs SAM3 as a starting point.
- If YOLO was trained on images that are now being labelled, its confirmations are optimistic. Prefer
  a model trained on other images (no leakage) when the refined labels are meant for a new training set.
- Tiles are processed independently. An olive cut by an overlapping tile border appears in both tiles; if
  you later merge tiles back into the full image, run NMS on the merged boxes.

## Test without data
```
python tests/make_synthetic.py /tmp/syn      # images, gt, labels_sam3 (polygons), pred
```
then point a copy of the config at those folders (remove `inference.weights`).
