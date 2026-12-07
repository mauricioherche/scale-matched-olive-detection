# Full images -> Roboflow

Extract this add-on into the existing `olive_label_refine` folder (it only adds files).

New files
```
labelrefine/tiling.py           slice full images into overlapping tiles + manifest.json
labelrefine/sam3_infer.py       SAM3 text-prompt segmentation on tiles (ultralytics or meta backend)
labelrefine/stitch.py           tile boxes -> full image, merge duplicates from overlapping tiles
labelrefine/export_roboflow.py  Roboflow folder (YOLO or COCO, bbox or polygon) + previews
scripts/make_tiles.py           step 1 alone
scripts/run_sam3.py             step 3 alone
scripts/stitch_to_full.py       steps 5 and 6 alone
scripts/full_image_pipeline.py  everything
config.full_images.yaml
```

Run
```
pip install -U ultralytics
python scripts/full_image_pipeline.py --config config.full_images.yaml
```

Work folder (`work_dir`)
```
tiles/images, tiles/manifest.json      tiles and their offsets
pred_yolo/, pred_sam3/                 cached predictions per tile (re-runs skip them)
labels_refined_tiles/                  merged labels per tile
full_labels/                           merged labels on the full images
reports/previews/                      full images with boxes coloured by decision
reports/full_images.csv                counts per image
reports/refine_tiles/review_queue.csv  tiles where YOLO and SAM3 disagree most
```
Upload `roboflow_dir` to Roboflow (drag the whole folder).
