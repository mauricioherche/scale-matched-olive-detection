"""Stitch tile labels (e.g. the refined ones) back to the full images and export for Roboflow.

  python scripts/stitch_to_full.py --tiles-root ../full_images_work/tiles \
      --labels ../full_images_work/labels_refined_tiles \
      --full-labels ../full_images_work/full_labels --roboflow ../datasets/roboflow_upload \
      --classes olive --format yolo --geometry bbox
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.export_roboflow import draw_preview, export
from labelrefine.io_yolo import read_yolo_label, write_yolo_label
from labelrefine.stitch import stitch_image
from labelrefine.tiling import load_manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles-root", required=True, help="folder with manifest.json and images/")
    ap.add_argument("--labels", required=True, help="tile label folder to stitch")
    ap.add_argument("--full-labels", required=True, help="output: YOLO labels of the full images")
    ap.add_argument("--roboflow", default=None, help="output: Roboflow upload folder")
    ap.add_argument("--classes", nargs="+", default=["olive"])
    ap.add_argument("--format", default="yolo", choices=["yolo", "coco"])
    ap.add_argument("--geometry", default="bbox", choices=["bbox", "polygon"])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--ios", type=float, default=0.7)
    ap.add_argument("--edge-margin", type=float, default=4)
    ap.add_argument("--previews", default=None, help="folder for preview images")
    a = ap.parse_args()
    setup_logging()

    man = load_manifest(a.tiles_root)
    full = {}
    for key, info in man["images"].items():
        tiles = {}
        for t in info["tiles"]:
            tiles[t["name"]] = read_yolo_label(Path(a.labels) / (t["name"] + ".txt"), t["w"], t["h"])[0]
        d, st = stitch_image(tiles, info, a.iou, a.ios, a.edge_margin)
        full[key] = d
        write_yolo_label(Path(a.full_labels) / (key + ".txt"), d, info["width"], info["height"],
                         fmt="polygon" if a.geometry == "polygon" else "bbox")
        if a.previews:
            draw_preview(info["path"], d, Path(a.previews) / (key.replace("/", "__") + ".jpg"))
        print(f"{key}: {st}")
    if a.roboflow:
        export(full, man, a.classes, a.roboflow, a.format, a.geometry)
        print(f"Roboflow folder: {a.roboflow}")


if __name__ == "__main__":
    main()
