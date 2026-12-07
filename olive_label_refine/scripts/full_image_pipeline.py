"""Full images -> tiles -> YOLO + SAM3 on tiles -> merge per tile -> stitch -> Roboflow folder.

  python scripts/full_image_pipeline.py --config config.full_images.yaml

Every step caches its output in work_dir, so a second run only redoes what is missing
(use --redo tiles|yolo|sam3 to force one step again). Steps 4 to 6 are always recomputed (seconds).
"""
import argparse
import shutil
from pathlib import Path

import yaml

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.config import RefineConfig
from labelrefine.export_roboflow import draw_preview, export
from labelrefine.io_yolo import list_images, load_label_dir, write_yolo_label
from labelrefine.metrics import evaluate
from labelrefine.pipeline import refine_dataset
from labelrefine.report import save_eval, write_csv, write_json
from labelrefine.stitch import stitch_image
from labelrefine.tiling import load_manifest, make_tiles

def resolve_sam3_weights(w):
    """Local path if given and it exists, otherwise sam3.pt from the Hugging Face cache."""
    if w and str(w).lower() not in ("hf", "auto"):
        p = Path(w).expanduser()
        if p.exists():
            return p
        print(f"sam3.weights not found at {p}, using the Hugging Face cache")
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download("facebook/sam3", "sam3.pt"))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--redo", nargs="*", default=[], choices=["tiles", "yolo", "sam3"])
    a = ap.parse_args()
    setup_logging()

    cfg_path = Path(a.config).expanduser().resolve()
    C = yaml.safe_load(cfg_path.read_text())
    P = C["paths"]
    base = cfg_path.parent

    def absp(p):
        if not p:
            return None
        p = Path(p).expanduser()
        return (p if p.is_absolute() else base / p).resolve()

    full_dir, work, rf_dir = absp(P["full_images"]), absp(P["work_dir"]), absp(P["roboflow_dir"])
    T, Y, S = C.get("tiling", {}), C["yolo"], C["sam3"]
    St, X = C.get("stitch", {}), C.get("export", {})
    classes = C.get("classes", ["olive"])
    yolo_w = absp(Y["weights"])
    sam_w = resolve_sam3_weights(S.get("weights"))
    print(f"sam3 weights: {sam_w}")
    for name, p in [("paths.full_images", full_dir), ("yolo.weights", yolo_w)]:
        if p is None or not p.exists():
            raise FileNotFoundError(f"{name} does not exist: {p}")
    tiles_root = work / "tiles"
    tiles_dir = tiles_root / "images"
    pred_yolo, pred_sam = work / "pred_yolo", work / "pred_sam3"
    tile_refined, full_labels, rep = work / "labels_refined_tiles", work / "full_labels", work / "reports"
    print(f"full images : {full_dir}\nwork dir    : {work}\nroboflow    : {rf_dir}")

    # 1. tiles
    if "tiles" in a.redo and tiles_root.exists():
        shutil.rmtree(tiles_root)
    make_tiles(full_dir, tiles_root, T.get("tile_size", 640), T.get("overlap", 0.2),
               T.get("ext", ".jpg"), T.get("quality", 95))
    man = load_manifest(tiles_root)
    tiles = list_images(tiles_dir)

    # 2. YOLO on tiles
    from labelrefine.inference import run_yolo
    run_yolo(yolo_w, tiles, tiles_dir, pred_yolo, conf=Y.get("conf", 0.05), iou=Y.get("iou", 0.6),
             imgsz=Y.get("imgsz", T.get("tile_size", 640)), device=Y.get("device"),
             batch=Y.get("batch", 16), augment=Y.get("augment", False), half=Y.get("half", False),
             overwrite="yolo" in a.redo)

    # 3. SAM3 on tiles
    from labelrefine.sam3_infer import run_sam3
    prompts = {str(k): int(v) for k, v in S.get("prompts", {"olive": 0}).items()}
    run_sam3(tiles, tiles_dir, pred_sam, sam_w, prompts, S.get("backend", "ultralytics"),
             S.get("conf", 0.25), S.get("device"), S.get("half", False), overwrite="sam3" in a.redo)

    # 4. agreement YOLO vs SAM3 + merge per tile
    sam, _ = load_label_dir(tiles, tiles_dir, pred_sam)
    yolo, _ = load_label_dir(tiles, tiles_dir, pred_yolo)
    r = evaluate(sam, yolo, 0.5, 0.25, True)
    save_eval(r, rep / "eval", "yolo_vs_sam3_tiles")
    s = r["summary"]
    print(f"\nYOLO vs SAM3 on tiles: P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} @ conf 0.25 "
          f"| best F1 {s['best_f1']:.3f} @ conf {s['best_f1_conf']:.2f}")
    rc = dict(C.get("refine", {}))
    if rc.get("add_conf", "auto") == "auto":
        rc["add_conf"] = max(0.25, float(s["best_f1_conf"]))
        print(f"add_conf=auto -> {rc['add_conf']:.2f}")
    rc["use_border_filter"] = False      # tile edges are handled by the stitching step
    rc.setdefault("output_format", "polygon")
    cfg = RefineConfig.from_yaml(None, rc)
    res = refine_dataset(tiles_dir, pred_sam, pred_yolo, tile_refined, cfg, rep / "refine_tiles",
                         viz_n=C.get("viz_tiles", 20))
    refined = res["refined"]

    # 5. stitch to full images
    full, rows = {}, []
    geom = X.get("geometry", "bbox")
    for key, info in man["images"].items():
        td = {t["name"]: refined.get(t["name"]) for t in info["tiles"]}
        d, st = stitch_image(td, info, St.get("iou", 0.5), St.get("ios", 0.7),
                             St.get("edge_margin_px", 4), cfg.class_aware,
                             St.get("drop_lone_truncated_below", 0.0))
        full[key] = d
        flags = [f.split("|")[0] for f in d.flags]
        rows.append(dict(image=key, width=info["width"], height=info["height"], tiles=len(info["tiles"]),
                         **st, confirmed=flags.count("confirmed"),
                         sam_only=flags.count("sam_only") + flags.count("sam_only_supported"),
                         added_yolo=flags.count("added_yolo")))
        write_yolo_label(full_labels / (key + ".txt"), d, info["width"], info["height"],
                         fmt="polygon" if geom == "polygon" else "bbox")
        if X.get("previews", True):
            draw_preview(info["path"], d, rep / "previews" / (key.replace("/", "__") + ".jpg"))
    write_csv(rows, rep / "full_images.csv")

    # 6. Roboflow folder
    export(full, man, classes, rf_dir, X.get("format", "yolo"), geom, X.get("mark_uncertain", False))
    tot = {k: sum(r[k] for r in rows) for k in ("final", "confirmed", "sam_only", "added_yolo",
                                                 "duplicates", "truncated_left")}
    write_json(dict(totals=tot, refine=cfg.to_dict(), stitch=St, export=X), rep / "full_summary.json")
    print(f"\n{len(rows)} images | {tot['final']} boxes: {tot['confirmed']} both, {tot['sam_only']} SAM3 only, "
          f"{tot['added_yolo']} YOLO only | {tot['duplicates']} tile duplicates merged | "
          f"{tot['truncated_left']} still cut by a tile edge")
    print(f"Roboflow folder : {rf_dir}\nPreviews        : {rep / 'previews'}\nPer image       : {rep / 'full_images.csv'}")


if __name__ == "__main__":
    main()
