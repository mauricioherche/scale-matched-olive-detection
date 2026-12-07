"""Run a tile-trained YOLO model on new images with SAHI (and, for comparison, without it).

  python scripts/sahi_predict.py --images ../datasets/new_images \
      --weights ../outputs/yolo_runs/detect/tiles640_yolo26s_p2/weights/best.pt \
      --out ../sahi_results

Outputs in --out:
  overlays/<name>_sahi.jpg      SAHI detections
  overlays/<name>_standard.jpg  whole image resized to --imgsz (skip with --no-standard)
  labels/<name>.txt             SAHI detections, YOLO format with confidence
  summary.csv                   counts and time per image
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
from _common import setup_logging

from labelrefine.io_yolo import list_images, write_yolo_label
from labelrefine.report import write_csv
from labelrefine.sahi_infer import draw, load_model, predict_sahi, predict_standard
from labelrefine.tiling import load_oriented


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640, help="same as training")
    ap.add_argument("--slice", type=int, default=640, help="same as the training tile size")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--no-full-pass", action="store_true", help="SAHI without the extra full-image pass")
    ap.add_argument("--postprocess", default="NMS", choices=["NMS", "NMM", "GREEDYNMM", "LSNMS"])
    ap.add_argument("--match-metric", default="IOS", choices=["IOS", "IOU"])
    ap.add_argument("--match-thr", type=float, default=0.5)
    ap.add_argument("--no-standard", action="store_true", help="skip the conventional comparison")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    setup_logging()

    out = Path(a.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    model = load_model(a.weights, a.conf, a.device, a.imgsz)
    rows = []
    for p in list_images(a.images):
        im = load_oriented(p)
        W, H = im.size
        d, t = predict_sahi(model, im, a.slice, a.overlap, not a.no_full_pass,
                            a.postprocess, a.match_metric, a.match_thr)
        draw(im, d, "SAHI", out / "overlays" / f"{p.stem}_sahi.jpg")
        write_yolo_label(out / "labels" / f"{p.stem}.txt", d, W, H, write_score=True)
        row = dict(image=p.name, width=W, height=H, sahi=len(d), sahi_s=round(t, 3))
        if not a.no_standard:
            ds, ts = predict_standard(model, im)
            draw(im, ds, f"Standard ({a.imgsz} px)", out / "overlays" / f"{p.stem}_standard.jpg",
                 color=(0, 200, 255))
            row.update(standard=len(ds), standard_s=round(ts, 3))
        rows.append(row)
        print(row)
    write_csv(rows, out / "summary.csv")
    print(f"\nDone: {len(rows)} images -> {out}")


if __name__ == "__main__":
    main()
