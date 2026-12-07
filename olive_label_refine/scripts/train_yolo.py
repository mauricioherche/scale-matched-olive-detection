"""Train YOLO on the tiled dataset with the same settings as the OL2A paper, then score the test split.

  python scripts/train_yolo.py --data ../datasets/olive_tiles640/data.yaml \
      --model yolo26n.pt --name tiles640_yolo26n
Compare with the old model on the same test tiles:
  python scripts/train_yolo.py --data .../data.yaml --eval-only --weights ../old/best.pt
"""
import argparse
from pathlib import Path
import albumentations as A

import _common  # noqa: F401


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26n.pt", help="pretrained weights or model yaml")
    ap.add_argument("--name", default="tiles640")
    ap.add_argument("--project", default="../outputs/yolo_runs/detect")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4, help="keep low on Windows")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--weights", default=None, help="weights to evaluate with --eval-only")
    ap.add_argument("--pretrained", default=None, help="weights to transfer into a .yaml model, e.g. yolo26s.pt")
    a = ap.parse_args()

    from ultralytics import YOLO

    aug = [
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), p=0.3),  # shaded canopy
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),  # dark / backlit
        A.CLAHE(clip_limit=3.0, p=0.2),
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(0.01, 0.04),
                        hole_width_range=(0.01, 0.04), p=0.3),  # small leaf-sized occlusions
    ]

    if not a.eval_only:
        model = YOLO(a.model)
        model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch,
                    warmup_epochs=3, amp=True, device=a.device, workers=a.workers, project=a.project,
                    name=a.name, exist_ok=False, hsv_v=0.6, augmentations=aug, pretrained=a.pretrained or True,)
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    else:
        best = Path(a.weights)

    m = YOLO(str(best)).val(data=a.data, split="test", imgsz=a.imgsz, batch=a.batch, device=a.device,
                            workers=a.workers, name=f"{a.name}_test", project=a.project)
    print(f"\nweights : {best}")
    print(f"TEST    : P {m.box.mp:.3f}  R {m.box.mr:.3f}  mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}")


if __name__ == "__main__":
    main()
