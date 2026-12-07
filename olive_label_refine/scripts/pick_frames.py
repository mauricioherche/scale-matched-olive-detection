"""Pick sharp, well-spaced frames of one plot for annotation.

Sharpness is the variance of the Laplacian on a downscaled grey copy. Frames are taken in name
order (time order when the names are zero-padded), and two picks are at least --min-gap frames
apart, so they show different trees. Picks are copied as plotNN_<name>; a log is appended to
<out>_picks.csv next to the output folder.

    python scripts/pick_frames.py --frames <frames of plot 5> --plot 5 --out <frames folder> --k 1
    python scripts/pick_frames.py --frames <all frames> --glob "05_*" --plot 5 --out <frames folder>
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sharpness(path: Path, width: int) -> float:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return float("nan")
    if img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, type=Path, help="folder with the extracted frames")
    ap.add_argument("--plot", required=True, type=int, help="plot number, written into the file name")
    ap.add_argument("--out", required=True, type=Path, help="folder that collects the picked frames")
    ap.add_argument("--glob", default="*", help="file pattern inside --frames (default: all images)")
    ap.add_argument("--k", type=int, default=1, help="frames to pick (default 1)")
    ap.add_argument("--min-gap", type=int, default=10, help="minimum distance between picks, in frames")
    ap.add_argument("--width", type=int, default=960, help="width of the grey copy for the sharpness score")
    a = ap.parse_args()

    files = sorted(p for p in a.frames.glob(a.glob) if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise SystemExit(f"no images in {a.frames} matching {a.glob!r}")
    s = np.array([sharpness(f, a.width) for f in files])
    order = np.argsort(-np.nan_to_num(s, nan=-1.0))
    picked: list[int] = []
    for i in order:
        if all(abs(int(i) - j) >= a.min_gap for j in picked):
            picked.append(int(i))
        if len(picked) == a.k:
            break

    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out.parent / f"{a.out.name}_picks.csv"
    new_log = not log.exists()
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["plot", "frame", "sharpness", "sharpness_rank", "frames_scored", "copied_as"])
        for i in picked:
            name = f"plot{a.plot:02d}_{files[i].name}"
            shutil.copy2(files[i], a.out / name)
            w.writerow([a.plot, files[i].name, round(float(s[i]), 1), rank[i], len(files), name])
            print(f"  {name}  (sharpness {s[i]:.0f}, rank {rank[i]} of {len(files)})")
    print(f"copied {len(picked)} frame(s) to {a.out}; log {log}")


if __name__ == "__main__":
    main()
