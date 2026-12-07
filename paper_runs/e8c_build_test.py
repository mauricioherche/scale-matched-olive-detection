"""E8c: assemble the held-out test set from the reviewed held-out frames, with a manifest and the
statistics for Tables 1 and 2.

    --new   Roboflow export of the reviewed frames: the folder that holds images/ and labels/

Every label must be class 0 (olive). The script stops if another class is left, because an
olive_check box would enter the evaluation as a second class with AP 0.

Output (--out): images/, labels/, manifest.csv, stats.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from common import ROOT
from evaluate_sahi import read_yolo_labels
from newtest_io import fingerprint, list_images, olive_sizes, open_rgb, size_summary


def describe(img: Path, label_dir: Path) -> dict:
    w, h = open_rgb(img).size
    cls, boxes = read_yolo_labels(label_dir / f"{img.stem}.txt", w, h)
    return {"path": img, "label": label_dir / f"{img.stem}.txt", "w": w, "h": h, "cls": cls, "boxes": boxes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True, type=Path, help="reviewed held-out frames (images/, labels/)")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "test_heldout", help="output folder")
    ap.add_argument("--group-regex", default=r"plot0*(\d+)", help="regex with one group: plot number in file names")
    a = ap.parse_args()

    items = [describe(f, a.new / "labels") for f in list_images(a.new / "images")]
    if not items:
        raise SystemExit(f"no images in {a.new / 'images'}")

    bad = [it["path"].name for it in items if (it["cls"] != 0).any()]
    if bad:
        raise SystemExit("labels with a class other than olive (0) in:\n  " + "\n  ".join(bad)
                         + "\nRemove olive_check in Roboflow (Preprocessing > Modify Classes) and export again.")
    clash = [n for n, c in Counter(it["path"].name for it in items).items() if c > 1]
    if clash:
        raise SystemExit("duplicate file names: " + ", ".join(clash))

    out_i, out_l = a.out / "images", a.out / "labels"
    if out_i.exists() and any(out_i.iterdir()):
        raise SystemExit(f"{out_i} is not empty; choose a new --out")
    out_i.mkdir(parents=True, exist_ok=True)
    out_l.mkdir(parents=True, exist_ok=True)

    rows, sizes, groups = [], [], Counter()
    for it in items:
        f = it["path"]
        shutil.copy2(f, out_i / f.name)
        (out_l / f"{f.stem}.txt").write_text(it["label"].read_text() if it["label"].exists() else "")
        m = re.search(a.group_regex, f.name)
        group = f"plot{int(m.group(1))}" if m else "other"
        n = len(it["cls"])
        sizes += olive_sizes(it["boxes"]).tolist()
        groups[group] += n
        rows.append({"image": f.name, "group": group, "width": it["w"], "height": it["h"],
                     "olives": n, "background": n == 0})

    with open(a.out / "manifest.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    stats = {"images": len(rows), "olives": sum(r["olives"] for r in rows),
             "background_images": sum(r["background"] for r in rows), "sizes": size_summary(sizes),
             "olives_by_group": dict(groups),
             "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
             "fingerprint": fingerprint(list_images(out_i), out_l),
             "source": str(a.new)}
    (a.out / "stats.json").write_text(json.dumps(stats, indent=2))

    print(f"test set: {stats['images']} images, {stats['olives']} olives")
    print("olives per group:", ", ".join(f"{g} {n}" for g, n in sorted(groups.items())))
    print("sizes:", stats["sizes"])
    print(f"\nsaved to {a.out} (fingerprint {stats['fingerprint']})")


if __name__ == "__main__":
    main()
