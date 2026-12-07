"""Pre-label a folder of full frames for Roboflow: SAM 3 and SAHI detectors, fused by consensus.

    python scripts/prelabel_folder.py --config config.prelabel.yaml
    python scripts/prelabel_folder.py --config config.prelabel.yaml --images <frames folder> --out <output folder>
    python scripts/prelabel_folder.py --config config.prelabel.yaml --fuse-only

Two folders are written, nothing else:
    <out>/          images/, labels/, data.yaml    -> drag this folder into Roboflow
    <out>_cache/    one .npz of raw predictions per image, report.csv, run.json

Classes: olive (found by >= min_votes sources) and olive_check (one source, confident).
Elongated, too large and too small boxes are removed and never exported (see olive_consensus.py).
Raw predictions are cached per image and source, so changing the consensus settings in the
config and re-running with --fuse-only takes seconds. A source is predicted again only when
its settings change, or with --redo.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import yaml

import _common  # noqa: F401  (puts the olive_label_refine folder on sys.path)
from labelrefine.io_yolo import DetSet, image_key, list_images, write_yolo_label
from labelrefine.olive_consensus import ConsensusConfig, consensus
from labelrefine.prelabel_sources import Cache, SahiDetector, Sam3Tiles, sam3_weights, source_id
from labelrefine.tiling import load_oriented

NAMES = ["olive", "olive_check"]


def flat_key(path: Path, root: Path) -> str:
    return image_key(path, root).replace("\\", "__").replace("/", "__")


def source_specs(C: dict, absp) -> list[dict]:
    T = C.get("tiling", {})
    tile, ov = int(T.get("size", 640)), float(T.get("overlap", 0.2))
    S, D = C["sam3"], C.get("detector_settings", {})
    sam = dict(prompts=[str(p) for p in S.get("prompts", ["olive"])], conf=float(S.get("conf", 0.15)),
               tile=tile, overlap=ov, edge_margin_px=float(S.get("edge_margin_px", 4)))
    specs = [dict(name="sam3", kind="sam3", params=sam, min_score=float(S.get("min_score", 0.25)),
                  sid=source_id(kind="sam3", weights=str(S.get("weights", "hf")), **sam))]
    for name, w in (C.get("detectors") or {}).items():
        det = dict(weights=str(absp(w)), conf=float(D.get("cache_conf", 0.1)), imgsz=int(D.get("imgsz", 640)),
                   tile=tile, overlap=ov)
        specs.append(dict(name=str(name), kind="sahi", params=det, min_score=float(D.get("min_score", 0.25)),
                          sid=source_id(kind="sahi", **det)))
    return specs


def build(spec: dict, C: dict, device):
    p = spec["params"]
    if spec["kind"] == "sam3":
        return Sam3Tiles(sam3_weights(C["sam3"].get("weights", "hf")), p["prompts"], p["conf"], device,
                         p["tile"], p["overlap"], p["edge_margin_px"])
    dev = f"cuda:{device}" if str(device).isdigit() else str(device)
    return SahiDetector(p["weights"], p["conf"], dev, p["imgsz"], p["tile"], p["overlap"])


def predict_sources(files, keys, specs, C, cache: Cache, redo: list[str], device) -> None:
    for spec in specs:
        again = "all" in redo or spec["name"] in redo
        todo = [(f, k) for f, k in zip(files, keys) if again or cache.get(k, spec["name"], spec["sid"]) is None]
        print(f"{spec['name']}: {len(todo)} of {len(files)} images to predict", flush=True)
        if not todo:
            continue
        model = build(spec, C, device)
        for i, (f, k) in enumerate(todo, 1):
            img = load_oriented(f)
            boxes, scores = model(img)
            cache.put(k, spec["name"], spec["sid"], boxes, scores, img.size)
            print(f"  [{i}/{len(todo)}] {f.name}: {len(boxes)} boxes", flush=True)
        del model
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def fuse(files, keys, specs, cfg: ConsensusConfig, weights: dict, cache: Cache, out: Path) -> list[dict]:
    img_dir, lbl_dir = out / "images", out / "labels"
    for d in (img_dir, lbl_dir):  # this folder is regenerated on every run
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    rows = []
    for f, k in zip(files, keys):
        sources = {}
        for spec in specs:
            got = cache.get(k, spec["name"], spec["sid"])
            if got is None:
                raise SystemExit(f"no cached {spec['name']} predictions for {f.name}: run without --fuse-only")
            b, s = got
            keep = s >= spec["min_score"]
            sources[spec["name"]] = (b[keep], s[keep])
        W, H = cache.size(k)
        r = consensus(sources, cfg, weights)
        name = k + f.suffix.lower()
        shutil.copy2(f, img_dir / name)
        write_yolo_label(lbl_dir / f"{k}.txt", DetSet(r["boxes"], r["scores"], r["classes"]), W, H, fmt="bbox")
        st = r["stats"]
        rows.append({"image": name, "width": W, "height": H, **st})
        print(f"  {name}: {st['olives']} olive, {st['olive_check']} olive_check "
              f"({st['dropped_single']} weak single-source and {st['dropped_noise']} noise boxes dropped, "
              f"median olive {st['median_olive_px']} px)")
    (out / "data.yaml").write_text(yaml.safe_dump({"nc": len(NAMES), "names": NAMES}, sort_keys=False))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config.prelabel.yaml")
    ap.add_argument("--images", default=None, help="folder of full frames (overrides images: in the config)")
    ap.add_argument("--out", default=None, help="folder to upload to Roboflow (overrides out: in the config)")
    ap.add_argument("--recursive", action="store_true", help="also take images from sub-folders")
    ap.add_argument("--fuse-only", action="store_true", help="re-run only the fusion, from the cache")
    ap.add_argument("--redo", nargs="*", default=[], help="sources to predict again: sam3, a detector name, or all")
    a = ap.parse_args()

    cfg_path = Path(a.config).expanduser().resolve()
    C = yaml.safe_load(cfg_path.read_text())

    def absp(p) -> Path:
        p = Path(p).expanduser()
        return (p if p.is_absolute() else cfg_path.parent / p).resolve()

    images, out = absp(a.images or C["images"]), absp(a.out or C["out"])
    cache_dir = out.parent / f"{out.name}_cache"
    if not images.is_dir():
        raise SystemExit(f"images folder not found: {images}")
    if out == images or images in out.parents:
        raise SystemExit("--out must not be inside the images folder")
    files = [f for f in list_images(images, recursive=a.recursive or bool(C.get("recursive", False)))
             if out not in f.parents and cache_dir not in f.parents]
    if not files:
        raise SystemExit(f"no images in {images}")
    keys = [flat_key(f, images) for f in files]
    if len(set(keys)) != len(keys):
        raise SystemExit("two images map to the same name; rename them or drop --recursive")

    specs = source_specs(C, absp)
    missing = [f"{s['name']}: {s['params']['weights']}" for s in specs
               if s["kind"] == "sahi" and not Path(s["params"]["weights"]).exists()]
    if missing:
        raise SystemExit("detector weights not found:\n  " + "\n  ".join(missing))
    cfg = ConsensusConfig.from_dict(C.get("consensus"))
    weights = {"sam3": float(C["sam3"].get("geometry_weight", 2.0))}
    cache = Cache(cache_dir)
    print(f"{len(files)} images from {images}\nsources: {', '.join(s['name'] for s in specs)}")

    if not a.fuse_only:
        predict_sources(files, keys, specs, C, cache, a.redo, C.get("device", 0))
    print("\nconsensus:")
    rows = fuse(files, keys, specs, cfg, weights, cache, out)

    with open(cache_dir / "report.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    (cache_dir / "run.json").write_text(json.dumps(dict(
        images=str(images), out=str(out), consensus=cfg.to_dict(), weights=weights,
        sources=[{k: v for k, v in s.items() if k != "kind"} for s in specs]), indent=2))
    tot = {k: sum(r[k] for r in rows) for k in ("olives", "olive_check", "dropped_single", "dropped_noise")}
    print(f"\n{len(rows)} images: {tot['olives']} olive, {tot['olive_check']} olive_check | dropped: "
          f"{tot['dropped_single']} weak single-source, {tot['dropped_noise']} noise")
    print(f"upload this folder to Roboflow: {out}\ncache and report: {cache_dir}")


if __name__ == "__main__":
    main()
