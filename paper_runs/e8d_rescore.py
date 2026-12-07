"""E8d: re-score every reported checkpoint on the held-out test set. No training.

Uses the evaluation code of all earlier results: olive_nas/evaluate_sahi.py for sliced inference
and the standard-inference mirror in e1_standard_inference.py, with the SAHI settings of
nas_config.yaml. Groups (--only):
    final     the 10 final architectures x 3 seeds (outputs/olive_nas/final/runs.csv), SAHI
    yolo12s   YOLO12s on tiles, 3 seeds (outputs/yolo12s_tiles), SAHI
    full      YOLO26n-P3P4 trained on full images, 3 seeds (outputs/full_vs_tiles), SAHI
    standard  standard inference of the tile and full-image YOLO26n-P3P4, 3 seeds each
Validation values are copied from the existing result files, so one CSV holds
everything e8e_tables.py needs.

Each result is cached in <out>/evals/ with a fingerprint of the test set and reused only while
the test images and labels are unchanged. Run without --only for the complete CSV (cached
results make the rerun fast).
Output: <out>/runs_newtest.csv, <out>/test_set.json, <out>/versions.json.
Environment: olive_extended. A few minutes in total.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import FULL_DIR, NAS, OUTPUTS, SEEDS, TILE_KEY, TRIALS, versions, write_json
from config import load_config
from e1_standard_inference import evaluate_standard, run_dir as e1_run_dir
from evaluate_sahi import evaluate as evaluate_sahi
from newtest_io import fingerprint, list_images

GROUPS = ("final", "yolo12s", "full", "standard")
KEEP = ("map50", "map5095", "precision", "recall", "f1")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _best(run: Path) -> Path:
    return run / "train" / "weights" / "best.pt"


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _pick(d: dict | None, prefix: str) -> dict:
    d = d or {}
    return {f"{prefix}_{m}": _num(d.get(m)) for m in KEEP}


def jobs(groups: list[str]) -> list[dict]:
    with open(OUTPUTS / "olive_nas" / "final" / "runs.csv", newline="") as f:
        final_rows = list(csv.DictReader(f))
    tile = next((r for r in final_rows if r["key"] == TILE_KEY), {})
    tile_cost = {"gflops": _num(tile.get("gflops")), "params": _num(tile.get("params"))}
    out = []
    if "final" in groups:
        for r in final_rows:
            seed = int(r["seed"])
            out.append({"model": r["name"] or r["key"], "key": r["key"], "regime": "tiles", "inference": "sahi",
                        "seed": seed, "gflops": _num(r["gflops"]), "params": _num(r["params"]),
                        **{f"val_{m}": _num(r.get(f"val_{m}")) for m in KEEP},
                        "weights": _best(TRIALS / r["key"] / f"full_s{seed}")})
    if "yolo12s" in groups:
        for seed in SEEDS:
            run = OUTPUTS / "yolo12s_tiles" / f"full_s{seed}"
            res = _load(run / "result.json")
            out.append({"model": "yolo12s", "key": "yolo12s", "regime": "tiles", "inference": "sahi", "seed": seed,
                        "gflops": _num(res.get("gflops")), "params": _num(res.get("params")),
                        **_pick(res.get("eval_val"), "val"),
                        "weights": Path(res["weights"]) if res.get("weights") else _best(run)})
    if "full" in groups:
        for seed in SEEDS:
            run = FULL_DIR / f"full_s{seed}"
            res = _load(run / "result.json")
            out.append({"model": "yolo26n-p3p4", "key": TILE_KEY, "regime": "full", "inference": "sahi", "seed": seed,
                        **tile_cost, **_pick(res.get("eval_val"), "val"),
                        "weights": _best(run)})
    if "standard" in groups:
        std = FULL_DIR / "standard_eval"
        for regime in ("tiles", "full"):
            for seed in SEEDS:
                out.append({"model": "yolo26n-p3p4", "key": TILE_KEY, "regime": regime, "inference": "standard",
                            "seed": seed, **tile_cost,
                            **_pick(_load(std / f"{regime}_s{seed}_val.json"), "val"),
                            "weights": _best(e1_run_dir(regime, seed))})
    return out


def score(job: dict, images: Path, conf: dict, device: str, fp: str, cache_dir: Path) -> tuple[dict, bool]:
    tag = f"{job['regime']}_{job['inference']}_{job['key']}_s{job['seed']}"
    cache = cache_dir / f"{tag}.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("fingerprint") == fp:
            return c["result"], True
    s = conf["sahi"]
    if job["inference"] == "sahi":
        r = evaluate_sahi(job["weights"], images, images.parent / "labels",
                          slice_size=s["slice_size"], overlap=s["overlap"], full_image_pass=s["full_image_pass"],
                          postprocess=s["postprocess"], match_metric=s["match_metric"],
                          match_threshold=s["match_threshold"], conf=s["conf"], imgsz=conf["imgsz"],
                          device=device, slice_batch=s["slice_batch"])
    else:
        r = evaluate_standard(Path(job["weights"]), images, s["conf"], conf["imgsz"], device)
    write_json(cache, {"fingerprint": fp, "weights": str(job["weights"]), "result": r})
    return r, False


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, type=Path, help="held-out test folder from e8c_build_test.py")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "newtest", help="output folder (default outputs/newtest)")
    ap.add_argument("--only", nargs="*", choices=GROUPS, default=list(GROUPS), help="groups to score (default all)")
    a = ap.parse_args()

    conf = load_config(NAS / "nas_config.yaml")
    dev = conf.get("device", 0)
    device = f"cuda:{dev}" if str(dev).isdigit() else str(dev)
    images = a.test / "images"
    files = list_images(images)
    if not files:
        raise SystemExit(f"no images in {images}")
    fp = fingerprint(files, a.test / "labels")
    print(f"test set {a.test}: {len(files)} images, fingerprint {fp}")

    todo = []
    for j in jobs(a.only):
        if Path(j["weights"]).exists():
            todo.append(j)
        else:
            print(f"missing weights, skipped: {j['model']} {j['regime']} {j['inference']} seed {j['seed']}: {j['weights']}")

    rows = []
    for i, j in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {j['model']} | {j['regime']} | {j['inference']} | seed {j['seed']}", flush=True)
        r, cached = score(j, images, conf, device, fp, a.out / "evals")
        row = {k: v for k, v in j.items() if k != "weights"}
        row.update({f"new_{m}": r.get(m) for m in KEEP})
        row.update(new_images=r.get("images"), new_instances=r.get("instances"),
                   new_ms_per_image=r.get("ms_per_image"), weights=str(j["weights"]))
        rows.append(row)
        print(f"    mAP50-95 test {_fmt(row['new_map5095'])} | "
              f"val {_fmt(row['val_map5095'])}" + ("  (cached)" if cached else ""), flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "runs_newtest.csv", "w", newline="") as fh:  # rewritten after every job
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    write_json(a.out / "test_set.json", {"test": str(a.test), "images": len(files), "fingerprint": fp,
                                         "groups": a.only})
    write_json(a.out / "versions.json", versions())
    print(f"\nsaved {a.out / 'runs_newtest.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
