"""Re-screen the best search candidates with extra seeds (proxy schedule).

A single search run has a noise of about +-0.007 SAHI mAP50-95, so its ranking is
only a first filter. This takes the top candidates of all studies (by single-run
score), trains each with more seeds, and ranks them by the mean.

    python rescreen.py --top 6 --seeds 3
    python rescreen.py --top 6 --seeds 3 --archs yolo26s yolo26s-p2p4 yolo26n-p2

The reference model (yolo26s-p2) is always included. Seed 0 of every search
trial is cached, so only the extra seeds are trained (about 15 min each for s).

Writes <runs_dir>/rescreen/rescreen.csv, sorted by mean, with the difference to
the reference and a Welch t-test p-value.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from analyze import collect, unique_by_key
from cache import ResultCache
from config import VERSION, load_config
from cost import model_cost
from search_space import REFERENCES as BASELINES, baseline_name, config_key
from stats import compare, mean_std, verdict
from trial_runner import run_candidate, run_dir_for, set_output
from yaml_builder import write_yaml

REFERENCE = "yolo26s-p2"


def proxy_values(cfg: dict, conf: dict, n_seeds: int, cache: ResultCache) -> list[float]:
    vals = []
    for seed in range(n_seeds):
        r = cache.get(cfg, "proxy", seed)
        print(f"\n=== {config_key(cfg)} [{baseline_name(cfg) or 'searched'}]  proxy, seed {seed}"
              + ("  (cached)" if r else ""), flush=True)
        if r is None:
            r = run_candidate(cfg, conf, run_dir_for(conf, cfg, "proxy", seed), "proxy", seed, "val")
            cache.put(cfg, r, "proxy", seed)
        vals.append(r["eval_val"]["map5095"])
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="nas_config.yaml")
    ap.add_argument("--quiet", action="store_true", help="no per-epoch output")
    ap.add_argument("--show-log", action="store_true", help="also echo the raw Ultralytics training output")
    ap.add_argument("--top", type=int, default=6, help="number of best search candidates to re-screen")
    ap.add_argument("--seeds", type=int, default=3, help="total seeds per architecture (seed 0 is usually cached)")
    ap.add_argument("--archs", nargs="*", default=[], choices=list(BASELINES), help="extra reference models")
    ap.add_argument("--keys", nargs="*", default=[], help="extra architecture keys (see analysis/trials.csv)")
    ap.add_argument("--budget", default=None, help="only candidates from this study (e.g. s); default: all")
    a = ap.parse_args()
    set_output(verbose=not a.quiet, show_log=a.show_log)
    print(f"olive_nas {VERSION}")
    conf = load_config(a.config)

    rows, _ = collect(conf)
    if a.budget:
        rows = [r for r in rows if r["study"] == f"olive_nas_{a.budget}"]
    ranked = sorted(unique_by_key(rows), key=lambda r: -r["val_map5095"])
    cfgs = {config_key(BASELINES[REFERENCE]): BASELINES[REFERENCE]}
    for r in ranked[: a.top]:
        cfgs[r["key"]] = json.loads(r["config"])
    for name in a.archs:
        cfgs[config_key(BASELINES[name])] = BASELINES[name]
    by_key = {r["key"]: json.loads(r["config"]) for r in rows}
    for k in a.keys:
        if k not in by_key:
            raise SystemExit(f"unknown key {k}")
        cfgs[k] = by_key[k]
    print(f"re-screening {len(cfgs)} architectures with {a.seeds} seeds each")

    cache = ResultCache(conf["runs_dir"])
    values = {k: proxy_values(c, conf, a.seeds, cache) for k, c in cfgs.items()}

    ref = values[config_key(BASELINES[REFERENCE])]
    out_rows = []
    for k, c in cfgs.items():
        m, sd = mean_std(values[k])
        cmp_ = compare(values[k], ref)
        cost = model_cost(write_yaml(c, Path(conf["runs_dir"]) / "models" / f"{k}.yaml"), conf["imgsz"])
        out_rows.append({
            "key": k, "name": baseline_name(c) or "", "gflops": round(cost["gflops"], 2), "params": cost["params"],
            "n_seeds": len(values[k]), "mean_map5095": round(m, 4), "std": round(sd, 4) if sd is not None else "",
            "values": " ".join(f"{v:.4f}" for v in values[k]),
            f"diff_vs_{REFERENCE}": round(cmp_["diff"], 4),
            "p_value": round(cmp_["p_value"], 3) if cmp_["p_value"] is not None else "",
            "verdict": "reference" if k == config_key(BASELINES[REFERENCE]) else verdict(cmp_),
            "config": json.dumps(c),
        })
    out_rows.sort(key=lambda r: -r["mean_map5095"])

    out = Path(conf["runs_dir"]) / "rescreen"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rescreen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_rows[0].keys())
        w.writeheader()
        w.writerows(out_rows)

    print(f"\n{'key':<13} {'name':<20} {'GFLOPs':>6} {'params':>9} {'mean':>7} {'std':>7} "
          f"{'diff':>7} {'p':>6}  verdict vs {REFERENCE}")
    for r in out_rows:
        print(f"{r['key']:<13} {r['name'] or 'searched':<20} {r['gflops']:>6} {r['params']:>9} "
              f"{r['mean_map5095']:>7.4f} {str(r['std']):>7} {r[f'diff_vs_{REFERENCE}']:>+7.4f} "
              f"{str(r['p_value']):>6}  {r['verdict']}")
    print("\nsaved", out / "rescreen.csv")


if __name__ == "__main__":
    main()
