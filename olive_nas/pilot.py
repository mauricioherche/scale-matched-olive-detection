"""Pilot checks to run BEFORE the main search (about a day of GPU time).

1. Seed noise: train one architecture with several seeds on the proxy schedule.
   The std of val mAP50-95 is the smallest difference the search can resolve.

       python pilot.py seeds --arch yolo26s-p2 --n 3

2. Proxy fidelity (optional: final_eval.py now reports the same check on the
   final set of architectures, which is cheaper). Train K architectures with BOTH the proxy and the full
   schedule and compare rankings (Kendall tau, Spearman rho). A high tau means
   the short proxy runs rank architectures like full training would.

       python pilot.py fidelity --k 8 --max-gflops 30

Results go to <runs_dir>/pilot/. Runs are cached, so proxy runs done here are
reused by the search, and vice versa.
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path

from cache import ResultCache
from config import VERSION, load_config
from cost import model_cost
from search_space import (REFERENCES as BASELINES, DOWNSAMPLE, LEVEL_SETS, NECK_REPEATS, NECK_WIDTH, OPS_HI_RES, OPS_LO_RES,
                          SCALES, config_key, normalize)
from trial_runner import run_candidate, run_dir_for, set_output
from yaml_builder import write_yaml


def run_cached(cfg, conf, schedule, seed, cache):
    r = cache.get(cfg, schedule, seed)
    print(f"\n=== {config_key(cfg)}  {schedule} schedule, seed {seed}" + ("  (cached)" if r else ""), flush=True)
    if r is None:
        r = run_candidate(cfg, conf, run_dir_for(conf, cfg, schedule, seed), schedule, seed, "val")
        cache.put(cfg, r, schedule, seed)
    return r


def random_config(rng: random.Random) -> dict:
    return normalize({
        "scale": rng.choice(SCALES), "levels": rng.choice(list(LEVEL_SETS)),
        "op_hi": rng.choice(OPS_HI_RES), "op_p4": rng.choice(OPS_LO_RES), "op_p5": rng.choice(OPS_LO_RES),
        "n_td": rng.choice(NECK_REPEATS), "n_bu": rng.choice(NECK_REPEATS),
        "neck_width": rng.choice(NECK_WIDTH), "downsample": rng.choice(DOWNSAMPLE),
    })


def cmd_seeds(conf, a):
    cache = ResultCache(conf["runs_dir"])
    cfg = BASELINES[a.arch]
    rows = []
    for seed in range(a.n):
        r = run_cached(cfg, conf, "proxy", seed, cache)
        rows.append({"arch": a.arch, "seed": seed, "val_map5095": r["eval_val"]["map5095"],
                     "val_map50": r["eval_val"]["map50"]})
        print(rows[-1])
    vals = [r["val_map5095"] for r in rows]
    sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
    print(f"\n{a.arch}: val mAP50-95 mean {statistics.mean(vals):.4f}, std {sd:.4f} over {len(vals)} seeds")
    out = Path(conf["runs_dir"]) / "pilot" / f"seed_noise_{a.arch}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


def cmd_fidelity(conf, a):
    from scipy.stats import kendalltau, spearmanr

    cache = ResultCache(conf["runs_dir"])
    tmp = Path(conf["runs_dir"]) / "models"
    # always include the reference model, fill the rest with random in-budget configs
    cfgs = [BASELINES["yolo26s-p2"], BASELINES["yolo26s"]]
    rng = random.Random(a.seed)
    keys = {config_key(c) for c in cfgs}
    while len(cfgs) < a.k:
        c = random_config(rng)
        if config_key(c) in keys:
            continue
        if model_cost(write_yaml(c, tmp / f"{config_key(c)}.yaml"), conf["imgsz"])["gflops"] <= a.max_gflops:
            cfgs.append(c)
            keys.add(config_key(c))

    rows = []
    for c in cfgs:
        rp = run_cached(c, conf, "proxy", 0, cache)
        rf = run_cached(c, conf, "full", 0, cache)
        rows.append({"key": config_key(c), "config": str(c),
                     "proxy_map5095": rp["eval_val"]["map5095"], "full_map5095": rf["eval_val"]["map5095"]})
        print(rows[-1]["key"], rows[-1]["proxy_map5095"], rows[-1]["full_map5095"])

    p = [r["proxy_map5095"] for r in rows]
    f_ = [r["full_map5095"] for r in rows]
    tau, tau_p = kendalltau(p, f_)
    rho, rho_p = spearmanr(p, f_)
    print(f"\nproxy vs full ranking over {len(rows)} architectures: "
          f"Kendall tau {tau:.3f} (p={tau_p:.3f}), Spearman rho {rho:.3f} (p={rho_p:.3f})")
    out = Path(conf["runs_dir"]) / "pilot" / "fidelity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
        fh.write(f"# kendall_tau,{tau:.4f},spearman_rho,{rho:.4f}\n")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="nas_config.yaml")
    ap.add_argument("--quiet", action="store_true", help="no per-epoch output")
    ap.add_argument("--show-log", action="store_true", help="also echo the raw Ultralytics training output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seeds")
    s.add_argument("--arch", default="yolo26s-p2", choices=list(BASELINES))
    s.add_argument("--n", type=int, default=3)
    f = sub.add_parser("fidelity")
    f.add_argument("--k", type=int, default=8)
    f.add_argument("--max-gflops", type=float, default=30.0)
    f.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_output(verbose=not a.quiet, show_log=a.show_log)
    print(f"olive_nas {VERSION}")
    conf = load_config(a.config)
    {"seeds": cmd_seeds, "fidelity": cmd_fidelity}[a.cmd](conf, a)


if __name__ == "__main__":
    main()
