"""Final stage: retrain the chosen architectures with the full schedule and several
seeds, score them on validation AND the untouched test set, and check whether the
short proxy runs ranked them the same way as full training (fidelity).

    python final_eval.py --from-rescreen 3 --seeds 3
    python final_eval.py --from-rescreen 3 --seeds 3 --baselines yolo26n yolo26s yolo26s-p2 yolo26s-p2p4
    python final_eval.py --keys 3fa2c1d9e0ab --seeds 3

Default set of reference models (the paper's comparison table; also spread out
enough in accuracy to make the fidelity check meaningful):
    yolo26n, yolo26n-p2, yolo26s, yolo26s-p2, yolo26s-p2p4, yolo26s-p3p4

Writes to <runs_dir>/final/:
    runs.csv       one row per (architecture, seed)
    summary.csv    mean and std per architecture, difference to yolo26s-p2 on test (Welch t-test)
    fidelity.csv   proxy mean vs full mean per architecture, with Kendall tau and Spearman rho
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from analyze import collect, pareto_front
from cache import ResultCache
from config import VERSION, load_config
from cost import model_cost
from evaluate import evaluate_split
from search_space import REFERENCES as BASELINES, baseline_name, config_key
from stats import compare, mean_std, verdict
from trial_runner import run_candidate, run_dir_for, set_output
from yaml_builder import write_yaml

METRICS = ("map50", "map5095", "precision", "recall", "f1", "ms_per_image")
REFERENCE = "yolo26s-p2"
DEFAULT_BASELINES = ["yolo26n", "yolo26n-p2", "yolo26s", "yolo26s-p2", "yolo26s-p2p4", "yolo26s-p3p4"]


def full_run(cfg: dict, conf: dict, seed: int, cache: ResultCache) -> dict:
    r = cache.get(cfg, "full", seed)
    print(f"\n=== {config_key(cfg)} [{baseline_name(cfg) or 'searched'}]  full schedule, seed {seed}"
          + ("  (cached)" if r else ""), flush=True)
    if r is not None and "eval_test" in r:
        return r
    if r is not None and r.get("weights") and Path(r["weights"]).exists():
        # trained earlier (e.g. by pilot.py) without the test evaluation
        r["eval_test"] = evaluate_split(r["weights"], conf, "test", run_dir_for(conf, cfg, "full", seed))
    else:
        r = run_candidate(cfg, conf, run_dir_for(conf, cfg, "full", seed), "full", seed, "val,test")
    cache.put(cfg, r, "full", seed)
    return r


def from_rescreen(conf: dict, k: int) -> dict:
    path = Path(conf["runs_dir"]) / "rescreen" / "rescreen.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; run rescreen.py first")
    with open(path) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: -float(r["mean_map5095"]))
    rows = [r for r in rows if r["name"] != REFERENCE][:k]
    return {r["key"]: json.loads(r["config"]) for r in rows}


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fidelity(cfgs: dict, runs: list[dict], cache: ResultCache, out: Path) -> None:
    from scipy.stats import kendalltau, spearmanr

    rows = []
    for key, cfg in cfgs.items():
        proxy = [r["eval_val"]["map5095"] for r in cache.seeds(cfg, "proxy").values()]
        full = [r["val_map5095"] for r in runs if r["key"] == key]
        if proxy and full:
            rows.append({"key": key, "name": baseline_name(cfg) or "", "proxy_seeds": len(proxy),
                         "proxy_mean": round(mean_std(proxy)[0], 4), "full_seeds": len(full),
                         "full_mean": round(mean_std(full)[0], 4)})
    if len(rows) < 3:
        print("\nfidelity: need proxy and full results for at least 3 architectures")
        return
    p, f_ = [r["proxy_mean"] for r in rows], [r["full_mean"] for r in rows]
    tau, tau_p = kendalltau(p, f_)
    rho, rho_p = spearmanr(p, f_)
    write_csv(rows, out / "fidelity.csv")
    with open(out / "fidelity.csv", "a") as fh:
        fh.write(f"# kendall_tau,{tau:.4f},p,{tau_p:.4f},spearman_rho,{rho:.4f},p,{rho_p:.4f}\n")
    print(f"\nfidelity over {len(rows)} architectures (proxy mean vs full mean, val): "
          f"Kendall tau {tau:.3f} (p={tau_p:.3f}), Spearman rho {rho:.3f} (p={rho_p:.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="nas_config.yaml")
    ap.add_argument("--quiet", action="store_true", help="no per-epoch output")
    ap.add_argument("--show-log", action="store_true", help="also echo the raw Ultralytics training output")
    ap.add_argument("--baselines", nargs="*", default=DEFAULT_BASELINES, choices=list(BASELINES),
                    help="reference models to include (default: %(default)s)")
    ap.add_argument("--from-rescreen", type=int, default=0, metavar="K",
                    help="add the K best architectures from rescreen/rescreen.csv")
    ap.add_argument("--pareto", action="store_true", help="add every architecture on the search Pareto front")
    ap.add_argument("--keys", nargs="*", default=[], help="add architecture keys (see analysis/trials.csv)")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    set_output(verbose=not a.quiet, show_log=a.show_log)
    print(f"olive_nas {VERSION}")
    conf = load_config(a.config)
    if conf.get("keep_weights") == "none":
        print("note: keep_weights=none, so cached runs must be retrained to evaluate on test")

    cfgs = {config_key(BASELINES[REFERENCE]): BASELINES[REFERENCE]}
    cfgs.update({config_key(BASELINES[n]): BASELINES[n] for n in a.baselines})
    if a.from_rescreen:
        cfgs.update(from_rescreen(conf, a.from_rescreen))
    if a.pareto or a.keys:
        rows, _ = collect(conf)
        by_key = {r["key"]: json.loads(r["config"]) for r in rows}
        if a.pareto:
            cfgs.update({r["key"]: json.loads(r["config"]) for r in pareto_front(rows)})
        for k in a.keys:
            if k not in by_key:
                raise SystemExit(f"unknown key {k}")
            cfgs[k] = by_key[k]
    names = [baseline_name(c) or k for k, c in cfgs.items()]
    print(f"{len(cfgs)} architectures x {a.seeds} seeds: {', '.join(names)}")

    cache = ResultCache(conf["runs_dir"])
    out = Path(conf["runs_dir"]) / "final"
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for key, cfg in cfgs.items():
        cost = model_cost(write_yaml(cfg, Path(conf["runs_dir"]) / "models" / f"{key}.yaml"), conf["imgsz"])
        for seed in range(a.seeds):
            r = full_run(cfg, conf, seed, cache)
            row = {"key": key, "name": baseline_name(cfg) or "", "seed": seed,
                   "gflops": round(cost["gflops"], 2), "params": cost["params"], "epochs_run": r.get("epochs_run")}
            for split in ("val", "test"):
                for m in METRICS:
                    row[f"{split}_{m}"] = r[f"eval_{split}"][m]
            runs.append(row)
            print(f"    -> val {row['val_map5095']:.4f}  test {row['test_map5095']:.4f}")
            write_csv(runs, out / "runs.csv")  # keep partial results if interrupted

    ref_key = config_key(BASELINES[REFERENCE])
    ref_test = [r["test_map5095"] for r in runs if r["key"] == ref_key]
    summary = []
    for key in cfgs:
        rs = [r for r in runs if r["key"] == key]
        s = {"key": key, "name": rs[0]["name"], "gflops": rs[0]["gflops"], "params": rs[0]["params"],
             "n_seeds": len(rs)}
        for split in ("val", "test"):
            for m in METRICS:
                v = [r[f"{split}_{m}"] for r in rs if r[f"{split}_{m}"] is not None]
                mu, sd = mean_std(v) if v else (None, None)
                s[f"{split}_{m}_mean"] = round(mu, 4) if mu is not None else None
                s[f"{split}_{m}_std"] = round(sd, 4) if sd is not None else None
        c = compare([r["test_map5095"] for r in rs], ref_test)
        s[f"test_map5095_diff_vs_{REFERENCE}"] = round(c["diff"], 4)
        s["test_p_value"] = round(c["p_value"], 3) if c["p_value"] is not None else None
        s["test_verdict"] = "reference" if key == ref_key else verdict(c)
        summary.append(s)
    summary.sort(key=lambda s: s["gflops"])
    write_csv(summary, out / "summary.csv")

    print(f"\n{'name':<22} {'GFLOPs':>6} {'params':>9} {'val mAP50-95':>14} {'test mAP50-95':>15} "
          f"{'diff':>7} {'p':>6}  vs {REFERENCE}")
    for s in summary:
        print(f"{s['name'] or s['key']:<22} {s['gflops']:>6} {s['params']:>9} "
              f"{s['val_map5095_mean']:>7.4f}±{(s['val_map5095_std'] or 0):.4f} "
              f"{s['test_map5095_mean']:>8.4f}±{(s['test_map5095_std'] or 0):.4f} "
              f"{s[f'test_map5095_diff_vs_{REFERENCE}']:>+7.4f} {str(s['test_p_value']):>6}  {s['test_verdict']}")
    fidelity(cfgs, runs, cache, out)
    print("saved to", out)


if __name__ == "__main__":
    main()
