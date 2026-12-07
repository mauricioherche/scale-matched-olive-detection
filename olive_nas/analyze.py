"""Summarize all studies: trial table, Pareto front, parameter importances.

    python analyze.py

Writes to <runs_dir>/analysis/:
    trials.csv        every trained (complete) trial of every study
    pareto.csv        non-dominated architectures (min GFLOPs, max validation mAP50-95)
    pareto.png/.pdf   GFLOPs vs SAHI mAP50-95, baselines labelled, front highlighted
    importances.csv   parameter importances per study
    status.csv        trial counts per study and status
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import optuna

from config import load_config
from run_search import storage_url

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


def collect(conf: dict) -> tuple[list[dict], dict]:
    storage = storage_url(conf)
    rows, status = [], {}
    for name in optuna.get_all_study_names(storage):
        study = optuna.load_study(study_name=name, storage=storage)
        status[name] = Counter(t.user_attrs.get("status", t.state.name.lower()) for t in study.trials)
        for t in study.trials:
            if t.state != optuna.trial.TrialState.COMPLETE:
                continue
            ua = t.user_attrs
            rows.append({
                "study": name, "trial": t.number, "key": ua["key"], "baseline": ua.get("baseline", ""),
                "gflops": round(ua["gflops"], 2), "params": ua["params"],
                "val_map5095": round(t.value, 4), "val_map50": round(ua.get("val_map50", float("nan")), 4),
                "val_f1": round(ua.get("val_f1", float("nan")), 4),
                "tile_val_best_map5095": ua.get("tile_val_best_map5095"),
                "status": ua.get("status"), "config": ua["config"],
            })
    return rows, status


def unique_by_key(rows: list[dict]) -> list[dict]:
    seen = {}
    for r in rows:
        if r["key"] not in seen or r["val_map5095"] > seen[r["key"]]["val_map5095"]:
            seen[r["key"]] = r
    return list(seen.values())


def pareto_front(rows: list[dict]) -> list[dict]:
    """Non-dominated set for (minimize gflops, maximize val_map5095)."""
    front, best = [], -1.0
    for r in sorted(unique_by_key(rows), key=lambda r: (r["gflops"], -r["val_map5095"])):
        if r["val_map5095"] > best:
            front.append(r)
            best = r["val_map5095"]
    return front


def plot(rows: list[dict], front: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    u = unique_by_key(rows)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter([r["gflops"] for r in u], [r["val_map5095"] for r in u], s=14, c="0.65", label="searched", zorder=2)
    ax.plot([r["gflops"] for r in front], [r["val_map5095"] for r in front], "-o", c="#1f5fa8", ms=5,
            lw=1.5, label="Pareto front", zorder=3)
    for r in u:
        if r["baseline"]:
            ax.scatter(r["gflops"], r["val_map5095"], marker="s", s=28, c="#c0392b", zorder=4)
            ax.annotate(r["baseline"], (r["gflops"], r["val_map5095"]), fontsize=7,
                        xytext=(4, -9), textcoords="offset points")
    ax.set_xlabel("GFLOPs (640 px)")
    ax.set_ylabel("mAP50-95 (validation)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def importances(conf: dict) -> list[dict]:
    storage = storage_url(conf)
    rows = []
    for name in optuna.get_all_study_names(storage):
        study = optuna.load_study(study_name=name, storage=storage)
        if sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) < 5:
            continue
        try:
            imp = optuna.importance.get_param_importances(study)  # fANOVA
            method = "fanova"
        except Exception:  # e.g. scikit-learn missing
            imp = optuna.importance.get_param_importances(
                study, evaluator=optuna.importance.PedAnovaImportanceEvaluator())
            method = "ped-anova"
        rows += [{"study": name, "method": method, "param": k, "importance": round(v, 4)} for k, v in imp.items()]
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="nas_config.yaml")
    a = ap.parse_args()
    conf = load_config(a.config)
    out = Path(conf["runs_dir"]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    rows, status = collect(conf)
    if not rows:
        raise SystemExit("no completed trials yet")
    front = pareto_front(rows)
    write_csv(sorted(rows, key=lambda r: (r["study"], -r["val_map5095"])), out / "trials.csv")
    write_csv(front, out / "pareto.csv")
    write_csv([{"study": s, **dict(c)} for s, c in status.items()], out / "status.csv")
    write_csv(importances(conf), out / "importances.csv")
    plot(rows, front, out / "pareto")

    print(f"{len(unique_by_key(rows))} unique trained architectures; Pareto front:")
    for r in front:
        tag = f" ({r['baseline']})" if r["baseline"] else ""
        print(f"  {r['gflops']:6.1f} GFLOPs  {r['val_map5095']:.4f}  {r['key']}{tag}  {json.loads(r['config'])}")
    print("saved to", out)


if __name__ == "__main__":
    main()
