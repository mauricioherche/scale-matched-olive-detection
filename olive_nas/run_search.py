"""Optuna driver: one study per GFLOPs budget.

    python run_search.py --budget s --n-trials 40
    python run_search.py --budget n --n-trials 30
    python run_search.py --budget m --n-trials 30

Each study maximizes SAHI mAP50-95 on the full-crop validation set, subject to
GFLOPs <= budget. Safe to stop (Ctrl+C) and rerun: everything lives in an
SQLite database plus a results cache, and the study continues where it stopped.

How a trial goes:
  1. TPE proposes a config (the first trials are the enqueued baselines, then
     `startup_trials` random ones, then TPE proper).
  2. GFLOPs are computed in ~1 s. Over budget -> trial is pruned immediately
     (no training). TPE ranks pruned trials as bad, so it learns to avoid them,
     and they never enter the importance analysis.
  3. Already evaluated config -> cached result is returned (no training).
  4. Otherwise the candidate trains in a subprocess. Every epoch its tile-val
     mAP50-95 is reported, and the median pruner can stop it early.
  5. The finished model is scored on the validation set; that score is the objective.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import optuna

from cache import ResultCache
from config import VERSION, load_config
from cost import model_cost
from search_space import BASELINES, baseline_name, config_key, suggest_config, to_optuna_params
from trial_runner import run_candidate, run_dir_for, say, set_output
from yaml_builder import write_yaml

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


def storage_url(conf: dict) -> str:
    db = Path(conf["runs_dir"]) / "optuna.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db.as_posix()}"


def make_study(conf: dict, budget: str) -> optuna.Study:
    sampler = optuna.samplers.TPESampler(
        seed=conf.get("seed", 0),
        n_startup_trials=conf["sampler"]["startup_trials"] + len(BASELINES),
        multivariate=True,
        group=True,  # handles the conditional op_p5 parameter
    )
    pruner = optuna.pruners.PercentilePruner(
        percentile=float(conf["pruner"].get("percentile", 50.0)),
        n_startup_trials=conf["pruner"]["startup_trials"],
        n_warmup_steps=conf["pruner"]["warmup_epochs"],
    )
    study = optuna.create_study(
        study_name=f"olive_nas_{budget}",
        storage=storage_url(conf),
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    name = "SAHI mAP50-95 (val)" if conf.get("objective", "tiles") == "sahi" else "tile mAP50-95 (val)"
    if study.metric_names != [name]:
        study.set_metric_names([name])
    if not study.user_attrs.get("baselines_enqueued"):
        for b in BASELINES.values():
            study.enqueue_trial(to_optuna_params(b), skip_if_exists=True)
        study.set_user_attr("baselines_enqueued", True)
        study.set_user_attr("budget_gflops", conf["budgets_gflops"][budget])
    return study


def make_objective(conf: dict, budget: str):
    limit = float(conf["budgets_gflops"][budget])
    cache = ResultCache(conf["runs_dir"])
    seed = conf.get("seed", 0)
    root = Path(conf["runs_dir"])

    def objective(trial: optuna.Trial) -> float:
        cfg = suggest_config(trial)
        key = config_key(cfg)
        trial.set_user_attr("key", key)
        trial.set_user_attr("config", json.dumps(cfg))
        trial.set_user_attr("baseline", baseline_name(cfg) or "")

        cost = model_cost(write_yaml(cfg, root / "models" / f"{key}.yaml"), conf["imgsz"])
        for k, v in cost.items():
            trial.set_user_attr(k, v)
        name = baseline_name(cfg) or "searched"
        if cost["gflops"] > limit:
            trial.set_user_attr("status", "over_budget")
            say(f"#{trial.number:<4} skip   {cost['gflops']:6.1f} GFLOPs > {limit:g} budget  [{name}]")
            raise optuna.TrialPruned()
        say(f"#{trial.number:<4} start  {cost['gflops']:6.1f} GFLOPs  [{name}] {describe(cfg)}")

        result = cache.get(cfg, "proxy", seed)
        if result is not None:
            trial.set_user_attr("status", "cached")
            say("    already evaluated earlier, reusing the cached result")
        else:
            trial.set_user_attr("trained", True)

            def on_epoch(epoch: int, value: float) -> bool:
                trial.report(value, epoch)
                return trial.should_prune()

            result = run_candidate(cfg, conf, run_dir_for(conf, cfg, "proxy", seed), "proxy", seed, "val", on_epoch)
            if result["status"] == "pruned":
                trial.set_user_attr("status", "pruned")
                trial.set_user_attr("pruned_epoch", result["epoch"])
                raise optuna.TrialPruned()
            cache.put(cfg, result, "proxy", seed)
            trial.set_user_attr("status", "trained")

        s = result["eval_val"]
        for k in ("map50", "precision", "recall", "f1", "ms_per_image"):
            trial.set_user_attr(f"val_{k}", s[k])
        trial.set_user_attr("tile_val_best_map5095", result.get("tile_val_best_map5095"))
        trial.set_user_attr("train_time_s", result.get("train_time_s"))
        trial.set_user_attr("batch", result.get("batch"))
        return s["map5095"]

    return objective


def describe(cfg: dict) -> str:
    """Compact one-line description of a config."""
    ops = f"{cfg['op_hi']}/{cfg['op_p4']}" + (f"/{cfg['op_p5']}" if "op_p5" in cfg else "")
    return (f"{cfg['scale']} {cfg['levels']} ops={ops} n={cfg['n_td']}/{cfg['n_bu']} "
            f"w={cfg['neck_width']} {cfg['downsample']}")


def requeue_pruned(study: optuna.Study, min_epoch: int) -> int:
    """Enqueue again every architecture pruned at or after `min_epoch` (once each).

    Pruned runs are not cached, so these are retrained under the current pruner."""
    done = set(study.user_attrs.get("requeued_keys", []))
    evaluated = {t.user_attrs.get("key") for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE}
    added = []
    for t in study.trials:
        ua = t.user_attrs
        key = ua.get("key")
        if (ua.get("status") == "pruned" and ua.get("pruned_epoch", 0) >= min_epoch
                and key not in done and key not in evaluated and key not in added):
            study.enqueue_trial(json.loads(ua["config"]))
            added.append(key)
    if added:
        study.set_user_attr("requeued_keys", sorted(done | set(added)))
    return len(added)


def n_trained(study: optuna.Study) -> int:
    return sum(1 for t in study.trials if t.user_attrs.get("trained"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="nas_config.yaml")
    ap.add_argument("--budget", required=True, help="key of budgets_gflops in the config (e.g. n, s, m)")
    ap.add_argument("--n-trials", type=int, default=40, help="number of candidates actually TRAINED in this study")
    ap.add_argument("--max-attempts", type=int, default=None, help="safety cap on total trials (default 25 x n-trials)")
    ap.add_argument("--requeue-pruned-after", type=int, default=None, metavar="EPOCH",
                    help="retrain (once) architectures that were pruned at or after this epoch")
    ap.add_argument("--quiet", action="store_true", help="only one summary line per trial")
    ap.add_argument("--show-log", action="store_true", help="also echo the raw Ultralytics training output")
    a = ap.parse_args()
    set_output(verbose=not a.quiet, show_log=a.show_log)
    print(f"olive_nas {VERSION}")

    conf = load_config(a.config)
    if a.budget not in conf["budgets_gflops"]:
        raise SystemExit(f"budget {a.budget!r} not in {list(conf['budgets_gflops'])}")
    study = make_study(conf, a.budget)
    objective = make_objective(conf, a.budget)
    if a.requeue_pruned_after is not None:
        print(f"re-queued {requeue_pruned(study, a.requeue_pruned_after)} architectures "
              f"pruned at epoch >= {a.requeue_pruned_after}")
    max_attempts = a.max_attempts or 25 * a.n_trials
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print(f"study olive_nas_{a.budget}: budget {conf['budgets_gflops'][a.budget]} GFLOPs, "
          f"{n_trained(study)} trained so far, target {a.n_trials}")
    attempts, consecutive_failures = 0, 0
    while n_trained(study) < a.n_trials and attempts < max_attempts:
        attempts += 1
        t0 = time.time()
        finished = []
        study.optimize(objective, n_trials=1, catch=(RuntimeError,),
                       callbacks=[lambda _s, tr: finished.append(tr)])
        t = finished[-1]
        ua = t.user_attrs
        status = ua.get("status", t.state.name.lower())
        if t.state == optuna.trial.TrialState.FAIL:
            consecutive_failures += 1
            print(f"#{t.number} FAILED (see {Path(conf['runs_dir']) / 'trials' / ua.get('key', '?')}/proxy_s*/log.txt)")
            if consecutive_failures >= 3:
                raise SystemExit("3 failures in a row; fix the problem (paths? data?) and rerun.")
            continue
        consecutive_failures = 0
        if status == "over_budget":
            continue
        val = f"{t.value:.4f}" if t.value is not None else "-"
        best = study.best_value if any(x.state.name == "COMPLETE" for x in study.trials) else float("nan")
        print(f"#{t.number:<4} {status:<8} {ua.get('gflops', 0):6.1f} GFLOPs  val mAP50-95 {val:<7} "
              f"best {best:.4f}  [{ua.get('baseline') or ua.get('key')}]  {time.time() - t0:5.0f}s  "
              f"({n_trained(study)}/{a.n_trials} trained)", flush=True)
        print("-" * 100, flush=True)

    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print("done. Best:", study.best_trial.user_attrs.get("config"), f"= {study.best_value:.4f}")
    else:
        print("done. No completed trials yet.")


if __name__ == "__main__":
    main()
