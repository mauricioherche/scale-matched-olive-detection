# olive_nas: neck/head architecture search for YOLO26 olive detection

Searches the neck and detection head of YOLO26 (backbone fixed, COCO-pretrained) with
Optuna, maximizing **validation mAP50-95** (tile val split, or SAHI on full images) under a **GFLOPs budget**.

## Install

```bash
pip install -r requirements.txt
```

Needs a PyTorch build with CUDA 12.8+ for the RTX 50-series (Blackwell).

## Data layout

Edit the top of `nas_config.yaml`. The tile dataset plays three roles:

| split | used for |
|---|---|
| `train` | fitting the weights |
| `val` | per-epoch validation, pruning, and the search objective (`objective: tiles`) |
| `test` | nothing during the search; only `final_eval.py` reports it |

`objective: sahi` instead scores each candidate with SAHI on **full, untiled** images
(`sahi_val_images`, `test_images`). Use it only if those images were split before tiling,
so that no image has tiles in train and also appears in val/test.

The `train:` block mirrors `scripts/train_yolo.py`; the Albumentations list lives in
`augmentations.py`. Keep both in sync with your training script.

## Run order

```bash
# 0. pilot: run-to-run noise of one architecture (3 proxy runs)
python pilot.py seeds --arch yolo26s-p2 --n 3

# 1. search, one study per GFLOPs budget (Ctrl+C at any time, rerun to resume)
python run_search.py --budget s --n-trials 30
python run_search.py --budget n --n-trials 40
python run_search.py --budget m --n-trials 10
#    retrain architectures that an earlier, stricter pruner stopped late:
python run_search.py --budget s --n-trials 30 --requeue-pruned-after 30

# 2. tables, Pareto plot, parameter importances
python analyze.py

# 3. re-screen the best candidates with 3 seeds each (single runs are only a first filter)
python rescreen.py --top 6 --seeds 3 --archs yolo26s yolo26s-p2p4

# 4. final: full schedule, 3 seeds, val + test, plus the proxy-vs-full fidelity check
python final_eval.py --from-rescreen 3 --seeds 3

# what the P2 / P5 outputs do on the tiles
python scale_analysis.py boxes --split train,val
python scale_analysis.py heads --weights <best.pt of a P2-P5 model> --split val
```

`evaluate_sahi.py` also works on its own for any weights:
`python evaluate_sahi.py --weights best.pt --images path/to/images`.

## Modules

| file | role |
|---|---|
| `search_space.py` | choices, sampling from an Optuna trial, reference baselines |
| `yaml_builder.py` | config to Ultralytics YAML (backbone identical to stock YOLO26) |
| `weights.py` | backbone-only transfer from `yolo26{n,s,m}.pt` |
| `cost.py` | GFLOPs and parameters before training |
| `train_candidate.py` | trains + evaluates one candidate (runs as a subprocess) |
| `trial_runner.py` | launches it, follows progress for pruning, retries on CUDA OOM |
| `evaluate.py` | scores weights on val/test (tiles or SAHI, per `objective`) |
| `evaluate_sahi.py` | SAHI inference + mAP with Ultralytics' matching rule |
| `augmentations.py` | the Albumentations list from your training script |
| `cache.py` | results cache, so no architecture is trained twice |
| `run_search.py` | Optuna driver |
| `pilot.py`, `analyze.py` | pilot checks, analysis |
| `rescreen.py` | top candidates re-trained with extra seeds, ranked by mean |
| `final_eval.py` | full-schedule multi-seed evaluation on val + test, fidelity check |
| `scale_analysis.py` | object sizes per stride, and which output level makes each detection |
| `stats.py` | mean/std and Welch t-test helpers |

## Search space

| parameter | choices |
|---|---|
| `scale` (backbone, pretrained) | n, s, m |
| `levels` (detection outputs) | P3-P5, P2-P5, P2-P4 |
| `op_hi` (P2/P3 neck blocks) | C3k2, C3k2-C3k, C2f, C2fCIB |
| `op_p4`, `op_p5` (P4/P5 neck blocks) | the above + C3k2-attention, A2C2f |
| `n_td`, `n_bu` (top-down / bottom-up repeats) | 1, 2, 3 |
| `neck_width` | 0.5, 0.75, 1.0 |
| `downsample` | Conv, SCDown |

The stock `yolo26{n,s,m}` and `yolo26{n,s,m}-p2` are points in this space (their generated
YAMLs are tensor-for-tensor identical to the Ultralytics ones). They and four neck variants
are enqueued as the first trials of every study.

## How the Optuna part works (short version)

- A **study** is one search, stored in `runs/olive_nas/optuna.db`. A **trial** is one candidate.
- The **sampler** (TPE) proposes candidates. The first ones are the baselines, then
  `startup_trials` random ones; after that TPE models which choices give high scores
  and proposes more of those.
- Candidates above the GFLOPs budget are rejected in about a second, without training.
- During training, each epoch's tile-validation mAP is reported. The **percentile pruner**
  stops a run whose best value so far is below the 25th percentile of completed runs at
  the same epoch (never before `warmup_epochs`). Run-to-run noise (~0.007 mAP) is close to
  the differences between candidates, so only clearly weak runs are stopped.
- The objective of a finished run is its validation mAP50-95 (see `objective`).
- Pruning only works for single-objective studies in Optuna, so instead of one
  multi-objective search there is one study per budget. Each study's winner is a point
  on the accuracy vs GFLOPs trade-off; `analyze.py` draws the front over all trials.

## Outputs

```
runs/olive_nas/
  optuna.db                    all studies
  trials/<key>/proxy_s0/       one folder per run (model.yaml, log.txt, progress.jsonl, result.json, weights)
  cache/                       results per (architecture, schedule, seed)
  models/                      generated YAMLs
  pilot/                       seed_noise.csv, fidelity.csv
  analysis/                    trials.csv, pareto.csv/.png/.pdf, importances.csv, status.csv
  final/                       runs.csv, summary.csv
```
