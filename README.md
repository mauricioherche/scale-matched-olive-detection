# Scale-Matched Training and Constrained Architecture Search for Olive Detection in UAV Imagery

Code for the paper of the same title (SN Computer Science, under review), an extension of
Morais et al., OL2A 2026.

The dataset is published separately: DATASET_DOI_TO_ADD.

## Layout

| Folder | Paper section | What it does |
| --- | --- | --- |
| `data_prep/` | 3.1 | Frame extraction from the UAV videos |
| `olive_label_refine/` | 3.1 | Label refinement of full frames (tiling, YOLO26n + SAM 3 proposals, Hungarian matching, stitching, missing-label mining), test-set pre-labelling by consensus (`scripts/prelabel_folder.py`), frame picking, and per-split tiling of the dataset (`scripts/tile_dataset.py`) |
| `olive_nas/` | 3.2 to 3.4 | Training recipe, SAHI evaluation, object-scale analysis (`scale_analysis.py`), the Optuna search under a GFLOPs budget, re-screening and the final multi-seed evaluation |
| `paper_runs/` | 3.2, 4, 5.1 | Full-image regime (E2), standard inference (E1), YOLO12s reference (E3), latency (E4), test-set assembly, re-scoring and tables (E8), error audit (E9) |

Each folder has its own README or module docstrings with the exact commands.

## Setup

```bash
pip install -r requirements.txt
```

Paths: data and results live next to the code, in `datasets/` and `outputs/` at the repository root
(both ignored by git). The configs use paths relative to their own folder, and scripts are run from
the folder that holds them. Expected data layout:

```
datasets/
  olive_dataset/   untiled images: train/, valid/, test/ (images/ and labels/), data_full.yaml
  olive_tiles640/  640-pixel tiles of each split, data.yaml (from tile_dataset.py)
```

`paper_runs/common.py` takes the root from the `OLIVE_ROOT` environment variable if it is set.

## Run order (paper)

1. Tile each split: `olive_label_refine/scripts/tile_dataset.py`
2. Search and final evaluation: see `olive_nas/README.md` (pilot, run_search, analyze, rescreen, final_eval, scale_analysis)
3. Full-image regime, standard inference, YOLO12s, latency: `paper_runs/e2_*.py`, `e1_*.py`, `e3_*.py`, `e4_*.py`
4. Test set and tables: `paper_runs/e8c_build_test.py`, `e8d_rescore.py`, `e8e_tables.py`
5. Error audit: `paper_runs/e9a_make_audit.py`, then `e9b_score_audit.py`

## License

MIT, see `LICENSE`.

## Citation

CITATION_TO_ADD
