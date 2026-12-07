"""Write evaluation results to disk (JSON, CSV, plots, markdown comparison)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_clean(obj), indent=2))


def write_csv(rows: list[dict], path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def save_eval(result: dict, out_dir, name: str, plot: bool = True):
    out = Path(out_dir) / name
    write_json(result["summary"], out / "summary.json")
    write_csv(result["per_image"], out / "per_image.csv")
    write_csv(result["sweep"], out / "conf_sweep.csv")
    if plot and not result["summary"].get("constant_scores"):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return out
        sw = result["sweep"]
        c = [d["conf"] for d in sw]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        ax[0].plot(c, [d["precision"] for d in sw], label="Precision")
        ax[0].plot(c, [d["recall"] for d in sw], label="Recall")
        ax[0].plot(c, [d["f1"] for d in sw], label="F1")
        s = result["summary"]
        ax[0].axvline(s["best_f1_conf"], ls="--", lw=0.8, c="grey")
        ax[0].set_xlabel("Confidence threshold"); ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=8)
        ax[0].set_title(f"best F1 {s['best_f1']:.3f} @ {s['best_f1_conf']:.2f}", fontsize=9)
        ax[1].plot([d["recall"] for d in sw], [d["precision"] for d in sw])
        ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
        ax[1].set_xlim(0, 1.02); ax[1].set_ylim(0, 1.02)
        ax[1].set_title(f"AP50 {s['ap50']:.3f}", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "curves.png", dpi=150); plt.close(fig)
    return out


def comparison_markdown(rows: list[tuple[str, str, dict]]) -> str:
    """rows: (prediction name, reference name, summary dict)."""
    hdr = ("| Labels | Reference | Images | Ref. objects | Pred. objects | P | R | F1 | "
           "AP50 | AP50:95 | Mean IoU | Count MAE | Count bias |")
    lines = [hdr, "|" + "---|" * 13]
    for name, ref, s in rows:
        def f(k, d=3):
            v = s.get(k)
            return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"
        ap = "n/a (no scores)" if s.get("constant_scores") else f("ap50")
        ap2 = "n/a" if s.get("constant_scores") else f("ap50_95")
        lines.append(f"| {name} | {ref} | {s['n_images']} | {s['n_ref']} | {s['n_pred_at_conf']} | "
                     f"{f('precision')} | {f('recall')} | {f('f1')} | {ap} | {ap2} | "
                     f"{f('mean_iou_matched')} | {f('count_mae', 2)} | {f('count_bias', 2)} |")
    return "\n".join(lines)
