"""E8e: paper tables from runs_newtest.csv (e8d_rescore.py). "new" = the held-out test set.

Writes <out>/:
    final_table.csv   Table 9: cost, validation and test accuracy per architecture (mean, sd),
                      Welch test against --ref on the held-out test
    pairs_holm.csv    every pair of architectures: difference, Welch p, Holm-adjusted p
    regime_2x2.csv    Table 5: training regime x inference mode, validation and held-out test
    effects.csv       Table 8: P2 and P5 effects (Eq. effect) with standard errors
    summary.txt       the numbers quoted in the text, plus a check of the pre-labelling models
Environment: olive_extended (needs scipy).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from common import OUTPUTS, TILE_KEY
from newtest_stats import effects, kendall, mean_sd, pairwise, welch

LEVEL_SETS = {"p2p5": "-p2", "p5": "", "p2": "-p2p4", "none": "-p3p4"}  # suffix after yolo26{n,s}
NUMERIC = ("seed", "gflops", "params")


def r4(v):
    return None if v is None else round(v, 4)


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in NUMERIC or k.startswith(("val_", "new_")):
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    r[k] = None
    return rows


def vals(rows: list[dict], col: str) -> list[float]:
    return [r[col] for r in rows if r.get(col) is not None]


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def final_table(rows: list[dict], ref: str) -> tuple[list[dict], dict]:
    by = defaultdict(list)
    for r in rows:
        if r["regime"] == "tiles" and r["inference"] == "sahi":
            by[r["model"]].append(r)
    if ref not in by:
        raise SystemExit(f"--ref {ref!r} not found; models: {sorted(by)}")
    ref_new = vals(by[ref], "new_map5095")
    table = []
    for model, rs in by.items():
        row = {"model": model, "gflops": rs[0]["gflops"],
               "params_M": round(rs[0]["params"] / 1e6, 2) if rs[0]["params"] else None, "seeds": len(rs)}
        for split in ("val", "new"):
            for m in ("map50", "map5095", "f1"):
                mu, sd = mean_sd(vals(rs, f"{split}_{m}"))
                row[f"{split}_{m}_mean"], row[f"{split}_{m}_sd"] = r4(mu), r4(sd)
        c = welch(vals(rs, "new_map5095"), ref_new)
        row["new_diff_vs_ref"], row["new_p_vs_ref"] = r4(c["diff"]), None if c["p"] is None else round(c["p"], 3)
        table.append(row)
    table.sort(key=lambda t: t["gflops"] or 0)
    return table, by


def regime_table(rows: list[dict]) -> tuple[list[dict], dict]:
    cells = {}
    table = []
    for regime in ("full", "tiles"):
        for inference in ("standard", "sahi"):
            rs = [r for r in rows if r["key"] == TILE_KEY and r["regime"] == regime and r["inference"] == inference]
            cells[(regime, inference)] = rs
            row = {"training": regime, "inference": inference, "seeds": len(rs)}
            for split in ("val", "new"):
                for m in ("map50", "map5095", "f1"):
                    mu, sd = mean_sd(vals(rs, f"{split}_{m}"))
                    row[f"{split}_{m}_mean"], row[f"{split}_{m}_sd"] = r4(mu), r4(sd)
            table.append(row)
    return table, cells


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=OUTPUTS / "newtest" / "runs_newtest.csv")
    ap.add_argument("--out", type=Path, default=None, help="default: <folder of --runs>/tables")
    ap.add_argument("--ref", default="yolo26n-p3p4", help="reference model for the Welch column")
    ap.add_argument("--proposers", nargs="*", default=["yolo26n-p3p4", "yolo26s-p2", "yolo12s"],
                    help="models used for the pre-labels (for the bias check)")
    a = ap.parse_args()
    out = a.out or a.runs.parent / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.runs)
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    # Table 9 and pairwise tests
    table, by = final_table(rows, a.ref)
    write(out / "final_table.csv", table)
    pairs = []
    for split in ("val", "new"):
        for p in pairwise({m: vals(rs, f"{split}_map5095") for m, rs in by.items()}):
            pairs.append({"split": split, **{k: (r4(v) if isinstance(v, float) else v) for k, v in p.items()}})
    write(out / "pairs_holm.csv", pairs)

    ref = next(t for t in table if t["model"] == a.ref)
    say(f"Selected model {a.ref}: held-out test mAP50 {ref['new_map50_mean']} +- {ref['new_map50_sd']}, "
        f"mAP50-95 {ref['new_map5095_mean']} +- {ref['new_map5095_sd']}, F1 {ref['new_f1_mean']}")
    yolo26 = [t for t in table if t["model"] != "yolo12s"]  # the searched model is named by its key
    for split, label in (("val", "validation"), ("new", "held-out test")):
        means = [t[f"{split}_map5095_mean"] for t in yolo26 if t[f"{split}_map5095_mean"] is not None]
        if means:
            say(f"{len(means)} YOLO26 architectures, {label} mAP50-95: {min(means):.4f} to {max(means):.4f} "
                f"(range {max(means) - min(means):.4f})")
        adj = [p["p_holm"] for p in pairs if p["split"] == split and p["p_holm"] is not None]
        if adj:
            say(f"  Holm over {len(adj)} pairs ({label}): smallest adjusted p = {min(adj):.3f}")
    names = [t["model"] for t in yolo26 if t["val_map5095_mean"] is not None and t["new_map5095_mean"] is not None]
    if len(names) >= 3:
        pick = {t["model"]: t for t in yolo26}
        tau, p = kendall([pick[n]["val_map5095_mean"] for n in names], [pick[n]["new_map5095_mean"] for n in names])
        say(f"Kendall tau, validation vs held-out test ranking ({len(names)} YOLO26): {tau:.2f} (p = {p:.2f})")
    if "yolo12s" in by:
        y = next(t for t in table if t["model"] == "yolo12s")
        say(f"YOLO12s vs {a.ref}, held-out test: diff {y['new_diff_vs_ref']}, Welch p = {y['new_p_vs_ref']}")

    # Table 5
    reg, cells = regime_table(rows)
    write(out / "regime_2x2.csv", reg)
    say("")
    for r in reg:
        say(f"{r['training']:<5} {r['inference']:<8} n={r['seeds']}  val mAP50-95 {r['val_map5095_mean']}  "
            f"held-out test mAP50-95 {r['new_map5095_mean']} +- {r['new_map5095_sd']}")
    for split, label in (("val", "validation"), ("new", "held-out test")):
        t, f = vals(cells[("tiles", "sahi")], f"{split}_map5095"), vals(cells[("full", "sahi")], f"{split}_map5095")
        if t and f:
            c = welch(t, f)
            p = "n/a" if c["p"] is None else f"{c['p']:.2g}"
            say(f"tiles+SAHI minus full+SAHI ({label}): {c['diff']:+.4f}, Welch p = {p}")

    # Table 8
    eff = []
    for scale in ("n", "s"):
        group = {k: by.get(f"yolo26{scale}{suffix}") for k, suffix in LEVEL_SETS.items()}
        if any(v is None for v in group.values()):
            say(f"effects, scale {scale}: level-set models missing, skipped")
            continue
        for split in ("val", "new"):
            e = effects({k: vals(rs, f"{split}_map5095") for k, rs in group.items()})
            eff.append({"scale": scale, "split": split, "dP2": r4(e["dP2"]), "dP5": r4(e["dP5"]), "se": r4(e["se"])})
    if eff:
        write(out / "effects.csv", eff)
        say("")
        for e in eff:
            say(f"scale {e['scale']} {e['split']:<3}: dP2 {e['dP2']:+.4f}  dP5 {e['dP5']:+.4f}  (SE {e['se']:.4f})")

    # Pre-labelling bias check: do the proposal models move up from validation to the held-out test?
    say("\nRank by mAP50-95 (1 = best), validation -> held-out test; * = used for the pre-labels")
    order_val = sorted(table, key=lambda t: -(t["val_map5095_mean"] or 0))
    order_new = sorted(table, key=lambda t: -(t["new_map5095_mean"] or 0))
    rank_val = {t["model"]: i + 1 for i, t in enumerate(order_val)}
    for i, t in enumerate(order_new, 1):
        star = "*" if t["model"] in a.proposers else " "
        say(f"  {star} {t['model']:<24} {rank_val[t['model']]:>2} -> {i:>2}")

    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
