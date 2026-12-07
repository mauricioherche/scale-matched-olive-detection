"""E9b: score the error audit once audit.csv is filled in.

For each model and error type: the share of each verdict (1 real olive, 2 cannot tell,
3 not an olive) with 95% Wilson intervals, also split by the automatic flag. Combined with the
error counts in run.json, it gives the sentences for the paper, e.g. the share of false positives
that are olives missing from the labels.

    python e9b_score_audit.py
    python e9b_score_audit.py --audit-dir ../outputs/error_audit

Output: summary.csv and summary.txt in the audit folder.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from common import OUTPUTS
from error_audit import wilson

VERDICTS = {"1": "real olive", "2": "cannot tell", "3": "not an olive"}


def read_csv(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=";,\t")
    return list(csv.DictReader(text.splitlines(), dialect=dialect))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", type=Path, default=OUTPUTS / "error_audit")
    a = ap.parse_args()

    answers = {r["id"].strip(): r for r in read_csv(a.audit_dir / "audit.csv")}
    key = read_csv(a.audit_dir / "key.csv")
    run = json.loads((a.audit_dir / "run.json").read_text())

    missing, bad = [], []
    groups: dict[tuple, list[str]] = defaultdict(list)
    for k in key:
        v = (answers.get(k["id"].strip(), {}).get("verdict") or "").strip()
        if not v:
            missing.append(k["id"])
            continue
        if v not in VERDICTS:
            bad.append(f"{k['id']}={v}")
            continue
        groups[(k["model"], k["type"], "all")].append(v)
        groups[(k["model"], k["type"], k["flag"])].append(v)
    if bad:
        raise SystemExit("verdicts must be 1, 2 or 3; check: " + ", ".join(bad))

    rows, lines = [], []
    for (model, typ, flag), vs in sorted(groups.items()):
        n = len(vs)
        row = {"model": model, "type": typ, "flag": flag, "n": n}
        for code, label in VERDICTS.items():
            k = vs.count(code)
            lo, hi = wilson(k, n)
            row[f"{label}_n"] = k
            row[f"{label}_share"] = round(k / n, 3) if n else None
            row[f"{label}_ci95"] = f"{lo:.2f}-{hi:.2f}"
        rows.append(row)

    lines.append(f"Reviewed {sum(len(v) for (m, t, f), v in groups.items() if f == 'all')} crops"
                 + (f"; {len(missing)} without a verdict: {', '.join(missing[:20])}" if missing else ""))
    for model, st in run["models"].items():
        lines.append(f"\n{model}: threshold {st['threshold']:.3f}, P {st['precision']:.3f}, R {st['recall']:.3f}, "
                     f"F1 {st['f1']:.3f}; {st['false_positives']} false positives {st['fp_flags']}, "
                     f"{st['false_negatives']} false negatives {st['fn_flags']}")
        for typ, what in (("FP", "false positives"), ("FN", "false negatives")):
            r = next((r for r in rows if r["model"] == model and r["type"] == typ and r["flag"] == "all"), None)
            if not r:
                continue
            lines.append(f"  {what} (n = {r['n']}): real olive {r['real olive_share']:.0%} [{r['real olive_ci95']}], "
                         f"cannot tell {r['cannot tell_share']:.0%}, not an olive {r['not an olive_share']:.0%}")
            for r2 in rows:
                if r2["model"] == model and r2["type"] == typ and r2["flag"] != "all":
                    lines.append(f"    {r2['flag']:<15} n = {r2['n']:>3}: real olive {r2['real olive_share']:.0%}, "
                                 f"cannot tell {r2['cannot tell_share']:.0%}, not an olive {r2['not an olive_share']:.0%}")

    with open(a.audit_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (a.audit_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {a.audit_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
