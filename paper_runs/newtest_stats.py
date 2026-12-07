"""Statistics for the held-out test tables (E8): seed summaries, Welch's t-test, Holm correction,
Kendall's tau and the 2 x 2 effects of the P2 and P5 outputs (Eq. effect)."""

from __future__ import annotations

import math
import statistics
from itertools import combinations


def mean_sd(v) -> tuple[float | None, float | None]:
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else None)


def welch(a: list[float], b: list[float]) -> dict:
    """Difference of means (a - b) and Welch's t-test p-value."""
    out = {"diff": statistics.mean(a) - statistics.mean(b) if a and b else None, "p": None}
    if len(a) > 1 and len(b) > 1:
        from scipy.stats import ttest_ind

        p = ttest_ind(a, b, equal_var=False).pvalue
        out["p"] = None if math.isnan(p) else float(p)
    return out


def holm(pvals: list[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values, in the input order (None entries are ignored)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m, running = len(idx), 0.0
    adj: list[float | None] = [None] * len(pvals)
    for rank, i in enumerate(sorted(idx, key=lambda i: pvals[i])):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def pairwise(groups: dict[str, list[float]]) -> list[dict]:
    """Welch test for every pair of groups, with Holm-adjusted p-values."""
    rows = []
    for a, b in combinations(sorted(groups), 2):
        c = welch(groups[a], groups[b])
        rows.append({"a": a, "b": b, "diff": c["diff"], "p": c["p"]})
    for r, adj in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = adj
    return rows


def kendall(x: list[float], y: list[float]) -> tuple[float, float]:
    from scipy.stats import kendalltau

    tau, p = kendalltau(x, y)
    return float(tau), float(p)


def effects(cells: dict[str, list[float]]) -> dict:
    """2 x 2 effects of P2 and P5 at one scale.

    cells: 'p2p5' (P2-P5), 'p5' (P3-P5, stock), 'p2' (P2-P4), 'none' (P3-P4) -> seed values.
        dP2 = 1/2 [(p2p5 - p5) + (p2 - none)]
        dP5 = 1/2 [(p2p5 - p2) + (p5 - none)]
    Both share the standard error 1/2 sqrt(sum_i s_i^2 / n_i).
    """
    m = {k: statistics.mean(v) for k, v in cells.items()}
    se = 0.5 * math.sqrt(sum(statistics.variance(v) / len(v) for v in cells.values()))
    return {
        "dP2": 0.5 * ((m["p2p5"] - m["p5"]) + (m["p2"] - m["none"])),
        "dP5": 0.5 * ((m["p2p5"] - m["p2"]) + (m["p5"] - m["none"])),
        "se": se,
    }
