"""Small statistics helpers for comparing architectures over several seeds."""

from __future__ import annotations

import math
import statistics


def mean_std(v: list[float]) -> tuple[float, float | None]:
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else None)


def compare(a: list[float], b: list[float]) -> dict:
    """Difference of means (a - b) with Welch's t-test.

    With 3 seeds per side the test has little power: treat p < 0.05 as "clearly
    different" and anything else as "not distinguishable", not as "equal".
    """
    out = {"diff": statistics.mean(a) - statistics.mean(b), "p_value": None}
    if len(a) > 1 and len(b) > 1:
        from scipy.stats import ttest_ind

        t = ttest_ind(a, b, equal_var=False)
        out["p_value"] = None if math.isnan(t.pvalue) else float(t.pvalue)
    return out


def verdict(c: dict) -> str:
    p = c["p_value"]
    if p is None:
        return "n/a (need >= 2 seeds each)"
    if p < 0.05:
        return "better" if c["diff"] > 0 else "worse"
    return "not distinguishable"
