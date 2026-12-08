"""Uncertainty over seeds and resamples: multi-seed summaries, bootstrap CIs, paired tests (rule 5)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import stats as st

Metric = Callable[[np.ndarray, np.ndarray], float]


def seed_summary(values: Sequence[float], ci: float = 0.95,
                 bounds: tuple[float, float] | None = None) -> dict[str, float]:
    """Mean, sample std and a t-interval over seeds. With one seed, std/CI are NaN (no claim possible).
    `bounds` clips the interval to the metric's valid range (a t-interval knows nothing about [0, 1])."""
    v = np.asarray(values, float)
    n = len(v)
    mean = float(v.mean()) if n else float("nan")
    if n < 2:
        return {"mean": mean, "std": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": n}
    sd = float(v.std(ddof=1))
    h = float(st.t.ppf(0.5 + ci / 2, n - 1) * sd / np.sqrt(n))
    lo, hi = mean - h, mean + h
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return {"mean": mean, "std": sd, "ci_lo": lo, "ci_hi": hi, "n": n}


def fmt(s: dict[str, float], pct: bool = True, digits: int = 2) -> str:
    k = 100 if pct else 1
    if not np.isfinite(s.get("std", np.nan)):
        return f"{s['mean'] * k:.{digits}f} (1 run)"
    return f"{s['mean'] * k:.{digits}f} ± {s['std'] * k:.{digits}f} [{s['ci_lo'] * k:.{digits}f}, {s['ci_hi'] * k:.{digits}f}]"


def _resample_idx(labels: np.ndarray, rng: np.random.Generator, groups: np.ndarray | None) -> np.ndarray:
    if groups is None:  # stratified: keep class counts fixed
        idx = [rng.choice(np.where(labels == c)[0], size=int(np.sum(labels == c)), replace=True) for c in (0, 1)]
        return np.concatenate(idx)
    ug = np.unique(groups)  # cluster bootstrap: resample whole speakers (scores within speaker correlate)
    pick = rng.choice(ug, size=len(ug), replace=True)
    pos = {g: np.where(groups == g)[0] for g in ug}
    return np.concatenate([pos[g] for g in pick])


def bootstrap_ci(metric: Metric, scores: np.ndarray, labels: np.ndarray, n: int = 1000, ci: float = 0.95,
                 seed: int = 0, groups: np.ndarray | None = None) -> dict[str, float]:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = _resample_idx(y, rng, groups)
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(metric(s[i], y[i]))
    lo, hi = np.percentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"point": float(metric(s, y)), "ci_lo": float(lo), "ci_hi": float(hi), "n_boot": len(vals)}


def paired_bootstrap(metric: Metric, scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                     n: int = 1000, ci: float = 0.95, seed: int = 0, groups: np.ndarray | None = None) -> dict[str, Any]:
    """Distribution of metric(b) - metric(a) on shared resamples. Negative delta = b has lower EER."""
    a, b, y = np.asarray(scores_a, float), np.asarray(scores_b, float), np.asarray(labels, int)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        i = _resample_idx(y, rng, groups)
        if len(np.unique(y[i])) < 2:
            continue
        deltas.append(metric(b[i], y[i]) - metric(a[i], y[i]))
    d = np.asarray(deltas)
    lo, hi = np.percentile(d, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
    return {"delta": float(metric(b, y) - metric(a, y)), "ci_lo": float(lo), "ci_hi": float(hi), "p_value": p,
            "n_boot": len(d)}


def permutation_test(metric: Metric, scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                     n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Paired permutation test: swap system scores per trial at random. Scores must be on a common scale
    (use calibrated log-odds); raw scores from different models are not exchangeable."""
    a, b, y = np.asarray(scores_a, float), np.asarray(scores_b, float), np.asarray(labels, int)
    obs = metric(b, y) - metric(a, y)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n):
        swap = rng.random(len(y)) < 0.5
        aa, bb = np.where(swap, b, a), np.where(swap, a, b)
        if abs(metric(bb, y) - metric(aa, y)) >= abs(obs) - 1e-12:
            count += 1
    return {"delta": float(obs), "p_value": (count + 1) / (n + 1), "n_perm": n}
