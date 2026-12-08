"""Detection metrics. Convention: label 1 = synthetic = positive; higher score = more likely synthetic.

EER: computed from the empirical ROC by linear interpolation between the two operating points where
FNR - FPR changes sign. Thresholds reported here are for analysis only; deployed thresholds always
come from validation data (eval.threshold_from = validation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _check(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(int).ravel()
    if s.shape != y.shape:
        raise ValueError("scores and labels differ in length")
    if not np.isfinite(s).all():
        raise ValueError("non-finite scores")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("need both classes to compute this metric")
    return s, y


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return (EER, threshold at EER). Predict synthetic when score >= threshold."""
    s, y = _check(scores, labels)
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    fnr = 1.0 - tpr
    d = fnr - fpr                       # starts at +1, ends at -1, non-increasing
    i = int(np.argmax(d <= 0))
    if d[i] == 0 or i == 0:
        t = thr[i] if np.isfinite(thr[i]) else thr[min(i + 1, len(thr) - 1)]
        return float(fpr[i]), float(t)
    w = d[i - 1] / (d[i - 1] - d[i])    # fraction along the ROC segment where FNR == FPR
    e = fpr[i - 1] + w * (fpr[i] - fpr[i - 1])
    t_prev = thr[i - 1] if np.isfinite(thr[i - 1]) else thr[i]
    return float(e), float(t_prev + w * (thr[i] - t_prev))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    s, y = _check(scores, labels)
    return float(roc_auc_score(y, s))


def prf(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    s, y = _check(scores, labels)
    pred = s >= threshold
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def reliability(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict[str, list[Any]]:
    """Positive-class reliability: per equal-width bin, mean predicted P(synthetic) vs observed frequency."""
    p = np.clip(np.asarray(probs, float), 0, 1)
    y = np.asarray(labels).astype(int)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    conf: list[float] = []
    freq: list[float] = []
    cnt: list[int] = []
    for b in range(n_bins):
        m = idx == b
        cnt.append(int(m.sum()))
        conf.append(float(p[m].mean()) if m.any() else float("nan"))
        freq.append(float(y[m].mean()) if m.any() else float("nan"))
    return {"edges": edges.tolist(), "confidence": conf, "frequency": freq, "count": cnt}


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of P(synthetic) (equal-width bins, count-weighted |freq - conf|)."""
    r = reliability(probs, labels, n_bins)
    n = sum(r["count"])
    return float(sum(c * abs(f - p) for c, f, p in zip(r["count"], r["frequency"], r["confidence"]) if c) / max(n, 1))


def summary(scores: np.ndarray, labels: np.ndarray, threshold: float | None = None,
            probs: np.ndarray | None = None, n_bins: int = 15) -> dict[str, Any]:
    """All headline metrics. `threshold` must come from validation; if None, metrics needing one are omitted."""
    e, t_eer = eer(scores, labels)
    out: dict[str, Any] = {"eer": e, "auc": auc(scores, labels), "n": int(len(labels)),
                           "n_synthetic": int(np.sum(labels)), "eer_threshold_this_set": t_eer}
    if threshold is not None:
        out.update(prf(scores, labels, threshold))
        out["threshold"] = float(threshold)
    if probs is not None:
        out["ece"] = ece(probs, labels, n_bins)
    return out
