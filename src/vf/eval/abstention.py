"""Three-state decisions with abstention; thresholds fixed on validation (rule 1).

likely_genuine  if p <  t_low
likely_synthetic if p >  t_high
inconclusive    otherwise
t_high is the smallest threshold whose false-discovery rate on validation is <= target_risk, t_low the
largest whose false-omission rate is <= target_risk, each requiring min_support samples on that side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from vf.data.guard import assert_not_protected

Decision = Literal["likely_genuine", "likely_synthetic", "inconclusive"]


@dataclass
class ThreeState:
    t_low: float
    t_high: float
    target_risk: float = 0.05
    fitted_on: str = ""

    def decide(self, p: float) -> Decision:
        if p > self.t_high:
            return "likely_synthetic"
        if p < self.t_low:
            return "likely_genuine"
        return "inconclusive"

    def decide_many(self, p: np.ndarray) -> np.ndarray:
        return np.where(p > self.t_high, "likely_synthetic", np.where(p < self.t_low, "likely_genuine", "inconclusive"))

    def to_dict(self) -> dict[str, object]:
        return {"t_low": self.t_low, "t_high": self.t_high, "target_risk": self.target_risk, "fitted_on": self.fitted_on}


def fit_three_state(p_val: np.ndarray, y_val: np.ndarray, split: str, target_risk: float = 0.05,
                    min_support: int = 20) -> ThreeState:
    assert_not_protected(split, "fit abstention thresholds")
    p, y = np.asarray(p_val, float), np.asarray(y_val, int)
    cand = np.unique(np.concatenate([p, [0.5]]))
    t_high, t_low = 1.0, 0.0
    for t in cand:  # ascending: first t meeting FDR target -> widest synthetic region
        sel = p > t
        if sel.sum() >= min_support and np.mean(y[sel] == 0) <= target_risk:
            t_high = float(t)
            break
    for t in cand[::-1]:  # descending: first t meeting FOR target -> widest genuine region
        sel = p < t
        if sel.sum() >= min_support and np.mean(y[sel] == 1) <= target_risk:
            t_low = float(t)
            break
    if t_low > t_high:  # regions would overlap: collapse to a single cut at the midpoint
        mid = (t_low + t_high) / 2
        t_low = t_high = mid
    return ThreeState(t_low, t_high, target_risk, split)


def coverage_risk(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict[str, list[float] | float]:
    """Selective risk vs coverage when keeping the most confident fraction (confidence = |p - threshold|)."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    order = np.argsort(-np.abs(p - threshold), kind="mergesort")
    err = ((p[order] >= threshold).astype(int) != y[order]).astype(float)
    k = np.arange(1, len(p) + 1)
    risk = np.cumsum(err) / k
    cov = k / len(p)
    return {"coverage": cov.tolist(), "risk": risk.tolist(), "aurc": float(np.trapezoid(risk, cov))}


def operating_point(p: np.ndarray, y: np.ndarray, ts: ThreeState) -> dict[str, float]:
    d = ts.decide_many(np.asarray(p, float))
    y = np.asarray(y, int)
    decided = d != "inconclusive"
    wrong = ((d == "likely_synthetic") & (y == 0)) | ((d == "likely_genuine") & (y == 1))
    return {"coverage": float(decided.mean()), "selective_risk": float(wrong[decided].mean()) if decided.any() else 0.0,
            "abstain_rate": float((~decided).mean())}
