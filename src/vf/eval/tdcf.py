"""Tandem detection cost function, ASVspoof 2019 ("legacy") formulation.

Re-implemented from the published formulation (Kinnunen et al., Odyssey 2018 / ASVspoof 2019 evaluation
plan) so it can be unit-tested; OFFICIAL numbers must come from the organisers' scripts
(https://github.com/asvspoof-challenge/2021 ships EER and min t-DCF code; the 2021 challenge uses a
revised t-DCF). `official_scoring.py` writes score files for those scripts.

Sign convention: the official CM scores are "higher = bona fide". Our scores are "higher = synthetic",
so this module negates them internally. t-DCF only applies where the protocol supplies ASV scores
(ASVspoof 2019 LA); elsewhere report EER and AUC only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    Pspoof: float = 0.05
    Cmiss_asv: float = 1.0
    Cfa_asv: float = 10.0
    Cmiss_cm: float = 1.0
    Cfa_cm: float = 10.0

    @property
    def Ptar(self) -> float:
        return (1 - self.Pspoof) * 0.99

    @property
    def Pnon(self) -> float:
        return (1 - self.Pspoof) * 0.01


def det_curve(target: np.ndarray, nontarget: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Miss / false-alarm rates over all thresholds; target = positive class with HIGH scores."""
    n_t, n_n = len(target), len(nontarget)
    allsc = np.concatenate([target, nontarget])
    lab = np.concatenate([np.ones(n_t), np.zeros(n_n)])
    order = np.argsort(allsc, kind="mergesort")
    lab = lab[order]
    tar_trial_sums = np.cumsum(lab)
    non_trial_sums = n_n - (np.arange(1, n_t + n_n + 1) - tar_trial_sums)
    frr = np.concatenate([[0.0], tar_trial_sums / n_t])
    far = np.concatenate([[1.0], non_trial_sums / n_n])
    thr = np.concatenate([[allsc[order[0]] - 0.001], allsc[order]])
    return frr, far, thr


def asv_error_rates(tar: np.ndarray, non: np.ndarray, spoof: np.ndarray) -> tuple[float, float, float]:
    """(Pfa_asv, Pmiss_asv, Pmiss_spoof_asv) at the ASV EER threshold (target vs non-target)."""
    frr, far, thr = det_curve(tar, non)
    i = int(np.argmin(np.abs(frr - far)))
    t = thr[i]
    return float(np.mean(non >= t)), float(np.mean(tar < t)), float(np.mean(spoof < t))


def min_tdcf(synthetic_scores: np.ndarray, genuine_scores: np.ndarray, Pfa_asv: float, Pmiss_asv: float,
             Pmiss_spoof_asv: float, cost: CostModel = CostModel()) -> tuple[float, np.ndarray]:
    """Normalised min t-DCF and the full normalised curve. Inputs use our 'higher = synthetic' convention."""
    bona = -np.asarray(genuine_scores, float)
    spoof = -np.asarray(synthetic_scores, float)
    Pmiss_cm, Pfa_cm, _ = det_curve(bona, spoof)
    C1 = cost.Ptar * (cost.Cmiss_cm - cost.Cmiss_asv * Pmiss_asv) - cost.Pnon * cost.Cfa_asv * Pfa_asv
    C2 = cost.Cfa_cm * cost.Pspoof * (1 - Pmiss_spoof_asv)
    if C1 < 0 or C2 < 0:
        raise ValueError("negative t-DCF cost coefficient: check ASV error rates / cost model")
    tdcf = C1 * Pmiss_cm + C2 * Pfa_cm
    norm = tdcf / min(C1, C2)
    return float(norm.min()), norm
