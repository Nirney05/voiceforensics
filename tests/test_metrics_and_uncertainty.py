"""Metrics with known answers, t-DCF sanity, bootstrap and seed statistics, calibration, abstention, OOD."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from vf.data.guard import LockedSplitError
from vf.eval import metrics, tdcf
from vf.eval.abstention import coverage_risk, fit_three_state, operating_point
from vf.eval.calibration import TemperatureScaler, sigmoid
from vf.eval.ood import MahalanobisOOD, ensemble_disagreement, ood_auroc
from vf.eval.stats import bootstrap_ci, paired_bootstrap, permutation_test, seed_summary


def _gauss(n: int, d: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = np.concatenate([rng.normal(0, 1, n), rng.normal(d, 1, n)])
    return s, np.concatenate([np.zeros(n), np.ones(n)]).astype(int)


def test_eer_gaussian_known_answer() -> None:
    s, y = _gauss(100_000, 2.0)
    e, t = metrics.eer(s, y)
    assert e == pytest.approx(norm.cdf(-1.0), abs=0.004)  # EER = Phi(-d/2)
    assert t == pytest.approx(1.0, abs=0.03)               # equal-variance threshold at d/2


def test_eer_uniform_overlap_known_answer() -> None:
    rng = np.random.default_rng(1)
    n = 200_000
    s = np.concatenate([rng.uniform(0, 1, n), rng.uniform(0.5, 1.5, n)])
    y = np.r_[np.zeros(n), np.ones(n)].astype(int)
    assert metrics.eer(s, y)[0] == pytest.approx(0.25, abs=0.003)


def test_eer_edge_cases() -> None:
    y = np.array([0, 0, 1, 1])
    assert metrics.eer(np.array([0.1, 0.2, 0.8, 0.9]), y)[0] == 0.0
    assert metrics.eer(np.array([0.9, 0.8, 0.2, 0.1]), y)[0] == 1.0  # convention is NOT silently flipped
    s, yy = _gauss(50_000, 0.0)
    assert metrics.eer(s, yy)[0] == pytest.approx(0.5, abs=0.01)
    with pytest.raises(ValueError):
        metrics.eer(np.array([0.1, 0.2]), np.array([1, 1]))


def test_ece_perfect_and_miscalibrated() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, len(p)) < p).astype(int)
    assert metrics.ece(p, y) < 0.01
    assert metrics.ece(np.clip(p * 1.6 - 0.3, 0, 1), y) > 0.05


def test_min_tdcf_bounds() -> None:
    rng = np.random.default_rng(0)
    gen, syn = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    m, _ = tdcf.min_tdcf(syn, gen, Pfa_asv=0.05, Pmiss_asv=0.05, Pmiss_spoof_asv=0.5)
    assert m == pytest.approx(1.0, abs=0.02)   # uninformative CM: no better than accepting / rejecting everything
    perfect, _ = tdcf.min_tdcf(syn + 100, gen, 0.05, 0.05, 0.5)
    assert perfect == pytest.approx(0.0, abs=1e-9)


def test_asv_error_rates() -> None:
    rng = np.random.default_rng(0)
    pfa, pmiss, pspoof = tdcf.asv_error_rates(rng.normal(3, 1, 4000), rng.normal(0, 1, 4000), rng.normal(2.5, 1, 4000))
    assert pfa == pytest.approx(pmiss, abs=0.01) and pspoof > pmiss


def test_bootstrap_ci_covers_truth_and_cluster_mode() -> None:
    s, y = _gauss(400, 2.0, 3)
    ci = bootstrap_ci(lambda a, b: metrics.eer(a, b)[0], s, y, 300, seed=0)
    assert ci["ci_lo"] <= norm.cdf(-1.0) <= ci["ci_hi"]
    groups = np.repeat(np.arange(80), 10)
    ci_c = bootstrap_ci(lambda a, b: metrics.eer(a, b)[0], s, y, 200, seed=0, groups=groups)
    assert ci_c["n_boot"] > 150


def test_paired_tests_detect_real_difference() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(500)].astype(int)
    weak = y * 1.0 + rng.normal(0, 1.2, 1000)
    strong = y * 1.0 + rng.normal(0, 0.4, 1000)
    pb = paired_bootstrap(lambda a, b: metrics.eer(a, b)[0], weak, strong, y, 300)
    assert pb["delta"] < 0 and pb["ci_hi"] < 0 and pb["p_value"] < 0.05
    same = permutation_test(lambda a, b: metrics.eer(a, b)[0], weak, weak + rng.normal(0, 1e-3, 1000), y, 200)
    assert same["p_value"] > 0.2


def test_seed_summary() -> None:
    s = seed_summary([0.10, 0.12, 0.11])
    assert s["ci_lo"] < 0.11 < s["ci_hi"] and s["std"] == pytest.approx(0.01)
    assert np.isnan(seed_summary([0.1])["std"])  # one run: no claim possible


def test_temperature_recovers_known_temperature() -> None:
    rng = np.random.default_rng(0)
    z_true = rng.normal(0, 2, 50_000)
    y = (rng.uniform(size=len(z_true)) < sigmoid(z_true)).astype(int)
    ts = TemperatureScaler().fit(z_true * 3.0, y, "val")  # logits overconfident by x3
    assert ts.temperature == pytest.approx(3.0, rel=0.05)
    with pytest.raises(LockedSplitError):
        TemperatureScaler().fit(z_true, y, "test")


def test_three_state_respects_target_risk_on_validation() -> None:
    s, y = _gauss(3000, 3.0, 1)
    p = sigmoid(s - 1.5)
    ts = fit_three_state(p, y, "val", target_risk=0.05, min_support=20)
    op = operating_point(p, y, ts)
    assert ts.t_low <= ts.t_high and op["selective_risk"] <= 0.05 + 1e-9 and 0 < op["coverage"] < 1
    assert ts.decide(0.999) == "likely_synthetic" and ts.decide(0.001) == "likely_genuine"
    cr = coverage_risk(p, y)
    assert cr["risk"][len(p) // 10] <= cr["risk"][-1] + 1e-9  # confident subset has lower risk
    with pytest.raises(LockedSplitError):
        fit_three_state(p, y, "external")


def test_ood_and_ensemble() -> None:
    rng = np.random.default_rng(0)
    tr = rng.normal(0, 1, (500, 8))
    lab = (rng.uniform(size=500) < 0.5).astype(int)
    tr[lab == 1] += 1.0
    m = MahalanobisOOD().fit(tr, lab).calibrate_threshold(rng.normal(0, 1, (200, 8)), "val")
    far = rng.normal(6, 1, (100, 8))
    assert ood_auroc(m.score(rng.normal(0, 1, (100, 8))), m.score(far)) > 0.95
    e = ensemble_disagreement(np.array([[0.1, 0.9], [0.1, 0.1], [0.1, 0.5]]))
    assert e["std"][0] < 1e-9 < e["std"][1] and e["mutual_info"][1] > e["mutual_info"][0]
