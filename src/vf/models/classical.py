"""Classical baselines on time-pooled cepstra: LR, RF, SVM(RBF). Grid search uses validation only."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vf.data.guard import assert_not_protected
from vf.eval.metrics import eer
from vf.train import imbalance

DEFAULT_GRIDS: dict[str, dict[str, list[Any]]] = {
    "lr": {"C": [0.01, 0.1, 1.0, 10.0]},
    "rf": {"n_estimators": [200, 500], "max_depth": [None, 16], "min_samples_leaf": [1, 5]},
    "svm": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.001]},
}


def pool_stats(feats: np.ndarray) -> np.ndarray:
    """[..., dims, frames] -> [..., 2*dims] (mean and std over time)."""
    return np.concatenate([feats.mean(-1), feats.std(-1)], axis=-1)


def class_weight_for(balance: str, y: np.ndarray, threshold: float) -> str | None:
    """Map the training `balance` setting to sklearn's class_weight, matching the neural loop's rule.

    sklearn's "balanced" gives n / (2 * count) per class, the same weights as `imbalance.class_weights`.
    Classical models have no sampler, so `balanced_sampler` also maps to weighting.
    """
    counts = np.bincount(y.astype(int), minlength=2)
    ratio = int(counts.max()) / max(int(counts.min()), 1)
    strategy = imbalance.resolve_strategy(balance, float(ratio), threshold)
    return "balanced" if strategy in ("class_weight", "balanced_sampler") else None


def make(kind: str, seed: int, **params: Any) -> Pipeline:
    if kind == "lr":
        clf = LogisticRegression(max_iter=2000, random_state=seed, **params)
    elif kind == "rf":
        clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    elif kind == "svm":
        clf = SVC(kernel="rbf", random_state=seed, **params)
    else:
        raise ValueError(kind)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    clf = model.named_steps["clf"]
    if hasattr(clf, "decision_function"):
        return model.decision_function(X)
    p = model.predict_proba(X)[:, 1]
    return np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1))


@dataclass
class GridResult:
    kind: str
    best_params: dict[str, Any]
    best_val_eer: float
    trials: list[dict[str, Any]] = field(default_factory=list)


def grid_search(kind: str, Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray, seed: int,
                val_split: str = "val", grid: dict[str, list[Any]] | None = None,
                class_weight: str | None = None) -> tuple[Pipeline, GridResult]:
    assert_not_protected(val_split, "select hyperparameters")
    grid = grid or DEFAULT_GRIDS[kind]
    keys = sorted(grid)
    best: tuple[float, dict[str, Any], Pipeline] | None = None
    trials = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        m = make(kind, seed, class_weight=class_weight, **params).fit(Xtr, ytr)
        e, _ = eer(score(m, Xval), yval)
        trials.append({**params, "val_eer": e})
        if best is None or e < best[0]:
            best = (e, params, m)
    assert best is not None
    return best[2], GridResult(kind, best[1], best[0], trials)
