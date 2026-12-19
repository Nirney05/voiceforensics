"""F-001: classical models must correct material class imbalance the same way the neural loop does."""

from __future__ import annotations

import numpy as np
import pytest

from vf.models import classical


def _imbalanced(n_major: int = 880, n_minor: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Gaussians; label 0 (genuine) is the minority, as in ASVspoof 2019 LA."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, (n_minor, 4)), rng.normal(0.8, 1.0, (n_major, 4))])
    y = np.array([0] * n_minor + [1] * n_major)
    return X, y


@pytest.mark.parametrize("balance,expected", [
    ("auto", "balanced"),
    ("class_weight", "balanced"),
    ("balanced_sampler", "balanced"),
    ("none", None),
])
def test_class_weight_for_imbalanced_labels(balance: str, expected: str | None) -> None:
    _, y = _imbalanced()
    assert classical.class_weight_for(balance, y, threshold=3.0) == expected


def test_class_weight_for_auto_leaves_balanced_labels_alone() -> None:
    y = np.array([0] * 100 + [1] * 120)
    assert classical.class_weight_for("auto", y, threshold=3.0) is None


@pytest.mark.parametrize("kind,grid", [
    ("lr", {"C": [1.0]}),
    ("rf", {"n_estimators": [20], "max_depth": [4], "min_samples_leaf": [1]}),
    ("svm", {"C": [1.0], "gamma": ["scale"]}),
])
def test_grid_search_builds_weighted_estimators(kind: str, grid: dict) -> None:
    X, y = _imbalanced()
    model, _ = classical.grid_search(kind, X, y, X, y, seed=1, grid=grid, class_weight="balanced")
    assert model.named_steps["clf"].class_weight == "balanced"


def test_balanced_weighting_raises_minority_recall() -> None:
    X, y = _imbalanced()
    Xv, yv = _imbalanced(seed=1)
    grid = {"C": [1.0]}
    plain, _ = classical.grid_search("lr", X, y, Xv, yv, seed=1, grid=grid)
    weighted, _ = classical.grid_search("lr", X, y, Xv, yv, seed=1, grid=grid, class_weight="balanced")

    def minority_recall(m) -> float:
        return float((m.predict(Xv)[yv == 0] == 0).mean())

    assert minority_recall(weighted) > minority_recall(plain) + 0.2
