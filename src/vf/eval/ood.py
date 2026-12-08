"""Out-of-distribution signals: Mahalanobis distance to training embeddings, ensemble disagreement."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from vf.data.guard import assert_not_protected


@dataclass
class MahalanobisOOD:
    """Class-conditional means, shared Ledoit-Wolf covariance; score = min distance over classes."""

    quantile: float = 0.95
    means: np.ndarray | None = None
    precision: np.ndarray | None = None
    threshold: float = float("inf")
    meta: dict = field(default_factory=dict)

    def fit(self, emb: np.ndarray, labels: np.ndarray) -> MahalanobisOOD:
        emb, labels = np.asarray(emb, float), np.asarray(labels, int)
        self.means = np.stack([emb[labels == c].mean(0) for c in (0, 1)])
        centered = emb - self.means[labels]
        self.precision = LedoitWolf().fit(centered).precision_
        return self

    def score(self, emb: np.ndarray) -> np.ndarray:
        assert self.means is not None and self.precision is not None
        emb = np.asarray(emb, float)
        d = [np.einsum("nd,dk,nk->n", emb - m, self.precision, emb - m) for m in self.means]
        return np.sqrt(np.maximum(np.min(np.stack(d), axis=0), 0))

    def calibrate_threshold(self, emb_val: np.ndarray, split: str) -> MahalanobisOOD:
        assert_not_protected(split, "set the OOD threshold")
        self.threshold = float(np.quantile(self.score(emb_val), self.quantile))
        self.meta = {"fitted_on": split, "quantile": self.quantile}
        return self

    def flag(self, emb: np.ndarray) -> np.ndarray:
        return self.score(emb) > self.threshold


def ensemble_disagreement(probs: np.ndarray) -> dict[str, np.ndarray]:
    """probs [members, n] of P(synthetic). Returns std and mutual information (epistemic part, nats)."""
    p = np.clip(np.asarray(probs, float), 1e-7, 1 - 1e-7)
    mean = p.mean(0)

    def h(q: np.ndarray) -> np.ndarray:
        return -(q * np.log(q) + (1 - q) * np.log(1 - q))

    return {"mean": mean, "std": p.std(0), "mutual_info": h(mean) - h(p).mean(0)}


def ood_auroc(score_in: np.ndarray, score_out: np.ndarray) -> float:
    y = np.concatenate([np.zeros(len(score_in)), np.ones(len(score_out))])
    return float(roc_auc_score(y, np.concatenate([score_in, score_out])))
