"""Post-hoc calibration on validation data from training-seen generators only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from vf.data.guard import assert_not_protected


def _nll(z: np.ndarray, y: np.ndarray) -> float:
    # numerically stable binary cross-entropy on logits
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


@dataclass
class TemperatureScaler:
    """p = sigmoid(z / T), z = logit(synthetic) - logit(genuine). T fitted by NLL on validation."""

    temperature: float = 1.0
    fitted_on: str = ""

    def fit(self, logits: np.ndarray, labels: np.ndarray, split: str) -> TemperatureScaler:
        assert_not_protected(split, "calibrate")
        z, y = np.asarray(logits, float), np.asarray(labels, float)
        res = minimize_scalar(lambda lt: _nll(z / np.exp(lt), y), bounds=(-5, 5), method="bounded",
                              options={"xatol": 1e-6})
        self.temperature = float(np.exp(res.x))
        self.fitted_on = split
        return self

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        return sigmoid(np.asarray(logits, float) / self.temperature)

    def to_dict(self) -> dict[str, object]:
        return {"method": "temperature", "temperature": self.temperature, "fitted_on": self.fitted_on}
