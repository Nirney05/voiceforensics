"""Load a JSON OOD artifact tied to one checkpoint and preprocessing version."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vf.eval.ood import MahalanobisOOD
from vf.inference import RunArtifacts
from vf.utils.repro import sha256_file


def load_domain(path: Path, expected: str, run: RunArtifacts) -> MahalanobisOOD:
    if path.stat().st_size > 8 * 1024**2 or sha256_file(path) != expected:
        raise ValueError("OOD artifact size or hash is invalid")
    data = json.loads(path.read_text())
    if (data["method"] != "mahalanobis" or data["checkpoint_sha256"] != run.checkpoint_sha256
            or data["preprocessing_version"] != run.preprocessing_version or data["fitted_on"] != "val"):
        raise ValueError("OOD artifact does not match the validated model")
    means, precision = np.asarray(data["means"], float), np.asarray(data["precision"], float)
    threshold = float(data["threshold"])
    if (means.ndim != 2 or means.shape[0] != 2 or not 1 <= means.shape[1] <= 1024
            or precision.shape != (means.shape[1], means.shape[1])
            or not np.isfinite(means).all() or not np.isfinite(precision).all()
            or not np.isfinite(threshold) or threshold < 0
            or not np.allclose(precision, precision.T) or np.min(np.linalg.eigvalsh(precision)) <= 0):
        raise ValueError("OOD statistics are invalid")
    return MahalanobisOOD(means=means, precision=precision, threshold=threshold, meta={"fitted_on": "val"})
