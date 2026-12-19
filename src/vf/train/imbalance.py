"""Class / generator imbalance inspection. Corrections are applied only when imbalance is material."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler


def inspect(df: pd.DataFrame) -> dict[str, Any]:
    cls = df["label"].value_counts().to_dict()
    ratio = max(cls.values()) / max(min(cls.values()), 1) if len(cls) == 2 else float("inf")
    per_gen = df.groupby("generator_id").size().to_dict()
    return {"class_counts": {int(k): int(v) for k, v in cls.items()}, "ratio": float(ratio),
            "per_generator": {str(k): int(v) for k, v in per_gen.items()}}


def resolve_strategy(requested: str, ratio: float, threshold: float) -> str:
    if requested != "auto":
        return requested
    return "class_weight" if ratio > threshold else "none"


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=2).astype(float)
    w = counts.sum() / (2 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def balanced_sampler(labels: np.ndarray, seed: int) -> WeightedRandomSampler:
    w = class_weights(labels).numpy()[labels.astype(int)]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(w.astype(float).tolist(), num_samples=len(labels), replacement=True,
                                 generator=g)
