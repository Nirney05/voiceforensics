"""Amplitude policy: none | peak | rms. One policy for both classes; the choice is ablated later."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def apply_amplitude_policy(x: np.ndarray, policy: str, target_peak: float = 0.95,
                           target_rms_dbfs: float = -23.0) -> tuple[np.ndarray, float]:
    """Return (scaled signal, linear gain applied)."""
    if policy == "none":
        return x, 1.0
    if policy == "peak":
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        gain = target_peak / (peak + EPS) if peak > 0 else 1.0
    elif policy == "rms":
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        gain = (10 ** (target_rms_dbfs / 20)) / (rms + EPS) if rms > 0 else 1.0
    else:
        raise ValueError(f"unknown amplitude policy {policy!r}")
    y = x * gain
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1.0:  # rms normalisation can push peaks over full scale: limit by rescaling, never clip
        y = y / peak
        gain = gain / peak
    return y.astype(np.float32), float(gain)
