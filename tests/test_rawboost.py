"""F-004: RawBoost-style augmentation op (Tak et al. 2022: impulsive signal-dependent + stationary coloured noise)."""

from __future__ import annotations

import numpy as np

from vf.audio.augment import Augmenter, rawboost
from vf.config import AugmentCfg

SR = 16000


def _speech(seed: int = 0) -> np.ndarray:
    t = np.arange(2 * SR) / SR
    rng = np.random.default_rng(seed)
    return (0.3 * np.sin(2 * np.pi * 180 * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def test_rawboost_keeps_length_and_range() -> None:
    y = rawboost(_speech(), SR, np.random.default_rng(0))
    assert y.shape == (2 * SR,) and y.dtype == np.float32
    assert np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_rawboost_changes_signal_but_keeps_it_recognisable() -> None:
    x = _speech()
    y = rawboost(x, SR, np.random.default_rng(0))
    assert not np.allclose(x, y)
    snr = 10 * np.log10(np.sum(x.astype(np.float64) ** 2) / np.sum((y - x).astype(np.float64) ** 2))
    assert 5.0 < snr < 45.0


def test_rawboost_is_deterministic_for_a_seed() -> None:
    x = _speech()
    a = rawboost(x, SR, np.random.default_rng(7))
    b = rawboost(x, SR, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_augmenter_applies_and_records_rawboost() -> None:
    aug = Augmenter(AugmentCfg(enabled=True, p=1.0, ops=["rawboost"]), SR)
    y, ops = aug(_speech(), np.random.default_rng(0))
    assert [o["op"] for o in ops] == ["rawboost"]
    assert not np.allclose(y, _speech())
