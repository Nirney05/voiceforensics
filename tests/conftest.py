from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vf.data import builders, integrity
from vf.toy import make_toy_corpus

SR = 16000


@pytest.fixture(scope="session")
def toy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_toy_corpus(tmp_path_factory.mktemp("toy"), n_speakers=6, n_genuine=3, n_per_gen=1, seed=7,
                           syllables=(5, 12))


@pytest.fixture(scope="session")
def toy_manifest(toy_dir: Path) -> pd.DataFrame:
    raw = builders.toy(toy_dir)
    good, bad = integrity.apply_scan(raw, integrity.scan(raw, toy_dir))
    good["preprocessing_version"] = "pp-test"
    assert list(bad["audio_id"]) == ["corrupt"]
    return good


def sine(freq: float, sr: int = SR, dur: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def speechlike(seed: int = 0, dur: float = 3.0) -> np.ndarray:
    from vf.toy import Speaker, render

    rng = np.random.default_rng(seed)
    x = render(Speaker("s", 140.0, 1.0), int(dur * 5), rng)
    return (0.3 * x / (np.abs(x).max() + 1e-9)).astype(np.float32)
