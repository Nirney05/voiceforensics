"""The single preprocessing path used by training, evaluation and the API (rule 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vf import PREPROCESSING_CODE_VERSION
from vf.audio.amplitude import apply_amplitude_policy
from vf.audio.io import load
from vf.audio.quality import quality_flags
from vf.audio.resample import resample, resample_metadata, to_mono
from vf.config import AudioCfg, config_hash


def preprocessing_version(cfg: AudioCfg) -> str:
    return f"pp{PREPROCESSING_CODE_VERSION}-{config_hash(cfg, 10)}"


@dataclass
class Processed:
    wave: np.ndarray
    sample_rate: int
    meta: dict[str, Any] = field(default_factory=dict)


class Preprocessor:
    def __init__(self, cfg: AudioCfg):
        self.cfg = cfg
        self.version = preprocessing_version(cfg)

    def __call__(self, src: str | Path | bytes | tuple[np.ndarray, int]) -> Processed:
        if isinstance(src, tuple):
            x, sr = src
        else:
            x, sr = load(src)
        channels = 1 if x.ndim == 1 else x.shape[1]
        y = to_mono(x)
        y = resample(y, sr, self.cfg.sample_rate, self.cfg.resample)
        q = quality_flags(y, self.cfg.sample_rate, self.cfg)  # measured before DC removal / gain
        y = y - float(np.mean(y)) if len(y) else y  # DC removal, identical for both classes
        y, g = apply_amplitude_policy(y, self.cfg.amplitude_policy, self.cfg.target_peak, self.cfg.target_rms_dbfs)
        q["processed_rms_dbfs"] = float(20 * np.log10(np.sqrt(np.mean(np.square(y, dtype=np.float64))) + 1e-12))
        meta = {
            "preprocessing_version": self.version,
            "original_sample_rate": sr,
            "original_channels": channels,
            "resample": resample_metadata(sr, self.cfg.sample_rate, self.cfg.resample),
            "amplitude_policy": self.cfg.amplitude_policy,
            "gain": g,
            "quality": q,
        }
        return Processed(y.astype(np.float32), self.cfg.sample_rate, meta)
