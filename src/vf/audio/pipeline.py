"""The single preprocessing path used by training, evaluation and the API (rule 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vf import PREPROCESSING_CODE_VERSION
from vf.audio.amplitude import apply_amplitude_policy
from vf.audio.io import load
from vf.audio.quality import _frame_energy_dbfs, quality_flags
from vf.audio.resample import resample, resample_metadata, to_mono
from vf.config import AudioCfg, config_hash


def trim_silence(x: np.ndarray, sr: int, frame_ms: float, top_db: float,
                 floor_dbfs: float | None = None) -> tuple[np.ndarray, int, int]:
    """Drop leading/trailing frames more than `top_db` below the loudest frame. Returns (y, lead, trail) in samples.

    Leading silence differs between genuine and spoofed ASVspoof 2019 LA clips (F-002), so leaving it in lets a model
    win on silence alone. A clip whose loudest frame is under `floor_dbfs` is treated as silent and left unchanged.
    """
    n = max(1, int(sr * frame_ms / 1000))
    if len(x) < n:
        return x, 0, 0
    e = _frame_energy_dbfs(x, sr, frame_ms)
    if floor_dbfs is not None and e.max() < floor_dbfs:
        return x, 0, 0
    loud = np.flatnonzero(e >= e.max() - top_db)
    lead = int(loud[0]) * n
    end = min(len(x), (int(loud[-1]) + 1) * n)
    if loud[-1] == len(e) - 1:
        end = len(x)  # keep the tail shorter than one frame when the last full frame is loud
    return x[lead:end], lead, len(x) - end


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
        trim = None
        if self.cfg.trim_silence:
            y, lead, trail = trim_silence(y, self.cfg.sample_rate, self.cfg.silence_frame_ms, self.cfg.trim_top_db,
                                          self.cfg.silence_threshold_dbfs)
            trim = {"leading_s": lead / self.cfg.sample_rate, "trailing_s": trail / self.cfg.sample_rate}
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
        if trim is not None:
            meta["trim"] = trim
            meta["model_quality"] = quality_flags(y, self.cfg.sample_rate, self.cfg)  # what the model sees
        return Processed(y.astype(np.float32), self.cfg.sample_rate, meta)
