"""Mono conversion and true (band-limited sinc) resampling.

Never "resample" by rewriting the header sample rate; this module actually interpolates.
"""

from __future__ import annotations

from math import gcd

import numpy as np

from vf.config import ResampleCfg


def to_mono(x: np.ndarray) -> np.ndarray:
    """[frames, channels] or [frames] -> [frames], by channel averaging."""
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    return x.mean(axis=1).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int, cfg: ResampleCfg | None = None) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    cfg = cfg or ResampleCfg()
    try:
        import torch
        import torchaudio.functional as AF

        y = AF.resample(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), sr_in, sr_out,
                        lowpass_filter_width=cfg.lowpass_filter_width, rolloff=cfg.rolloff,
                        resampling_method=cfg.method, beta=cfg.beta if cfg.method == "sinc_interp_kaiser" else None)
        return y.numpy().astype(np.float32)
    except ImportError:  # pragma: no cover - fallback keeps the pipeline usable without torchaudio
        from scipy.signal import resample_poly

        g = gcd(sr_in, sr_out)
        return resample_poly(x, sr_out // g, sr_in // g, window=("kaiser", cfg.beta)).astype(np.float32)


def resample_metadata(sr_in: int, sr_out: int, cfg: ResampleCfg) -> dict[str, object]:
    return {"sr_in": sr_in, "sr_out": sr_out, "resampled": sr_in != sr_out, **cfg.model_dump()}
