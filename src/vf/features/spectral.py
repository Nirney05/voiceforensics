"""MFCC, LFCC, CQCC and log-mel front-ends. Input: float32 mono at audio.sample_rate. Output: [dims, frames].

* LFCC uses torchaudio with log_lf=True (natural log of the linear filterbank), i.e. the textbook
  definition; torchaudio's default is dB-scaled, which depends on the clip maximum.
* CQCC follows Todisco et al. (CSL 2017): CQT -> log power -> uniform resampling (first octave gets
  `resample_period` points) -> DCT. Defaults mirror the ASVspoof 2021 B1 baseline description (12 bins
  per octave, resampling period 16). librosa requires the hop to be a multiple of 2**(n_octaves-1),
  hence hop 128 (8 ms) for 8 octaves; documented deviation from the 10 ms used elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torchaudio.functional as AF
import torchaudio.transforms as T
from scipy.fft import dct

from vf.config import CqccCfg, FeaturesCfg, LfccCfg, LogmelCfg, MfccCfg


def _ms(ms: float, sr: int) -> int:
    return int(round(ms * sr / 1000))


def _with_deltas(x: torch.Tensor, on: bool) -> torch.Tensor:
    if not on:
        return x
    d1 = AF.compute_deltas(x, win_length=5)
    d2 = AF.compute_deltas(d1, win_length=5)
    return torch.cat([x, d1, d2], dim=-2)


class MFCC:
    def __init__(self, cfg: MfccCfg, sr: int):
        self.cfg = cfg
        self.t = T.MFCC(sample_rate=sr, n_mfcc=cfg.n, log_mels=True, melkwargs={
            "n_fft": cfg.n_fft, "win_length": _ms(cfg.win_ms, sr), "hop_length": _ms(cfg.hop_ms, sr),
            "n_mels": cfg.n_mels, "center": False, "window_fn": torch.hamming_window})

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return _with_deltas(self.t(torch.from_numpy(x)), self.cfg.deltas).numpy()


class LFCC:
    def __init__(self, cfg: LfccCfg, sr: int):
        self.cfg = cfg
        self.t = T.LFCC(sample_rate=sr, n_filter=cfg.n_filter, n_lfcc=cfg.n, log_lf=True, speckwargs={
            "n_fft": cfg.n_fft, "win_length": _ms(cfg.win_ms, sr), "hop_length": _ms(cfg.hop_ms, sr),
            "center": False, "window_fn": torch.hamming_window})

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return _with_deltas(self.t(torch.from_numpy(x)), self.cfg.deltas).numpy()

    def torch(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable path (used by fusion training on raw segments)."""
        return _with_deltas(self.t.to(x.device)(x), self.cfg.deltas)


class LogMel:
    def __init__(self, cfg: LogmelCfg, sr: int):
        self.t = T.MelSpectrogram(sample_rate=sr, n_fft=cfg.n_fft, win_length=_ms(cfg.win_ms, sr),
                                  hop_length=_ms(cfg.hop_ms, sr), n_mels=cfg.n_mels, center=False,
                                  window_fn=torch.hamming_window)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.log(self.t(torch.from_numpy(x)) + 1e-6).numpy()


class CQCC:
    def __init__(self, cfg: CqccCfg, sr: int):
        self.cfg = cfg
        self.sr = sr
        fmax = sr / 2
        self.fmin = fmax / 2**cfg.n_octaves
        self.n_bins = cfg.n_octaves * cfg.bins_per_octave
        f_geo = self.fmin * 2 ** (np.arange(self.n_bins) / cfg.bins_per_octave)
        df = self.fmin / cfg.resample_period  # first octave [fmin, 2 fmin] -> resample_period points
        self.f_geo = f_geo
        self.f_lin = np.arange(f_geo[0], f_geo[-1], df)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        import librosa

        c = librosa.cqt(x.astype(np.float32), sr=self.sr, hop_length=self.cfg.hop_length, fmin=self.fmin,
                        n_bins=self.n_bins, bins_per_octave=self.cfg.bins_per_octave)
        logp = np.log(np.abs(c) ** 2 + 1e-10)                     # [bins, frames]
        uni = np.stack([np.interp(self.f_lin, self.f_geo, logp[:, t]) for t in range(logp.shape[1])], axis=1)
        ceps = dct(uni, type=2, axis=0, norm="ortho")[: self.cfg.n]
        out = torch.from_numpy(ceps.astype(np.float32))
        return _with_deltas(out, self.cfg.deltas).numpy()


def build_extractor(name: str, cfg: FeaturesCfg, sr: int) -> Callable[[np.ndarray], np.ndarray]:
    if name == "mfcc":
        return MFCC(cfg.mfcc, sr)
    if name == "lfcc":
        return LFCC(cfg.lfcc, sr)
    if name == "cqcc":
        return CQCC(cfg.cqcc, sr)
    if name == "logmel":
        return LogMel(cfg.logmel, sr)
    raise ValueError(f"unknown feature {name!r}")


def feature_cfg(name: str, cfg: FeaturesCfg) -> object:
    return getattr(cfg, name)
