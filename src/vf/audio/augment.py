"""Training-time augmentation.

Class symmetry is structural: `Augmenter.__call__` takes no label, so it cannot treat classes differently.
Every op is a pure function of (signal, parameters, rng) and is recorded for the symmetry audit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import fftconvolve, firwin, lfilter

from vf.audio import codecs
from vf.audio.io import load
from vf.audio.resample import resample, to_mono
from vf.config import AugmentCfg

EPS = 1e-12


def colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    if kind == "white":
        out = white
    else:
        spec = np.fft.rfft(white)
        f = np.arange(len(spec), dtype=np.float64)
        f[0] = 1.0
        spec = spec / (np.sqrt(f) if kind == "pink" else f)
        out = np.fft.irfft(spec, n=n)
    out = out - out.mean()
    return (out / (np.std(out) + EPS)).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, noise: np.ndarray) -> np.ndarray:
    """Mix so that 10*log10(P_signal / P_noise) == snr_db exactly (powers over the whole clip)."""
    if len(noise) < len(x):
        noise = np.resize(noise, len(x))
    noise = noise[: len(x)]
    ps = float(np.mean(np.square(x, dtype=np.float64)))
    pn = float(np.mean(np.square(noise, dtype=np.float64)))
    if ps <= 0 or pn <= 0:
        return x.copy()
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (x + scale * noise).astype(np.float32)


def synthetic_rir(sr: int, rt60_s: float, rng: np.random.Generator, length_s: float | None = None) -> np.ndarray:
    """Exponentially decaying noise tail with a unit direct path (Polack-style statistical model).

    Documented, deterministic stand-in for measured RIRs; set augment.rir.rir_dir to use real ones.
    """
    length_s = length_s or min(1.5 * rt60_s, 2.0)
    n = max(int(length_s * sr), 16)
    t = np.arange(n) / sr
    decay = np.exp(-6.9078 * t / rt60_s)  # 60 dB amplitude decay at t = rt60 (ln(1000) = 6.9078)
    h = rng.standard_normal(n) * decay
    h[0] = 1.0
    pre = int(0.0025 * sr)  # 2.5 ms gap before diffuse tail
    h[1:pre] = 0.0
    return (h / (np.sqrt(np.sum(h**2)) + EPS)).astype(np.float32)


def reverb(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    y = fftconvolve(x, rir)[: len(x)]
    # keep loudness comparable so reverb does not double as a level cue
    y *= np.sqrt(np.mean(x**2) + EPS) / np.sqrt(np.mean(y**2) + EPS)
    return y.astype(np.float32)


def gain(x: np.ndarray, gain_db: float) -> np.ndarray:
    y = x * 10 ** (gain_db / 20)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / peak if peak > 1 else y).astype(np.float32)


def peaking_eq(x: np.ndarray, sr: int, f0: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """RBJ cookbook peaking biquad."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a])
    den = np.array([1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a])
    return lfilter(b / den[0], den / den[0], x).astype(np.float32)


def rawboost(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """RawBoost-style corruption (Tak et al., ICASSP 2022), algorithms 2 and 3 in series.

    2. Impulsive signal-dependent noise: up to 10 % of samples get x[i] * U(-2, 2) added.
    3. Stationary signal-independent noise: white noise through a random band-pass FIR, mixed at 10-40 dB SNR.
    """
    y = x.astype(np.float64, copy=True)
    n = len(y)
    if n == 0:
        return x.astype(np.float32)
    k = int(rng.uniform(0, 0.10) * n)
    idx = rng.choice(n, size=k, replace=False)
    y[idx] += y[idx] * rng.uniform(-2.0, 2.0, size=k)
    lo = float(rng.uniform(20, 1000))
    hi = float(min(sr / 2 - 100, lo + rng.uniform(100, 4000)))
    taps = firwin(int(rng.integers(5, 50)) * 2 + 1, [lo, hi], pass_zero=False, fs=sr)
    noise = lfilter(taps, [1.0], rng.standard_normal(n))
    y = add_noise(y.astype(np.float32), float(rng.uniform(10, 40)), noise.astype(np.float32))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


class Augmenter:
    """Applies each configured op with probability p, in a fixed order, independent of the label."""

    def __init__(self, cfg: AugmentCfg, sample_rate: int = 16000):
        self.cfg = cfg
        self.sr = sample_rate
        self._noise_bank = self._load_dir(cfg.noise_dir)
        self._rir_bank = self._load_dir(cfg.rir.rir_dir)

    def _load_dir(self, d: str | None) -> list[np.ndarray]:
        if not d:
            return []
        out = []
        for p in sorted(Path(d).rglob("*")):
            if p.suffix.lower() in {".wav", ".flac"}:
                x, sr = load(p)
                out.append(resample(to_mono(x), sr, self.sr))
        return out

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[dict[str, Any]]]:
        c = self.cfg
        applied: list[dict[str, Any]] = []
        y = x.astype(np.float32, copy=True)
        for op in c.ops:
            # a coin is flipped for every op on every call, so which ops fire never depends on the clip
            fire = rng.random() < c.p
            if not fire:
                continue
            if op == "noise":
                snr = float(rng.choice(c.snr_db))
                if self._noise_bank:
                    noise = self._noise_bank[int(rng.integers(len(self._noise_bank)))]
                    kind = "bank"
                else:
                    kind = str(rng.choice(c.noise_types))
                    noise = colored_noise(len(y), kind, rng)
                y = add_noise(y, snr, noise)
                applied.append({"op": "noise", "snr_db": snr, "kind": kind})
            elif op == "reverb":
                if self._rir_bank:
                    rir = self._rir_bank[int(rng.integers(len(self._rir_bank)))]
                    applied.append({"op": "reverb", "rir": "bank"})
                else:
                    rt60 = float(rng.choice(c.rir.rt60_s))
                    rir = synthetic_rir(self.sr, rt60, rng)
                    applied.append({"op": "reverb", "rt60_s": rt60})
                y = reverb(y, rir)
            elif op == "mp3":
                kbps = int(rng.choice(c.mp3_kbps))
                y = codecs.mp3(y, self.sr, kbps)
                applied.append({"op": "mp3", "kbps": kbps})
            elif op == "band_limit":
                lo, hi = c.band_limit_hz[int(rng.integers(len(c.band_limit_hz)))]
                y = codecs.band_pass(y, self.sr, lo, hi)
                applied.append({"op": "band_limit", "low_hz": lo, "high_hz": hi})
            elif op == "gain":
                g = float(rng.uniform(*c.gain_db))
                y = gain(y, g)
                applied.append({"op": "gain", "gain_db": g})
            elif op == "mild_filter":
                f0 = float(np.exp(rng.uniform(np.log(200), np.log(6000))))
                g = float(rng.uniform(-c.mild_filter_db, c.mild_filter_db))
                y = peaking_eq(y, self.sr, f0, g)
                applied.append({"op": "mild_filter", "f0_hz": f0, "gain_db": g})
            elif op == "rawboost":
                y = rawboost(y, self.sr, rng)
                applied.append({"op": "rawboost"})
        return np.clip(y, -1.0, 1.0).astype(np.float32), applied
