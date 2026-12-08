"""Deterministic codec round-trips: MP3 / Opus / GSM (ffmpeg), G.711 mu-law / A-law (pure numpy)."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
from scipy.signal import butter, sosfiltfilt

from vf.audio.resample import resample


class CodecError(RuntimeError):
    pass


def _ffmpeg_roundtrip(x: np.ndarray, sr: int, enc_args: list[str], fmt: str, codec_sr: int | None = None) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise CodecError("ffmpeg is required for this codec")
    pcm = np.clip(x, -1, 1).astype("<f4").tobytes()
    enc_cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
               *(["-ar", str(codec_sr)] if codec_sr else []), *enc_args, "-bitexact", "-f", fmt, "pipe:1"]
    enc = subprocess.run(enc_cmd, input=pcm, capture_output=True, timeout=120)
    if enc.returncode != 0:
        raise CodecError(enc.stderr.decode()[:300])
    dec = subprocess.run(["ffmpeg", "-v", "error", "-f", fmt, "-i", "pipe:0", "-f", "f32le", "-ar", str(sr),
                          "-ac", "1", "pipe:1"], input=enc.stdout, capture_output=True, timeout=120)
    if dec.returncode != 0:
        raise CodecError(dec.stderr.decode()[:300])
    y = np.frombuffer(dec.stdout, dtype="<f4").astype(np.float32)
    return align_to(y, x)


def align_to(y: np.ndarray, ref: np.ndarray, max_lag: int = 4096) -> np.ndarray:
    """Remove codec delay (encoder priming) by cross-correlation, then trim/pad to len(ref)."""
    n = min(len(ref), 16000 * 2)
    if n < 256 or len(y) < 256:
        return np.resize(y, len(ref)).astype(np.float32)
    a = ref[:n] - ref[:n].mean()
    best, best_lag = -np.inf, 0
    seg = y[: n + max_lag]
    corr = np.correlate(seg - seg.mean(), a, mode="valid")[: max_lag + 1]
    if len(corr):
        best_lag = int(np.argmax(corr))
        best = corr[best_lag]
    y = y[best_lag:] if np.isfinite(best) else y
    if len(y) < len(ref):
        y = np.concatenate([y, np.zeros(len(ref) - len(y), dtype=np.float32)])
    return y[: len(ref)].astype(np.float32)


def mp3(x: np.ndarray, sr: int, kbps: int) -> np.ndarray:
    return _ffmpeg_roundtrip(x, sr, ["-codec:a", "libmp3lame", "-b:a", f"{kbps}k"], "mp3")


def opus(x: np.ndarray, sr: int, kbps: int) -> np.ndarray:
    return _ffmpeg_roundtrip(x, sr, ["-codec:a", "libopus", "-b:a", f"{kbps}k"], "ogg", codec_sr=16000)


def gsm(x: np.ndarray, sr: int) -> np.ndarray:
    y8 = resample(x, sr, 8000)
    out8 = _ffmpeg_roundtrip(y8, 8000, ["-codec:a", "libgsm"], "gsm")
    return resample(out8, 8000, sr)[: len(x)]


def mu_law(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711-style 8-bit mu-law companding + quantisation round trip."""
    x = np.clip(x, -1, 1)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1
    return (np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu).astype(np.float32)


def a_law(x: np.ndarray, A: float = 87.6) -> np.ndarray:
    x = np.clip(x, -1, 1)
    ax = np.abs(x)
    y = np.where(ax < 1 / A, A * ax / (1 + np.log(A)), (1 + np.log(np.maximum(A * ax, 1e-12))) / (1 + np.log(A)))
    y = np.sign(x) * y
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    aq = np.abs(q)
    r = np.where(aq < 1 / (1 + np.log(A)), aq * (1 + np.log(A)) / A, np.exp(aq * (1 + np.log(A)) - 1) / A)
    return (np.sign(q) * r).astype(np.float32)


def band_pass(x: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 6) -> np.ndarray:
    nyq = sr / 2
    high = min(high_hz, nyq * 0.999)
    if low_hz <= 0:
        sos = butter(order, high / nyq, btype="lowpass", output="sos")
    else:
        sos = butter(order, [low_hz / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def telephone(x: np.ndarray, sr: int, codec: str = "mulaw") -> np.ndarray:
    """300-3400 Hz band-limit, 8 kHz narrow-band codec, back to `sr` (deterministic)."""
    y = band_pass(x, sr, 300.0, 3400.0)
    y8 = resample(y, sr, 8000)
    if codec == "mulaw":
        y8 = mu_law(y8)
    elif codec == "alaw":
        y8 = a_law(y8)
    elif codec == "gsm":
        y8 = _ffmpeg_roundtrip(y8, 8000, ["-codec:a", "libgsm"], "gsm")
    else:
        raise ValueError(f"unknown telephone codec {codec!r}")
    return np.resize(resample(y8, 8000, sr), len(x)).astype(np.float32)
