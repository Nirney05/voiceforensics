"""Per-clip quality flags. Computed on the processed signal the model sees, identically for both classes."""

from __future__ import annotations

import numpy as np

from vf.config import AudioCfg

EPS = 1e-12


def _frame_energy_dbfs(x: np.ndarray, sr: int, frame_ms: float) -> np.ndarray:
    n = max(1, int(sr * frame_ms / 1000))
    n_frames = max(1, len(x) // n)
    frames = x[: n_frames * n].reshape(n_frames, n) if len(x) >= n else x.reshape(1, -1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)
    return 20 * np.log10(rms + EPS)


def effective_bandwidth_hz(x: np.ndarray, sr: int, energy_fraction: float = 0.99) -> float:
    """Frequency below which `energy_fraction` of the spectral energy lies (averaged spectrum)."""
    n_fft = 1024
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    hop = n_fft // 2
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    psd = spec.mean(axis=0)
    cum = np.cumsum(psd) / (psd.sum() + EPS)
    k = int(np.searchsorted(cum, energy_fraction))
    return float(k * sr / n_fft)


def quality_flags(x: np.ndarray, sr: int, cfg: AudioCfg) -> dict[str, float | str | bool]:
    x = np.asarray(x, dtype=np.float32)
    dur = len(x) / sr
    e = _frame_energy_dbfs(x, sr, cfg.silence_frame_ms)
    silent = e < cfg.silence_threshold_dbfs
    frame_s = cfg.silence_frame_ms / 1000
    lead = int(np.argmax(~silent)) if (~silent).any() else len(silent)
    trail = int(np.argmax(~silent[::-1])) if (~silent).any() else len(silent)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + EPS))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    flags: dict[str, float | str | bool] = {
        "duration_s": dur,
        "rms_dbfs": 20 * np.log10(rms + EPS),
        "peak_dbfs": 20 * np.log10(peak + EPS),
        "clipping_ratio": float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0,
        "silence_ratio": float(silent.mean()),
        "leading_silence_s": lead * frame_s,
        "trailing_silence_s": trail * frame_s,
        "dc_offset": float(np.mean(x)) if len(x) else 0.0,
        "bandwidth_hz": effective_bandwidth_hz(x, sr),
    }
    if dur < cfg.min_duration_s:
        bucket = "too_short"
    elif silent.mean() > 0.95:
        bucket = "silent"
    elif dur < cfg.short_clip_s:
        bucket = "short"
    elif flags["clipping_ratio"] > 0.01:  # type: ignore[operator]
        bucket = "clipped"
    else:
        bucket = "ok"
    flags["bucket"] = bucket
    return flags


def quality_warnings(flags: dict[str, float | str | bool]) -> list[str]:
    """Human-readable, neutral warnings for the UI."""
    w: list[str] = []
    b = flags.get("bucket")
    if b == "too_short":
        w.append("Clip is shorter than the minimum duration; no estimate is produced.")
    if b == "short":
        w.append("Clip is short; the estimate rests on a single padded window and is less reliable.")
    if b == "silent":
        w.append("Clip is almost entirely silent; the estimate is not meaningful.")
    if float(flags.get("clipping_ratio", 0)) > 0.01:
        w.append("Audio is clipped; distortion can be mistaken for synthesis artefacts.")
    if float(flags.get("bandwidth_hz", 8000)) < 4000:
        w.append("Audio appears narrow-band (telephone-like); detectors degrade on such input.")
    if abs(float(flags.get("dc_offset", 0))) > 0.05:
        w.append("Large DC offset detected.")
    if float(flags.get("rms_dbfs", 0)) < -45:
        w.append("Very low level recording.")
    return w
