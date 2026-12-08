"""Procedural toy corpus for smoke tests and the offline demo. Contains NO human speech.

"Genuine" clips are source-filter renderings with jitter, shimmer and aspiration noise. "Synthetic"
clips pass similar renderings through four artefact families (Griffin-Lim phase reconstruction, a buzzy
LPC-style vocoder, an 8 kHz render with naive upsampling, spectral-envelope warping). Level, leading /
trailing silence and noise floor are drawn from the SAME distributions for both classes, unless
`inject_silence_shortcut=True` (a positive control the class-symmetry audit must catch).

Numbers measured on this corpus test plumbing only. They say nothing about real-world detection.
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from vf.audio.io import write

SR = 16000
VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410)]
GENERATORS = ["gen_griffinlim", "gen_lpc", "gen_upsample", "gen_warp"]


@dataclass(frozen=True)
class Speaker:
    sid: str
    f0: float
    vtl: float  # formant scale factor


def _resonate(x: np.ndarray, f: float, bw: float, sr: int) -> np.ndarray:
    r = np.exp(-np.pi * bw / sr)
    a = [1.0, -2 * r * np.cos(2 * np.pi * f / sr), r * r]
    return lfilter([1 - r], a, x)


def render(spk: Speaker, n_syll: int, rng: np.random.Generator, sr: int = SR, *, jitter: float = 1.0,
           shimmer: float = 1.0, aspiration: float = 1.0) -> np.ndarray:
    pieces = []
    for k in range(n_syll):
        dur = rng.uniform(0.12, 0.3)
        n = int(dur * sr)
        t = np.arange(n) / sr
        decl = 1 - 0.15 * k / max(n_syll, 1)
        f0 = spk.f0 * decl * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(1, 3) * t + rng.uniform(0, 6)))
        jit = np.convolve(rng.normal(0, 0.012 * jitter, n), np.ones(64) / 64, mode="same")
        phase = np.cumsum(f0 * (1 + jit) / sr)
        pulses = np.diff(np.floor(phase), prepend=0.0)
        if shimmer > 0:
            pulses *= 1 + 0.1 * shimmer * rng.standard_normal(n)
        src = lfilter([1.0], [1.0, -0.96], pulses)
        src += aspiration * 0.03 * rng.standard_normal(n)
        v = VOWELS[int(rng.integers(len(VOWELS)))]
        y = src
        for f, bw in zip(v, (80, 120, 160)):
            y = _resonate(y, f * spk.vtl, bw, sr)
        env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.03).clip(0))
        y = y * env / (np.max(np.abs(y)) + 1e-9)
        pieces.append(y)
        if rng.random() < 0.5:  # fricative
            m = int(rng.uniform(0.04, 0.09) * sr)
            fr = lfilter([1, -1], [1, -0.3], rng.standard_normal(m)) * 0.15
            pieces.append(fr * np.hanning(m))
        if rng.random() < 0.3:  # short pause
            pieces.append(np.zeros(int(rng.uniform(0.03, 0.15) * sr)))
    return np.concatenate(pieces).astype(np.float32)


def _stft(x: np.ndarray, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    import librosa

    return librosa.stft(x, n_fft=n_fft, hop_length=hop)


def gen_griffinlim(spk: Speaker, n_syll: int, rng: np.random.Generator) -> np.ndarray:
    import librosa

    x = render(spk, n_syll, rng)
    return librosa.griffinlim(np.abs(_stft(x)), n_iter=24, hop_length=128, n_fft=512,
                              rng=np.random.default_rng(int(rng.integers(1 << 30))), length=len(x)).astype(np.float32)


def gen_lpc(spk: Speaker, n_syll: int, rng: np.random.Generator) -> np.ndarray:
    x = render(spk, n_syll, rng, jitter=0.0, shimmer=0.0, aspiration=0.0)  # buzzy, perfectly periodic
    g = np.repeat(np.abs(x).reshape(-1)[: len(x) // 80 * 80].reshape(-1, 80).mean(1), 80)  # frame-wise gain
    x = x[: len(g)] * (0.6 + 0.4 * g / (g.max() + 1e-9))
    from vf.audio.codecs import band_pass

    return band_pass(x.astype(np.float32), SR, 0.0, 7000.0)


def gen_upsample(spk: Speaker, n_syll: int, rng: np.random.Generator) -> np.ndarray:
    x8 = render(spk, n_syll, rng, sr=8000)
    up = np.zeros(2 * len(x8), dtype=np.float32)
    up[::2] = x8 * 2
    return lfilter(np.ones(3) / 3, [1.0], up).astype(np.float32)  # weak smoothing -> spectral images remain


def gen_warp(spk: Speaker, n_syll: int, rng: np.random.Generator, source: Speaker) -> np.ndarray:
    import librosa

    x = render(source, n_syll, rng)
    S = _stft(x)
    mag, ph = np.abs(S), np.angle(S)
    alpha = spk.vtl / source.vtl
    bins = np.arange(mag.shape[0])
    warped = np.stack([np.interp(bins / alpha, bins, mag[:, t]) for t in range(mag.shape[1])], axis=1)
    return librosa.istft(warped * np.exp(1j * ph), hop_length=128, length=len(x)).astype(np.float32)


def _finish(x: np.ndarray, rng: np.random.Generator, lead_s: float, trail_s: float, level_dbfs: float) -> np.ndarray:
    x = x - x.mean()
    x = x * (10 ** (level_dbfs / 20)) / (np.sqrt(np.mean(x**2)) + 1e-9)
    y = np.concatenate([np.zeros(int(lead_s * SR)), x, np.zeros(int(trail_s * SR))])
    y = y + 10 ** (-65 / 20) * rng.standard_normal(len(y))
    peak = np.max(np.abs(y))
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def make_toy_corpus(out_dir: str | Path, n_speakers: int = 12, n_genuine: int = 8, n_per_gen: int = 2,
                    seed: int = 0, inject_silence_shortcut: bool = False, extras: bool = True,
                    syllables: tuple[int, int] = (6, 22)) -> Path:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "audio").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    speakers = [Speaker(f"spk{i:02d}", float(rng.uniform(90, 240)), float(rng.uniform(0.85, 1.2)))
                for i in range(n_speakers)]
    rows = []

    def emit(aid: str, x: np.ndarray, spk: str, label: int, gen: str, fixed_sil: float | None = None) -> None:
        if fixed_sil is not None:
            lead = trail = fixed_sil
        elif inject_silence_shortcut:
            lead, trail = (rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.8)) if label == 0 else (
                rng.uniform(0.0, 0.08), rng.uniform(0.0, 0.08))
        else:
            lead, trail = rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)
        y = _finish(x, rng, lead, trail, float(rng.uniform(-30, -18)))
        rel = f"audio/{aid}.flac"
        write(out / rel, y, SR)
        rows.append({"audio_id": aid, "file": rel, "speaker": spk, "label": label,
                     "generator": "bonafide" if label == 0 else gen})

    for si, spk in enumerate(speakers):
        for j in range(n_genuine):
            emit(f"{spk.sid}_g{j:02d}", render(spk, int(rng.integers(*syllables)), rng), spk.sid, 0, "bonafide")
        for gen in GENERATORS:
            for j in range(n_per_gen):
                ns = int(rng.integers(*syllables))
                if gen == "gen_warp":
                    x = gen_warp(spk, ns, rng, speakers[(si + 1) % n_speakers])
                else:
                    x = globals()[gen](spk, ns, rng)
                emit(f"{spk.sid}_{gen}_{j:02d}", x, spk.sid, 1, gen)

    if extras:  # exercise integrity + dedup: exact dup, near dup, corrupt, short and too-short clips
        src = out / str(rows[0]["file"])
        shutil.copy(src, out / "audio/dup_exact.flac")
        rows.append({**rows[0], "audio_id": "dup_exact", "file": "audio/dup_exact.flac"})
        from vf.audio.io import load

        x, _ = load(out / str(rows[1]["file"]))
        x = x[:, 0]
        near = 0.9 * x + 10 ** (-25 / 20) * np.sqrt(np.mean(x**2)) * rng.standard_normal(len(x))  # 25 dB SNR
        write(out / "audio/dup_near.flac", near.astype(np.float32), SR)
        rows.append({**rows[1], "audio_id": "dup_near", "file": "audio/dup_near.flac"})
        (out / "audio/corrupt.flac").write_bytes(b"fLaC" + rng.bytes(300))
        rows.append({"audio_id": "corrupt", "file": "audio/corrupt.flac", "speaker": speakers[0].sid, "label": 0,
                     "generator": "bonafide"})
        sp = speakers[-1]
        emit("short_clip", render(sp, 6, rng)[: int(1.2 * SR)], sp.sid, 0, "bonafide", fixed_sil=0.1)
        emit("too_short", render(sp, 3, rng)[: int(0.4 * SR)], sp.sid, 0, "bonafide", fixed_sil=0.05)

    with open(out / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["audio_id", "file", "speaker", "label", "generator"])
        w.writeheader()
        w.writerows(rows)
    return out
