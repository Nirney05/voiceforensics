"""Fixed-length windows with overlap; every window records its parent clip and sample offsets."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from vf.config import AudioCfg


@dataclass(frozen=True)
class Segment:
    audio_id: str
    index: int
    start_sample: int      # in the processed (resampled) signal
    end_sample: int        # exclusive; may exceed the clip length when padded
    sample_rate: int
    pad_samples: int       # samples added by padding (0 for full windows)

    @property
    def start_s(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_s(self) -> float:
        """End of real (unpadded) audio covered by this window."""
        return (self.end_sample - self.pad_samples) / self.sample_rate

    @property
    def length(self) -> int:
        return self.end_sample - self.start_sample

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d.update(start_s=self.start_s, end_s=self.end_s)
        return d


def plan_windows(n_samples: int, win: int, hop: int) -> list[tuple[int, int]]:
    """Window starts at 0, hop, 2*hop, ...; a final end-aligned window covers any remainder."""
    if n_samples <= win:
        return [(0, win)]
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:
        starts.append(n_samples - win)
    return [(s, s + win) for s in starts]


def pad_to(x: np.ndarray, length: int, policy: str) -> np.ndarray:
    if len(x) >= length:
        return x[:length]
    if len(x) == 0:
        return np.zeros(length, dtype=np.float32)
    need = length - len(x)
    if policy == "zero":
        return np.concatenate([x, np.zeros(need, dtype=x.dtype)])
    if policy == "repeat":
        reps = int(np.ceil(length / len(x)))
        return np.tile(x, reps)[:length]
    if policy == "reflect":
        out = x
        while len(out) < length:
            out = np.concatenate([out, out[::-1][: length - len(out)]])
        return out
    raise ValueError(f"unknown pad policy {policy!r}")


def segment_signal(x: np.ndarray, cfg: AudioCfg, audio_id: str = "") -> tuple[np.ndarray, list[Segment]]:
    """Return windows [n, win] and their metadata. Identical behaviour for both classes."""
    sr = cfg.sample_rate
    win = cfg.segment_samples
    hop = int(round(cfg.hop_s * sr))
    windows = plan_windows(len(x), win, hop)
    segs: list[Segment] = []
    out = np.zeros((len(windows), win), dtype=np.float32)
    for i, (s, e) in enumerate(windows):
        chunk = x[s:e]
        pad = win - len(chunk)
        out[i] = pad_to(chunk, win, cfg.pad_policy) if pad else chunk
        segs.append(Segment(audio_id, i, s, e, sr, pad))
    return out, segs


def random_window(x: np.ndarray, cfg: AudioCfg, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """One training window at a random offset (same sampling rule for both classes)."""
    win = cfg.segment_samples
    if len(x) <= win:
        return pad_to(x, win, cfg.pad_policy), 0
    start = int(rng.integers(0, len(x) - win + 1))
    return x[start : start + win], start
