"""Deterministic transformation suite (weeks 11-12). Each (clip, transform) pair always gets the same
noise / RIR draw: the rng is seeded from (base seed, audio_id, transform name, parameter)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from vf.audio import codecs
from vf.audio.augment import add_noise, colored_noise, reverb, synthetic_rir
from vf.audio.resample import resample
from vf.utils.repro import stable_int


@dataclass(frozen=True)
class Transform:
    name: str
    category: str   # clean | noise | compression | telephone | reverb | resampling
    param: str
    fn: Callable[[np.ndarray, int, np.random.Generator], np.ndarray]

    @property
    def key(self) -> str:
        return f"{self.name}:{self.param}"

    def __call__(self, x: np.ndarray, sr: int, audio_id: str, base_seed: int = 1234) -> np.ndarray:
        rng = np.random.default_rng(stable_int(base_seed, audio_id, self.key))
        return self.fn(x, sr, rng).astype(np.float32)


def _noise(snr: float, kind: str) -> Callable[[np.ndarray, int, np.random.Generator], np.ndarray]:
    return lambda x, sr, rng: add_noise(x, snr, colored_noise(len(x), kind, rng))


def _mp3(kbps: int) -> Callable[[np.ndarray, int, np.random.Generator], np.ndarray]:
    return lambda x, sr, rng: codecs.mp3(x, sr, kbps)


def _phone(codec: str) -> Callable[[np.ndarray, int, np.random.Generator], np.ndarray]:
    return lambda x, sr, rng: codecs.telephone(x, sr, codec)


def _reverb(rt60: float) -> Callable[[np.ndarray, int, np.random.Generator], np.ndarray]:
    return lambda x, sr, rng: reverb(x, synthetic_rir(sr, rt60, rng))


def _chain(rates: tuple[int, ...]) -> Callable[[np.ndarray, int, np.random.Generator], np.ndarray]:
    def f(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
        cur, y = sr, x
        for r in rates:
            y, cur = resample(y, cur, r), r
        y = resample(y, cur, sr)
        return np.resize(y, len(x))
    return f


def default_suite(snrs: tuple[float, ...] = (20, 10, 0), kbps: tuple[int, ...] = (128, 64, 32),
                  rt60s: tuple[float, ...] = (0.3, 0.6, 0.9)) -> list[Transform]:
    s = [Transform("clean", "clean", "-", lambda x, sr, rng: x.copy())]
    s += [Transform("noise_white", "noise", f"{v:g}dB", _noise(v, "white")) for v in snrs]
    s += [Transform("noise_pink", "noise", f"{v:g}dB", _noise(v, "pink")) for v in snrs]
    s += [Transform("mp3", "compression", f"{k}kbps", _mp3(k)) for k in kbps]
    s += [Transform("telephone", "telephone", c, _phone(c)) for c in ("mulaw", "alaw")]
    s += [Transform("reverb", "reverb", f"rt60={t:g}s", _reverb(t)) for t in rt60s]
    s += [Transform("resample_chain", "resampling", "->".join(map(str, r)), _chain(r))
          for r in ((8000,), (22050,), (11025, 44100))]
    return s


def get(suite: list[Transform], name: str, param: str) -> Transform:
    for t in suite:
        if t.name == name and t.param == param:
            return t
    raise KeyError(f"no transform {name}:{param}")
