"""F-002: optional leading/trailing silence trimming, shared by training, evaluation and serving."""

from __future__ import annotations

import numpy as np

from vf.audio.pipeline import Preprocessor, trim_silence
from vf.config import AudioCfg

SR = 16000


def _clip(lead_s: float, speech_s: float, trail_s: float, seed: int = 0) -> np.ndarray:
    """Low-level noise (about -70 dBFS) around a loud tone that stands in for speech."""
    rng = np.random.default_rng(seed)
    noise = lambda s: rng.normal(0, 10 ** (-70 / 20), int(s * SR))  # noqa: E731
    t = np.arange(int(speech_s * SR)) / SR
    speech = 0.3 * np.sin(2 * np.pi * 220 * t)
    return np.concatenate([noise(lead_s), speech, noise(trail_s)]).astype(np.float32)


def test_trim_removes_leading_and_trailing_silence() -> None:
    y, lead, trail = trim_silence(_clip(0.6, 1.0, 0.3), SR, frame_ms=25, top_db=40)
    assert abs(len(y) / SR - 1.0) <= 0.025
    assert abs(lead / SR - 0.6) <= 0.025
    assert abs(trail / SR - 0.3) <= 0.025


def test_trim_leaves_all_quiet_or_empty_input_unchanged() -> None:
    quiet = np.zeros(SR, dtype=np.float32)
    y, lead, trail = trim_silence(quiet, SR, frame_ms=25, top_db=40)
    assert len(y) == SR and lead == 0 and trail == 0
    empty = np.zeros(0, dtype=np.float32)
    assert len(trim_silence(empty, SR, frame_ms=25, top_db=40)[0]) == 0


def test_preprocessor_trims_only_when_enabled() -> None:
    x = _clip(0.6, 1.5, 0.3)
    off = Preprocessor(AudioCfg())((x, SR))
    on = Preprocessor(AudioCfg(trim_silence=True))((x, SR))
    assert len(off.wave) == len(x)
    assert abs(len(on.wave) / SR - 1.5) <= 0.025
    assert on.meta["trim"]["leading_s"] > 0.5


def test_trimming_changes_preprocessing_version() -> None:
    assert Preprocessor(AudioCfg()).version != Preprocessor(AudioCfg(trim_silence=True)).version


def test_model_input_quality_reflects_trimmed_signal() -> None:
    on = Preprocessor(AudioCfg(trim_silence=True))((_clip(0.6, 1.5, 0.3), SR))
    assert on.meta["quality"]["leading_silence_s"] > 0.5  # raw clip, used for UI warnings
    assert on.meta["model_quality"]["leading_silence_s"] < 0.05  # what the model sees


def test_genuine_and_spoof_differing_only_in_silence_look_alike_after_trim() -> None:
    pre = Preprocessor(AudioCfg(trim_silence=True))
    genuine = pre((_clip(0.63, 2.0, 0.4, seed=1), SR)).wave
    spoof = pre((_clip(0.33, 2.0, 0.1, seed=2), SR)).wave
    assert abs(len(genuine) - len(spoof)) <= int(0.025 * SR)


def test_audit_stats_describe_the_trimmed_signal(tmp_path) -> None:
    import pandas as pd
    import soundfile as sf

    from vf.data.audit import clip_stats

    sf.write(tmp_path / "a.wav", _clip(0.6, 1.5, 0.3), SR)
    df = pd.DataFrame([{"audio_id": "a", "label": 0, "speaker_id": "s", "generator_family": "bonafide",
                        "file_path": "a.wav"}])
    stats = clip_stats(df, tmp_path, AudioCfg(trim_silence=True))
    assert stats.loc[0, "leading_silence_s"] < 0.05
    assert abs(stats.loc[0, "duration_s"] - 1.5) <= 0.025
