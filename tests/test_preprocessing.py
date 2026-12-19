"""Weeks 3-4: resampling, quality flags, segmentation offsets, augmentation symmetry and SNR accuracy, codecs,
features, cache, class-symmetry audit."""

from __future__ import annotations

import inspect
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from tests.conftest import SR, sine, speechlike
from vf.audio import codecs
from vf.audio.augment import Augmenter, add_noise, colored_noise, synthetic_rir
from vf.audio.io import AudioDecodeError, read_pcm16, write
from vf.audio.quality import quality_flags
from vf.audio.resample import resample, to_mono
from vf.audio.segment import pad_to, plan_windows, segment_signal
from vf.config import AudioCfg, AugmentCfg, FeaturesCfg, load_config


def _peak_hz(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * sr / len(x))


def test_upsample_8k_sine_is_spectrally_correct() -> None:
    x = sine(1000.0, sr=8000, dur=1.0)
    y = resample(x, 8000, 16000)
    assert len(y) == 16000
    assert abs(_peak_hz(y, 16000) - 1000.0) < 2.0
    spec = np.abs(np.fft.rfft(y[2000:-2000] * np.hanning(12000))) ** 2
    f = np.fft.rfftfreq(12000, 1 / 16000)
    image_db = 10 * np.log10(spec[f > 4100].sum() / spec.sum())
    assert image_db < -60, image_db  # no spectral image above the old Nyquist


def test_downsample_rejects_aliasing() -> None:
    y = resample(sine(6000.0, sr=16000), 16000, 8000)  # 6 kHz cannot exist at 8 kHz: must be removed, not aliased
    assert np.sqrt(np.mean(y[500:-500] ** 2)) < 0.005


def test_mono_mix() -> None:
    st = np.stack([np.ones(10), -np.ones(10)], 1)
    assert np.allclose(to_mono(st), 0)


def test_quality_flags_buckets() -> None:
    cfg = AudioCfg()
    q = quality_flags(np.zeros(SR // 2, np.float32), SR, cfg)
    assert q["bucket"] == "too_short"
    q = quality_flags(np.concatenate([np.zeros(SR), speechlike(0, 2.0), np.zeros(SR // 2)]), SR, cfg)
    assert 0.9 < q["leading_silence_s"] < 1.1 and q["bucket"] == "ok"
    clipped = np.clip(speechlike(0) * 20, -1, 1)
    assert quality_flags(clipped, SR, cfg)["bucket"] == "clipped"


def test_segment_offsets_trace_back_to_parent() -> None:
    cfg = AudioCfg()
    x = np.arange(int(11.3 * SR), dtype=np.float32)
    segs, meta = segment_signal(x, cfg, "clip")
    assert [m.start_sample for m in meta] == [0, 3 * SR, 6 * SR, len(x) - 4 * SR]  # last window end-aligned
    for s, m in zip(segs, meta):
        assert np.array_equal(s, x[m.start_sample : m.end_sample])
    covered = np.zeros(len(x), bool)
    for m in meta:
        covered[m.start_sample : m.end_sample] = True
    assert covered.all()


def test_short_clip_padding_policy() -> None:
    cfg = AudioCfg(pad_policy="repeat")
    x = np.arange(SR, dtype=np.float32)
    segs, meta = segment_signal(x, cfg)
    assert len(segs) == 1 and meta[0].pad_samples == 3 * SR and meta[0].end_s == pytest.approx(1.0)
    assert np.array_equal(segs[0][SR : 2 * SR], x)
    assert np.all(pad_to(x, 2 * SR, "zero")[SR:] == 0)
    assert plan_windows(10, 20, 5) == [(0, 20)]


@pytest.mark.parametrize("snr", [20.0, 10.0, 0.0, -5.0])
@pytest.mark.parametrize("kind", ["white", "pink", "brown"])
def test_add_noise_hits_target_snr(snr: float, kind: str) -> None:
    rng = np.random.default_rng(0)
    x = speechlike(0)
    n = colored_noise(len(x), kind, rng)
    y = add_noise(x, snr, n)
    measured = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean((y - x).astype(np.float64) ** 2))
    assert abs(measured - snr) < 0.05


def test_augmenter_has_no_label_argument() -> None:
    params = inspect.signature(Augmenter.__call__).parameters
    assert not any("label" in p or p in {"y", "target", "cls"} for p in params)


def test_augmentation_is_class_symmetric(toy_manifest: pd.DataFrame, toy_dir) -> None:  # noqa: ANN001
    from vf.audio.io import load
    from vf.data.audit import augmentation_symmetry

    cfg = AugmentCfg(enabled=True, p=0.5, ops=["noise", "gain", "band_limit", "mild_filter"])
    rows = toy_manifest[toy_manifest["duration"] > 1].head(40)
    waves = [load(toy_dir / f)[0][:, 0] for f in rows["file_path"]]
    rep = augmentation_symmetry(waves * 5, list(rows["label"]) * 5, Augmenter(cfg), seed=1)
    for op, r in rep["rates"].items():
        assert abs(r["genuine"] - r["synthetic"]) < 0.15, (op, r)


def test_symmetric_flag_cannot_be_disabled() -> None:
    with pytest.raises(ValueError, match="Rule 3"):
        AugmentCfg(same_for_both_classes=False)


def test_augmenter_deterministic() -> None:
    aug = Augmenter(AugmentCfg(enabled=True, p=1.0, ops=["noise", "reverb", "gain"]))
    x = speechlike(0)
    a, oa = aug(x, np.random.default_rng(5))
    b, ob = aug(x, np.random.default_rng(5))
    assert np.array_equal(a, b) and oa == ob


def test_rir_decay_matches_rt60() -> None:
    h = synthetic_rir(SR, 0.6, np.random.default_rng(0))
    edc = np.cumsum(h[::-1] ** 2)[::-1]
    edc_db = 10 * np.log10(edc / edc[0])
    t30 = np.argmax(edc_db < -30) / SR
    assert 0.2 < t30 < 0.4  # 30 dB of decay in about half the RT60 (finite-length tail shortens it slightly)


def test_mp3_roundtrip_aligned_and_lossy() -> None:
    x = speechlike(0)
    y = codecs.mp3(x, SR, 32)
    assert len(y) == len(x)
    corr = np.corrcoef(x, y)[0, 1]
    assert 0.8 < corr < 0.9999


def test_decode_flac_with_unknown_frame_count(tmp_path: Path) -> None:
    wav = tmp_path / "original.wav"
    write(wav, sine(440.0, sr=SR, dur=2.0), SR)
    # A pipe prevents the encoder from going back to fill in the frame count.
    flac = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "flac", "pipe:1"],
                          check=True, capture_output=True, timeout=30).stdout
    pcm, sr = read_pcm16(flac)
    expected, _ = read_pcm16(wav)
    assert sr == SR
    np.testing.assert_array_equal(pcm, expected)


def test_telephone_band_limits() -> None:
    x = colored_noise(SR * 2, "white", np.random.default_rng(0)) * 0.1
    y = codecs.telephone(x, SR, "mulaw")
    spec = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    assert spec[f > 4500].sum() / spec.sum() < 1e-3
    assert np.max(np.abs(codecs.mu_law(np.linspace(-1, 1, 101)) - np.linspace(-1, 1, 101))) < 0.05


def test_feature_shapes_follow_config() -> None:
    from vf.features.spectral import build_extractor

    cfg = load_config().features
    x = speechlike(0, 4.0)[: 4 * SR]
    exp = {"mfcc": 60, "lfcc": 60, "cqcc": 60, "logmel": 80}
    for name, dims in exp.items():
        f = build_extractor(name, cfg, SR)(x)
        assert f.shape[0] == dims and f.shape[1] > 300 and np.isfinite(f).all(), name


def test_feature_cache_keyed_by_config(tmp_path, toy_manifest: pd.DataFrame, toy_dir) -> None:  # noqa: ANN001
    from vf.data.datasets import WaveStore, build_feature_cache

    df = toy_manifest[toy_manifest["duration"] > 1].head(3)
    store = WaveStore(df, toy_dir, AudioCfg())
    c1 = build_feature_cache(df, store, AudioCfg(), FeaturesCfg(), "lfcc", tmp_path)
    c2 = build_feature_cache(df, store, AudioCfg(), FeaturesCfg(lfcc={"n": 13}), "lfcc", tmp_path)
    assert c1.key != c2.key and c1.has(df["audio_id"].iloc[0])
    f, starts, pads = c1.get(df["audio_id"].iloc[0])
    assert f.shape[0] == len(starts) == len(pads)


def test_audit_catches_injected_silence_shortcut(tmp_path) -> None:  # noqa: ANN001
    from vf.data import builders, integrity
    from vf.data.audit import clip_stats, run_audit
    from vf.toy import make_toy_corpus

    d = make_toy_corpus(tmp_path / "toy", n_speakers=6, n_genuine=4, n_per_gen=1, seed=3,
                        inject_silence_shortcut=True, extras=False, syllables=(4, 8))
    raw = builders.toy(d)
    good, _ = integrity.apply_scan(raw, integrity.scan(raw, d))
    rep, findings = run_audit(clip_stats(good, d, AudioCfg()), tmp_path, "shortcut")
    checks = {f.check for f in findings}
    assert "shortcut_probe" in checks and rep["shortcut_probe"]["eer"] < 0.2
    assert any("leading_silence_s" in f.message for f in findings)


@pytest.mark.parametrize("fmt,subtype", [("WAV", "FLOAT"), ("WAV", "DOUBLE"), ("WAV", "PCM_24"), ("WAV", "PCM_U8"),
                                         ("OGG", "VORBIS"), ("OGG", "OPUS"), ("MP3", "MPEG_LAYER_III"), ("CAF", "FLOAT")])
@pytest.mark.parametrize("as_bytes", [False, True])
def test_every_sample_format_keeps_its_level(tmp_path, fmt, subtype, as_bytes):
    """Float files once decoded to near silence, because SoundFile does not scale them when asked for int16."""
    sr = 48000
    x = 0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    f = tmp_path / "x.bin"
    sf.write(f, x, sr, format=fmt, subtype=subtype)
    pcm, rate = read_pcm16(f.read_bytes() if as_bytes else f)
    assert rate == sr and pcm.dtype == np.int16
    assert np.sqrt(np.mean((pcm / 32768.0) ** 2)) == pytest.approx(0.3 / np.sqrt(2), rel=0.05)


def test_float_audio_matches_16_bit_and_is_limited(tmp_path):
    rng = np.random.default_rng(0)
    pcm = rng.integers(-32768, 32768, 4000, dtype=np.int16)
    sf.write(tmp_path / "f.wav", pcm / 32768.0, 16000, subtype="FLOAT")
    np.testing.assert_array_equal(read_pcm16(tmp_path / "f.wav")[0][:, 0], pcm)
    sf.write(tmp_path / "loud.wav", np.array([2.0, -2.0, 1.0]), 16000, subtype="FLOAT")
    assert read_pcm16(tmp_path / "loud.wav")[0][:, 0].tolist() == [32767, -32768, 32767]


def test_float_audio_with_invalid_samples_is_refused(tmp_path):
    sf.write(tmp_path / "nan.wav", np.array([0.1, np.nan, 0.2]), 16000, subtype="FLOAT")
    with pytest.raises(AudioDecodeError, match="invalid"):
        read_pcm16(tmp_path / "nan.wav")
