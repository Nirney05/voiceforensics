"""Weeks 1-2: manifest, builders, integrity, dedup, splits, leakage, guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vf.config import REPO_ROOT
from vf.data import builders, leakage, splits
from vf.data.dedup import duplicate_clusters, fingerprint, near_duplicate_pairs
from vf.data.guard import LockedSplitError, TestGuard, assert_not_protected
from vf.data.manifest import MANIFEST_COLUMNS, load_license_ids, validate_manifest

LICENSES = load_license_ids(REPO_ROOT / "data/license_log.yaml")


def test_manifest_validates(toy_manifest: pd.DataFrame) -> None:
    rep = validate_manifest(toy_manifest, LICENSES)
    assert rep.ok, rep.errors


@pytest.mark.parametrize("col", list(MANIFEST_COLUMNS))
def test_manifest_fails_on_missing_field(toy_manifest: pd.DataFrame, col: str) -> None:
    assert not validate_manifest(toy_manifest.drop(columns=[col]), LICENSES).ok


def test_manifest_semantic_errors(toy_manifest: pd.DataFrame) -> None:
    bad = toy_manifest.copy()
    bad.loc[bad.index[0], "attack_type"] = "tts"  # genuine row with an attack type
    bad.loc[bad.index[1], "license_id"] = "not_in_log"
    bad = pd.concat([bad, bad.iloc[[2]]])  # duplicate audio_id
    errs = " ".join(validate_manifest(bad, LICENSES).errors)
    assert "attack_type" in errs and "license_id" in errs and "duplicate audio_id" in errs


def test_license_log_complete() -> None:
    import yaml

    entries = yaml.safe_load((REPO_ROOT / "data/license_log.yaml").read_text())["entries"]
    for e in entries:
        for k in ("license_id", "dataset", "source_url", "license", "access", "redistribution", "verified"):
            assert k in e, (e["license_id"], k)


def test_la19_parser() -> None:
    r = builders.parse_la19_line("LA_0079 LA_T_1138215 - - bonafide")
    assert r["key"] == "bonafide" and r["speaker"] == "LA_0079"
    r = builders.parse_la19_line("LA_0098 LA_D_1105538 - A04 spoof")
    assert r["system"] == "A04"
    with pytest.raises(ValueError):
        builders.parse_la19_line("LA_0098 LA_D_1105538 - - spoof")


def test_2021_parser() -> None:
    r = builders.parse_2021_line("LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval")
    assert (r["attack"], r["key"], r["codec"], r["subset"]) == ("A07", "spoof", "alaw", "eval")


def test_mlaad_and_itw_parsers(tmp_path) -> None:  # noqa: ANN001
    d = tmp_path / "fake" / "en" / "vits"
    d.mkdir(parents=True)
    (d / "meta.csv").write_text("path|original_file|language|is_original_language|duration|training_data|model_name|"
                                "architecture|transcript\n./fake/en/vits/a.wav|x.wav|en|True|2.0|ljs|vits-ljs|vits|hi\n")
    df = builders.mlaad(tmp_path)
    assert df.iloc[0]["generator_family"] == "vits" and df.iloc[0]["split"] == "external"
    (tmp_path / "meta.csv").write_text("file,speaker,label\n0.wav,Alice,bona-fide\n1.wav,Alice,spoof\n")
    df = builders.in_the_wild(tmp_path)
    assert list(df["label"]) == [0, 1]


def test_pcm_hash_is_container_independent(tmp_path) -> None:  # noqa: ANN001
    import soundfile as sf

    from tests.conftest import speechlike
    from vf.audio.io import pcm_sha256, read_pcm16

    pcm = (speechlike(1, 1.0) * 32767).astype(np.int16)  # the same 16-bit samples in two containers
    sf.write(tmp_path / "a.wav", pcm, 16000, subtype="PCM_16")
    sf.write(tmp_path / "a.flac", pcm, 16000, subtype="PCM_16")
    assert pcm_sha256(read_pcm16(tmp_path / "a.wav")[0]) == pcm_sha256(read_pcm16(tmp_path / "a.flac")[0])


def test_near_duplicates_detected_without_false_positives() -> None:
    from tests.conftest import speechlike
    from vf.data.dedup import descriptor

    rng = np.random.default_rng(0)
    a = speechlike(1)
    rms = float(np.sqrt(np.mean(a**2)))
    near = 0.8 * a + rms * 0.1 * rng.standard_normal(len(a)).astype(np.float32)  # 20 dB SNR, -2 dB gain
    shifted = np.concatenate([np.zeros(512, np.float32), a])  # time offset of 2 hops
    clips = {"a": a, "near": near, "shift": shifted, "other": speechlike(2), "other2": speechlike(3)}
    pairs = near_duplicate_pairs({k: fingerprint(v) for k, v in clips.items()},
                                 descriptors={k: descriptor(v) for k, v in clips.items()})
    found = {frozenset(p) for p in pairs[["audio_id_a", "audio_id_b"]].itertuples(index=False)}
    assert frozenset({"a", "near"}) in found and frozenset({"a", "shift"}) in found
    assert not any("other" in p or "other2" in p for p in found)


def test_toy_dedup_and_split_keeps_duplicates_together(toy_manifest: pd.DataFrame) -> None:
    cl = duplicate_clusters(toy_manifest)
    df, meta = splits.speaker_grouped(toy_manifest, seed=0, dup_cluster=cl)
    assert leakage.errors(leakage.run_all(df, clusters=cl)) == []
    assert len(meta.split_hash) == 64


def test_speaker_split_no_overlap_and_deterministic(toy_manifest: pd.DataFrame) -> None:
    a, ma = splits.speaker_grouped(toy_manifest, seed=3)
    b, mb = splits.speaker_grouped(toy_manifest, seed=3)
    c, mc = splits.speaker_grouped(toy_manifest, seed=4)
    assert ma.split_hash == mb.split_hash
    assert ma.split_hash != mc.split_hash or a["split"].equals(c["split"])
    assert leakage.speaker_overlap(a) == []


def test_unseen_generator_fold_holds_family_out(toy_manifest: pd.DataFrame) -> None:
    df, meta = splits.unseen_generator(toy_manifest, ["neural_waveform"], seed=0)
    trval = df[df["split"].isin(["train", "val"]) & (df["label"] == 1)]
    assert "neural_waveform" not in set(trval["generator_family"])
    assert ((df["split"] == "test") & (df["generator_family"] == "neural_waveform")).any()
    assert leakage.generator_holdout(df, meta.held_out_families) == []


def test_leakage_checks_catch_injected_problems(toy_manifest: pd.DataFrame) -> None:
    df, _ = splits.speaker_grouped(toy_manifest, seed=0)
    bad = df.copy()
    test_idx = bad.index[bad["split"] == "test"][0]
    bad.loc[test_idx, "speaker_id"] = bad.loc[bad["split"] == "train", "speaker_id"].iloc[0]
    bad.loc[test_idx, "sha256_pcm"] = bad.loc[bad["split"] == "train", "sha256_pcm"].iloc[0]
    checks = {f.check for f in leakage.errors(leakage.run_all(bad))}
    assert {"speaker_overlap", "hash_overlap"} <= checks
    fold, meta = splits.unseen_generator(toy_manifest, ["neural_waveform"], seed=0)
    i = fold.index[(fold["split"] == "unused")][0]
    fold.loc[i, "split"] = "train"
    assert leakage.generator_holdout(fold, meta.held_out_families)


def test_split_hash_detects_tampering(toy_manifest: pd.DataFrame, tmp_path) -> None:  # noqa: ANN001
    df, meta = splits.speaker_grouped(toy_manifest, seed=0)
    splits.save_split(df, meta, tmp_path, LICENSES)
    splits.load_split(tmp_path, "speaker/default")
    p = tmp_path / "speaker" / "default.parquet"
    t = pd.read_parquet(p)
    t.loc[0, "split"] = "train" if t.loc[0, "split"] != "train" else "val"
    t.to_parquet(p)
    with pytest.raises(ValueError, match="hash mismatch"):
        splits.load_split(tmp_path, "speaker/default")


def test_test_guard(tmp_path, toy_manifest: pd.DataFrame) -> None:  # noqa: ANN001
    df, _ = splits.speaker_grouped(toy_manifest, seed=0)
    with pytest.raises(LockedSplitError):
        TestGuard(tmp_path, unlocked=True).select(df, "test", "train")
    with pytest.raises(LockedSplitError):
        TestGuard(tmp_path, unlocked=True).select(df, "test", "select")
    with pytest.raises(LockedSplitError):
        TestGuard(tmp_path, unlocked=False).select(df, "test", "evaluate")
    g = TestGuard(tmp_path, unlocked=True)
    assert len(g.select(df, "test", "evaluate", checkpoint_sha="c1", split_hash="h"))
    with pytest.raises(LockedSplitError, match="already evaluated"):
        g.select(df, "test", "evaluate", checkpoint_sha="c1", split_hash="h")
    g.select(df, "test", "evaluate", checkpoint_sha="c1", split_hash="h", allow_repeat=True, reason="doc")
    assert len((tmp_path / "access_log.jsonl").read_text().splitlines()) == 2
    with pytest.raises(LockedSplitError):
        assert_not_protected("external", "calibrate")
