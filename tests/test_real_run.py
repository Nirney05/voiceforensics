"""Laptop-sized real-speech run: file names, subsets, split isolation, and every stage on the toy corpus."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from vf.config import REPO_ROOT, load_config
from vf.data import splits
from vf.data.manifest import load_license_ids
from vf.eval.evaluate import safe_filename, stratified_subset
from vf.eval.robustness import default_suite


def test_every_transform_gives_a_distinct_windows_safe_filename() -> None:
    names = [safe_filename(t.key) for t in default_suite()]
    assert len(set(names)) == len(names)
    assert not any(c in n for n in names for c in '<>:"/\\|?*')
    assert safe_filename("a\\b|c") == "a_b_c"


def test_stratified_subset_is_fixed_and_keeps_every_generator() -> None:
    df = pd.DataFrame({"audio_id": [f"c{i:04d}" for i in range(1000)],
                       "generator_id": ["bonafide"] * 100 + ["A07"] * 895 + ["A08"] * 5})
    a = stratified_subset(df, 100)
    b = stratified_subset(df.sample(frac=1, random_state=3), 100)
    assert list(a["audio_id"]) == list(b["audio_id"])  # independent of row order
    assert a["generator_id"].value_counts().to_dict() == {"A07": 90, "bonafide": 10, "A08": 1}
    assert len(stratified_subset(df, 5000)) == 1000
    with pytest.raises(ValueError):
        stratified_subset(df, 0)


def test_real_and_toy_splits_use_separate_folders() -> None:
    toy = load_config("configs/toy_smoke.yaml").paths.splits_dir
    real = load_config("configs/data/asvspoof2019_la.yaml").paths.splits_dir
    assert toy != real
    toy_glob = {p.resolve() for p in (REPO_ROOT / toy).glob("*/*.json")}
    assert not any((REPO_ROOT / real).resolve() in p.parents for p in toy_glob)


def test_official_split_keeps_every_protocol_clip(tmp_path: Path, toy_manifest: pd.DataFrame) -> None:
    """Published scores use all protocol clips. Only the project's own splits may drop short ones."""
    from vf.cli import main

    df, _ = splits.speaker_grouped(toy_manifest, seed=0, ratios=(0.5, 0.25, 0.25))
    df.loc[df.index[0], "duration"] = 0.5
    df.to_parquet(tmp_path / "m.parquet")
    for scheme in ("official", "speaker"):
        assert main(["--set", f"paths.splits_dir={(tmp_path / 'splits').as_posix()}", "make-splits",
                     str(tmp_path / "m.parquet"), "--scheme", scheme, "--ratios", "0.5", "0.25", "0.25"]) == 0
    official, _ = splits.load_split(tmp_path / "splits", "official/official")
    speaker, _ = splits.load_split(tmp_path / "splits", "speaker/default")
    assert len(official) == len(df) and official["duration"].min() < 1.0
    assert speaker["duration"].min() >= 1.0


@pytest.mark.slow
def test_all_stages_on_toy(tmp_path: Path, toy_manifest: pd.DataFrame, toy_dir: Path,
                           monkeypatch: pytest.MonkeyPatch) -> None:
    from vf import real_run
    from vf.serve.runtime import ModelRuntime

    monkeypatch.delenv("VF_LOCKED_EVAL", raising=False)
    monkeypatch.setattr(real_run, "default_suite", lambda: default_suite()[:2] + default_suite()[-1:])
    d, meta = splits.speaker_grouped(toy_manifest[toy_manifest["duration"] >= 1.0], seed=0, ratios=(0.5, 0.25, 0.25))
    splits.save_split(d, meta, tmp_path / "splits", load_license_ids(REPO_ROOT / "data/license_log.yaml"))
    r = real_run.RealRun(
        base=(), split="speaker/default", seeds=(1, 2), subset=8, n_boot=20, out=str(tmp_path / "out"),
        registry=str(tmp_path / "registry.yaml"), dataset="toy", ssl=("model.ssl_checkpoint=tiny-random:0",), device="cpu",
        overrides=(f"paths.audio_root={toy_dir}", f"paths.splits_dir={tmp_path / 'splits'}",
                   f"paths.runs_dir={tmp_path / 'runs'}", f"paths.registry={tmp_path / 'registry.jsonl'}",
                   f"paths.feature_cache={tmp_path / 'cache'}", f"paths.locked_dir={tmp_path / 'locked'}",
                   "train.epochs=1", "train.batch_size=8", "abstention.min_support=2"))
    access_log = tmp_path / "locked" / "access_log.jsonl"

    with pytest.raises(SystemExit, match="train stage first"):
        real_run.evaluate(r)
    timing = json.loads(real_run.pilot(r, n_clips=1000, n_score=4).read_text())
    assert len(timing["models"]) == len(real_run.MODELS)
    assert all(m["score_s_per_clip"] > 0 and m["load_s"] > 0 for m in timing["models"])
    pilot_df, _ = splits.load_split(tmp_path / "splits", "pilot/pilot")
    assert set(pilot_df["split"]) == {"train", "val"}

    selection = json.loads(real_run.train(r).read_text())
    assert selection["primary"] == min(selection["models"], key=lambda n: selection["models"][n]["mean_val_eer"])
    assert not access_log.exists(), "pilot and training must never open the test set"

    real_run.evaluate(r)
    real_run.robustness(r)
    accesses = access_log.read_text()
    # full runs (LR 1 seed, 3 neural x 2 seeds, augmented LCNN 1 seed), then 4 neural models x 3 conditions
    assert len(accesses.splitlines()) == (1 + 3 * 2 + 1) + 4 * 3
    checkpoint = r.run_dir(real_run.MODELS[1], 1) / "best.pt"
    modified = checkpoint.stat().st_mtime_ns
    real_run.train(r)
    real_run.evaluate(r)
    real_run.robustness(r)
    assert access_log.read_text() == accesses and checkpoint.stat().st_mtime_ns == modified, "finished work is reused"

    # Once the test set has been used, changed settings must not overwrite the evaluated checkpoints.
    real_run.train(replace(r, overrides=(*r.overrides, "train.lr_head=0.01")))
    assert checkpoint.stat().st_mtime_ns == modified, "evaluated checkpoints are never retrained"
    # The report only reads saved results. Different settings must fail, not quietly score the test set again.
    with pytest.raises(SystemExit, match="robustness stage"):
        real_run.report(replace(r, subset=6))
    assert access_log.read_text() == accesses

    text = real_run.report(r).read_text(encoding="utf-8")
    assert "## Test results" in text and "## Robustness" in text and "Fusion (concat)" in text

    entries = yaml.safe_load(real_run.register(r).read_text())["models"]
    assert [e["name"] for e in entries if e["primary"]] == [selection["primary"]]
    with pytest.raises(ValueError, match="Procedural models"):  # toy models can never be served as research models
        ModelRuntime(tmp_path / "registry.yaml", profile="research")

    frozen = tmp_path / "out" / "selection.json"
    selection["models"]["lfcc_lcnn"]["runs"]["1"]["checkpoint_sha256"] = "0" * 64
    frozen.write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="differs from selection"):
        real_run.evaluate(r)


def test_augmented_lcnn_is_a_single_seed_ablation_without_mp3() -> None:
    """F-004: augmentation is measured as one extra model so the planned comparisons stay unaugmented."""
    from vf.real_run import MODELS, RealRun

    r = RealRun()
    specs = {m.name: m for m in MODELS}
    aug = specs["lfcc_lcnn_aug"]
    assert r.model_seeds(aug) == r.seeds[:1]
    cfg = r.config(aug)
    assert cfg.augment.enabled and "rawboost" in cfg.augment.ops and "mp3" not in cfg.augment.ops
    assert cfg.experiment.id == r.config(specs["lfcc_lcnn"]).experiment.id
    assert not r.config(specs["lfcc_lcnn"]).augment.enabled


def test_asvspoof2019_models_train_on_trimmed_audio() -> None:
    """F-002: the trimmed audit moved the nuisance-probe EER from 0.351 to 0.410, so 2019 LA runs trim silence."""
    from vf.real_run import MODELS, RealRun

    r = RealRun()
    assert all(r.config(m).audio.trim_silence for m in MODELS)
