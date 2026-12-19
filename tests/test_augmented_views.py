"""Augmented copies for models that read stored WavLM outputs: both branches must hear the same distorted clip."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from vf.audio.augment import Augmenter
from vf.config import Config, load_config
from vf.data import datasets
from vf.data.datasets import (
    SegmentDataset,
    WaveStore,
    build_feature_cache,
    build_ssl_cache,
    build_view_caches,
)
from vf.models.wavlm import WavLMEncoder, tiny_config
from vf.train.run import check_augmentation, same_training_config

OV = ["augment.enabled=true", "augment.views=2", "augment.p=1.0", "augment.ops=[reverb,noise]", "audio.trim_silence=false"]


def _cfg(*extra: str) -> Config:
    return load_config("configs/experiments/EXP-003.yaml", overrides=[*OV, *extra])


@pytest.fixture
def clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[pd.DataFrame, WaveStore, Any, Path]:
    rng = np.random.default_rng(0)
    waves = {"a": rng.normal(0, 0.1, 16000 * 9), "b": rng.normal(0, 0.1, 16000 * 2)}
    df = pd.DataFrame({"audio_id": list(waves), "file_path": ["a", "b"], "sha256_pcm": ["1" * 64, "2" * 64], "label": [0, 1]})
    store = WaveStore(df, tmp_path, _cfg().audio)
    monkeypatch.setattr(store, "get", lambda aid: waves[aid].astype(np.float32))
    torch.manual_seed(0)
    return df, store, WavLMEncoder(config=tiny_config()), tmp_path


def _views(clips: Any, cfg: Config, workers: int = 0) -> list[Any]:
    df, store, enc, root = clips
    return build_view_caches(df, store, cfg, "lfcc", enc, root / f"w{workers}", "cpu", workers)


def test_both_branches_get_the_same_augmented_window(clips: Any) -> None:
    df, store, enc, _ = clips
    cfg = _cfg()
    views = _views(clips, cfg)
    assert len(views) == 2
    for v, (feat, ssl) in enumerate(views):
        for aid in df["audio_id"]:
            wave = datasets.augmented_view(store.get(aid), aid, v, Augmenter(cfg.augment))
            segs, _ = datasets.segment_signal(wave, cfg.audio, aid)
            ext = datasets.build_extractor("lfcc", cfg.features, 16000)
            np.testing.assert_allclose(feat.get(aid)[0], np.stack([ext(s) for s in segs]), rtol=1e-5, atol=1e-4)
            want = datasets_pooled(enc, segs)
            np.testing.assert_allclose(ssl.get(aid)[0], want, atol=2e-3)
            np.testing.assert_array_equal(feat.get(aid)[1], ssl.get(aid)[1])


def datasets_pooled(enc: Any, segs: np.ndarray) -> np.ndarray:
    from vf.models.wavlm import pooled_layer_embeddings

    return pooled_layer_embeddings(enc, torch.from_numpy(segs)).numpy()


def test_copies_differ_from_each_other_and_do_not_depend_on_workers(clips: Any) -> None:
    cfg = _cfg()
    one, two = _views(clips, cfg), _views(clips, cfg, workers=2)
    assert not np.allclose(one[0][1].get("a")[0], one[1][1].get("a")[0])
    for x, y in zip(one, two):
        np.testing.assert_allclose(x[0].get("a")[0], y[0].get("a")[0], atol=1e-4)  # thread-count rounding only
        np.testing.assert_allclose(x[1].get("a")[0], y[1].get("a")[0], atol=2e-3)


def test_changed_settings_never_reuse_old_copies(clips: Any) -> None:
    a, b = _views(clips, _cfg()), _views(clips, _cfg("augment.snr_db=[3]"))
    assert a[0][0].dir != b[0][0].dir and a[0][1].dir != b[0][1].dir


def test_training_mixes_clean_and_augmented_copies_and_keeps_branches_paired(clips: Any) -> None:
    df, store, enc, root = clips
    cfg = _cfg()
    feat = build_feature_cache(df, store, cfg.audio, cfg.features, "lfcc", root)
    ssl = build_ssl_cache(df, store, cfg.audio, enc, root)
    caches = [(feat, ssl), *_views(clips, cfg)]
    ds = SegmentDataset(df, store, cfg.audio, cfg.features, "features+ssl", "train", "lfcc", feat, ssl, seed=1,
                        views=caches[1:])
    seen = set()
    for epoch in range(40):
        ds.set_epoch(epoch)
        item = ds[0]
        seg = item["meta"]["segment"]
        hits = [i for i, (f, s) in enumerate(caches) if np.array_equal(f.get("a")[0][seg], item["x"].numpy())
                and np.array_equal(s.get("a")[0][seg], item["ssl"].numpy())]
        assert len(hits) == 1, "both inputs must come from one copy"
        seen.add(hits[0])
    assert seen == {0, 1, 2}


def test_evaluation_refuses_augmented_copies(clips: Any) -> None:
    df, store, enc, root = clips
    cfg = _cfg()
    ssl = build_ssl_cache(df, store, cfg.audio, enc, root)
    with pytest.raises(ValueError, match="clean"):
        SegmentDataset(df, store, cfg.audio, cfg.features, "ssl", "eval", None, None, ssl, views=_views(clips, cfg))


def test_augmentation_that_would_miss_the_wavlm_branch_is_refused() -> None:
    with pytest.raises(ValueError, match="augment.views"):
        check_augmentation(_cfg("augment.views=0"))
    check_augmentation(_cfg())
    check_augmentation(load_config("configs/experiments/EXP-001.yaml", overrides=["augment.enabled=true"]))


def test_runs_saved_before_the_views_setting_stay_reusable() -> None:
    cfg = load_config("configs/toy_smoke.yaml")
    old = json.loads(cfg.model_dump_json())
    del old["augment"]["views"]
    assert same_training_config(old, cfg)
    assert not same_training_config(old, load_config("configs/toy_smoke.yaml", overrides=["augment.views=2"]))
