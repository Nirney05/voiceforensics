"""Parallel data loading changes speed only: same scores, and finished runs stay reusable."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

from vf.config import load_config
from vf.data import datasets
from vf.train import loop
from vf.train.run import same_training_config


class _Segments(Dataset):
    def __len__(self) -> int:
        return 10

    def __getitem__(self, i: int) -> dict[str, Any]:
        return {"meta": {"audio_id": f"c{i}", "segment": 0, "start_sample": 0, "label": i % 2}, "label": i % 2,
                "x": torch.tensor([float(i), 2.0 * i])}


def test_validation_scoring_uses_the_configured_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    used: list[int] = []
    real = loop.DataLoader

    def spy(*a: Any, **k: Any) -> Any:
        used.append(k.get("num_workers", 0))
        return real(*a, **k)

    monkeypatch.setattr(loop, "DataLoader", spy)
    model = torch.nn.Identity()
    serial = loop.predict_segments(model, _Segments(), "features", "cpu", 4)  # type: ignore[arg-type]
    parallel = loop.predict_segments(model, _Segments(), "features", "cpu", 4, num_workers=2)  # type: ignore[arg-type]
    assert used == [0, 2]
    assert parallel.equals(serial)


def test_real_speech_run_loads_in_parallel() -> None:
    assert load_config("configs/data/asvspoof2019_la.yaml", "configs/experiments/EXP-001.yaml").train.num_workers == 8


def test_only_the_worker_count_is_ignored_when_reusing_a_run() -> None:
    old = load_config("configs/toy_smoke.yaml").model_dump(mode="json")
    assert same_training_config(old, load_config("configs/toy_smoke.yaml", overrides=["train.num_workers=4"]))
    assert not same_training_config(old, load_config("configs/toy_smoke.yaml", overrides=["train.lr_head=0.5"]))
    assert old["train"]["num_workers"] == 0, "the stored config must not be modified"


def test_workers_do_not_each_keep_their_own_copy_of_the_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Workers restart every epoch and read each clip once, so a cache there only uses memory."""
    df = pd.DataFrame({"audio_id": ["a"], "file_path": ["a.flac"], "sha256_pcm": ["0" * 64]})
    store = datasets.WaveStore(df, tmp_path, load_config().audio, tmp_path)
    assert store.disk is not None
    np.save(store.disk / f"a__{'0' * 12}.npy", np.ones(8, dtype=np.float32))
    monkeypatch.setattr(datasets, "get_worker_info", lambda: object(), raising=False)
    assert store.get("a").sum() == 8 and not store.mem
    monkeypatch.setattr(datasets, "get_worker_info", lambda: None)
    assert store.get("a").sum() == 8 and list(store.mem) == ["a"]


def test_interrupted_write_leaves_no_broken_cache_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    df = pd.DataFrame({"audio_id": ["a"], "file_path": ["a.flac"], "sha256_pcm": ["0" * 64]})
    store = datasets.WaveStore(df, tmp_path, load_config().audio, tmp_path)
    monkeypatch.setattr(store, "pre", lambda _: SimpleNamespace(wave=np.ones(8, dtype=np.float32), meta={}))

    def power_cut(f: Any, _: Any) -> None:
        Path(f).write_bytes(b"")
        raise OSError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(datasets.np, "save", power_cut)
        with pytest.raises(OSError, match="interrupted"):
            store.get("a")
    assert store.get("a").sum() == 8
    store.mem.clear()
    assert store.get("a").sum() == 8, "read back from disk"
