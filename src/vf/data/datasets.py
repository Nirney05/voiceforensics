"""Torch datasets over a split manifest. Every item carries (audio_id, segment, start_sample, label) so
scores trace back to a clip and offset, and so fusion branches can be checked for alignment."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from vf.audio.augment import Augmenter
from vf.audio.pipeline import Preprocessor
from vf.audio.segment import pad_to, plan_windows, segment_signal
from vf.config import AudioCfg, Config, FeaturesCfg
from vf.features.cache import FeatureCache
from vf.features.spectral import build_extractor
from vf.utils.repro import stable_int


class WaveStore:
    """Preprocessed waveforms with an LRU memory cache and an optional on-disk cache."""

    def __init__(self, df: pd.DataFrame, audio_root: str | Path, cfg: AudioCfg, disk_cache: str | Path | None = None,
                 max_items: int = 4096):
        self.paths = dict(zip(df["audio_id"], df["file_path"]))
        self.shas = dict(zip(df["audio_id"], df["sha256_pcm"])) if "sha256_pcm" in df else {}
        self.root = Path(audio_root)
        self.pre = Preprocessor(cfg)
        self.disk = Path(disk_cache) / self.pre.version if disk_cache else None
        if self.disk:
            self.disk.mkdir(parents=True, exist_ok=True)
        self.mem: OrderedDict[str, np.ndarray] = OrderedDict()
        self.max_items = max_items
        self.meta: dict[str, dict[str, Any]] = {}

    def add(self, df: pd.DataFrame) -> None:
        self.paths.update(dict(zip(df["audio_id"], df["file_path"])))
        if "sha256_pcm" in df:
            self.shas.update(dict(zip(df["audio_id"], df["sha256_pcm"])))

    def get(self, audio_id: str) -> np.ndarray:
        if audio_id in self.mem:
            self.mem.move_to_end(audio_id)
            return self.mem[audio_id]
        sha = self.shas.get(audio_id, "")[:12]
        f = self.disk / f"{audio_id.replace('/', '_')}__{sha}.npy" if self.disk else None
        if f is not None and f.exists():
            x = np.load(f)
        else:
            p = self.pre(str(self.root / self.paths[audio_id]))
            x = p.wave
            self.meta[audio_id] = p.meta
            if f is not None:
                tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")  # an interrupted write never looks finished
                np.save(tmp, x)
                tmp.replace(f)
        if get_worker_info() is not None:  # loader workers live for one epoch and read each clip once
            return x
        self.mem[audio_id] = x
        if len(self.mem) > self.max_items:
            self.mem.popitem(last=False)
        return x


def build_feature_cache(df: pd.DataFrame, store: WaveStore, audio: AudioCfg, feats: FeaturesCfg, name: str,
                        root: str | Path) -> FeatureCache:
    cache = FeatureCache(root, name, {"feature": getattr(feats, name).model_dump(), "audio": audio.model_dump(),
                                      "pp": store.pre.version}, store.shas)
    ext = build_extractor(name, feats, audio.sample_rate)
    for aid in df["audio_id"]:
        if cache.has(aid):
            continue
        segs, meta = segment_signal(store.get(aid), audio, aid)
        f = np.stack([ext(s) for s in segs])
        cache.put(aid, f, np.array([m.start_sample for m in meta]), np.array([m.pad_samples for m in meta]))
    return cache


def build_ssl_cache(df: pd.DataFrame, store: WaveStore, audio: AudioCfg, encoder: Any, root: str | Path,
                    batch: int = 8, device: str = "cpu") -> FeatureCache:
    from vf.models.wavlm import pooled_layer_embeddings

    cache = FeatureCache(root, "wavlm", {"checkpoint": encoder.checkpoint, "revision": encoder.revision,
                                         "audio": audio.model_dump(), "pp": store.pre.version, "pool": "mean"},
                         store.shas)
    encoder = encoder.to(device)
    for aid in df["audio_id"]:
        if cache.has(aid):
            continue
        segs, meta = segment_signal(store.get(aid), audio, aid)
        outs = [pooled_layer_embeddings(encoder, torch.from_numpy(segs[i : i + batch]).to(device)).cpu()
                for i in range(0, len(segs), batch)]
        cache.put(aid, torch.cat(outs).numpy().astype(np.float16), np.array([m.start_sample for m in meta]),
                  np.array([m.pad_samples for m in meta]))
    return cache


def augmented_view(x: np.ndarray, audio_id: str, view: int, aug: Augmenter) -> np.ndarray:
    """Copy number `view` of a whole clip. The draw depends on the clip id and view only, never on the label."""
    return aug(x, np.random.default_rng(stable_int("augmented-view", view, audio_id)))[0]


class _ViewClips(Dataset):
    """Prepares the distorted windows and their features in loader workers; WavLM then runs in the main process."""

    def __init__(self, todo: list[tuple[str, int]], store: WaveStore, cfg: Config, feature: str | None):
        self.todo, self.store, self.audio = todo, store, cfg.audio
        self.aug = Augmenter(cfg.augment, cfg.audio.sample_rate)
        self.ext = build_extractor(feature, cfg.features, cfg.audio.sample_rate) if feature else None

    def __len__(self) -> int:
        return len(self.todo)

    def __getitem__(self, i: int) -> dict[str, Any]:
        aid, view = self.todo[i]
        segs, meta = segment_signal(augmented_view(self.store.get(aid), aid, view, self.aug), self.audio, aid)
        return {"audio_id": aid, "view": view, "segs": segs, "starts": np.array([m.start_sample for m in meta]),
                "pads": np.array([m.pad_samples for m in meta]),
                "feats": np.stack([self.ext(s) for s in segs]) if self.ext else None}


ViewCaches = list[tuple[FeatureCache | None, FeatureCache]]


def build_view_caches(df: pd.DataFrame, store: WaveStore, cfg: Config, feature: str | None, encoder: Any,
                      root: str | Path, device: str = "cpu", workers: int = 0, batch: int = 32) -> ViewCaches:
    """`augment.views` distorted copies of every clip: (spectral features, WavLM outputs) of the same audio."""
    from vf.models.wavlm import pooled_layer_embeddings

    aug = cfg.augment.model_dump(exclude={"enabled", "views"})  # more copies later keep the ones already made
    out: ViewCaches = []
    for v in range(cfg.augment.views):
        key = {"audio": cfg.audio.model_dump(), "pp": store.pre.version, "augment": aug, "view": v}
        feat = FeatureCache(root, f"{feature}_aug", {"feature": getattr(cfg.features, feature).model_dump(), **key},
                            store.shas) if feature else None
        out.append((feat, FeatureCache(root, "wavlm_aug", {"checkpoint": encoder.checkpoint, "revision": encoder.revision,
                                                           "pool": "mean", **key}, store.shas)))
    todo = [(aid, v) for v, (f, s) in enumerate(out) for aid in df["audio_id"]
            if not (s.has(aid) and (f is None or f.has(aid)))]
    if not todo:
        return out
    encoder = encoder.to(device)
    loader = DataLoader(_ViewClips(todo, store, cfg, feature), batch_size=16, num_workers=workers, collate_fn=list)
    for items in loader:
        segs = torch.from_numpy(np.concatenate([it["segs"] for it in items]))
        emb = torch.cat([pooled_layer_embeddings(encoder, segs[i : i + batch].to(device)).cpu()
                         for i in range(0, len(segs), batch)]).numpy().astype(np.float16)
        at = 0
        for it in items:
            n, (f, s) = len(it["segs"]), out[it["view"]]
            if f is not None:
                f.put(it["audio_id"], it["feats"], it["starts"], it["pads"])
            s.put(it["audio_id"], emb[at : at + n], it["starts"], it["pads"])
            at += n
    return out


InputKind = Literal["features", "wave", "ssl", "features+ssl"]


class SegmentDataset(Dataset):
    """mode='eval': every fixed window of every clip (clean). mode='train': one window per clip per epoch.

    window='random': random offset (any input kind except ssl). window='fixed': a random one of the fixed
    windows, required whenever cached SSL embeddings are used (keeps both branches on the same window).
    views: ready-made augmented copies; each epoch draws the clean clip or one copy with equal chance.
    """

    def __init__(self, df: pd.DataFrame, store: WaveStore, audio: AudioCfg, feats: FeaturesCfg, inputs: InputKind,
                 mode: Literal["train", "eval"], feature: str | None = "lfcc", feat_cache: FeatureCache | None = None,
                 ssl_cache: FeatureCache | None = None, augmenter: Augmenter | None = None, seed: int = 0,
                 window: Literal["random", "fixed"] = "random", views: ViewCaches | None = None):
        if mode == "eval" and (augmenter is not None or views):
            raise ValueError("evaluation track must stay clean: no augmentation in eval mode")
        if "ssl" in inputs and ssl_cache is None:
            raise ValueError("ssl inputs need an SSL embedding cache")
        if "ssl" in inputs:
            window = "fixed"
        self.df = df.reset_index(drop=True)
        self.store, self.audio, self.inputs, self.mode = store, audio, inputs, mode
        self.feature = feature
        self.ext = build_extractor(feature, feats, audio.sample_rate) if feature and "features" in inputs else None
        self.feat_cache, self.ssl_cache, self.aug = feat_cache, ssl_cache, augmenter
        self.seed, self.window, self.epoch = seed, window, 0
        self.views = views or []
        self.labels = dict(zip(self.df["audio_id"], self.df["label"].astype(int)))
        self.items: list[tuple[str, int, int]] = []  # (audio_id, segment index or -1, start sample)
        if mode == "eval":
            for aid in self.df["audio_id"]:
                for i, (s, _) in enumerate(self._windows(aid)):
                    self.items.append((aid, i, s))
        else:
            self.items = [(aid, -1, -1) for aid in self.df["audio_id"]]

    def _windows(self, aid: str) -> list[tuple[int, int]]:
        for c in (self.feat_cache, self.ssl_cache):
            if c is not None and c.has(aid):
                starts = c.get(aid)[1]
                return [(int(s), int(s) + self.audio.segment_samples) for s in starts]
        hop = int(round(self.audio.hop_s * self.audio.sample_rate))
        return plan_windows(len(self.store.get(aid)), self.audio.segment_samples, hop)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        aid, seg, start = self.items[i]
        rng = np.random.default_rng(stable_int(self.seed, self.epoch, aid))
        x_full = self.store.get(aid)
        win = self.audio.segment_samples
        if self.mode == "train":
            if self.window == "fixed":
                ws = self._windows(aid)
                seg = int(rng.integers(len(ws)))
                start = ws[seg][0]
            else:
                start = int(rng.integers(0, max(1, len(x_full) - win + 1)))
        chunk = x_full[start : start + win]
        wave = pad_to(chunk, win, self.audio.pad_policy) if len(chunk) < win else chunk
        augmented = False
        if self.aug is not None:
            wave, ops = self.aug(wave, rng)
            augmented = bool(ops)
        out: dict[str, Any] = {"meta": {"audio_id": aid, "segment": seg, "start_sample": int(start),
                                        "label": self.labels[aid]}, "label": self.labels[aid]}
        feat_cache, ssl_cache = self.feat_cache, self.ssl_cache
        if self.views and (v := int(rng.integers(len(self.views) + 1))) > 0:
            feat_cache, ssl_cache = self.views[v - 1]
        if self.inputs == "wave":
            out["x"] = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))
        if "features" in self.inputs:
            if feat_cache is not None and seg >= 0 and not augmented and feat_cache.has(aid):
                f = feat_cache.get(aid)[0][seg]
            else:
                f = self.ext(np.ascontiguousarray(wave, dtype=np.float32))  # type: ignore[misc]
            out["x"] = torch.from_numpy(np.asarray(f, dtype=np.float32))
        if "ssl" in self.inputs:
            out["ssl"] = torch.from_numpy(ssl_cache.get(aid)[0][seg].astype(np.float32))  # type: ignore[union-attr]
            if self.inputs == "ssl":
                out["x"] = out.pop("ssl")
        return out


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"meta": [b["meta"] for b in batch], "label": torch.tensor([b["label"] for b in batch])}
    for k in ("x", "ssl"):
        if k in batch[0]:
            out[k] = torch.stack([b[k] for b in batch])
    return out
