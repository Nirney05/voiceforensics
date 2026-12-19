"""Experiment runner: train on train, select / calibrate / threshold on val, log every seed."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from vf.audio.augment import Augmenter
from vf.config import Config, canonical_json, config_hash, resolve
from vf.data.datasets import (
    SegmentDataset,
    WaveStore,
    build_feature_cache,
    build_ssl_cache,
    build_view_caches,
)
from vf.data.guard import TestGuard
from vf.data.manifest import load_license_ids
from vf.data.splits import load_split
from vf.eval.abstention import fit_three_state
from vf.eval.calibration import TemperatureScaler
from vf.eval.metrics import ece, eer
from vf.eval.stats import seed_summary
from vf.inference import RunArtifacts
from vf.models import classical
from vf.models import registry as model_registry
from vf.tracking.registry import ExperimentRegistry, RunRecord
from vf.train.loop import clip_scores, train
from vf.utils.logging import get_logger
from vf.utils.repro import set_seed, sha256_file

log = get_logger(__name__)


def _encoder(model_cfg: dict[str, Any]) -> Any:
    from vf.models.wavlm import WavLMEncoder, tiny_config

    ck = model_cfg.get("ssl_checkpoint", "microsoft/wavlm-base-plus")
    if ck.startswith("tiny-random"):
        log.warning("using a RANDOM-INIT tiny WavLM (%s): plumbing check only, not a pretrained encoder", ck)
        torch.manual_seed(int(ck.split(":")[1]) if ":" in ck else 0)
        return WavLMEncoder(config=tiny_config()), ck
    return WavLMEncoder(ck, model_cfg.get("ssl_revision")), ck


def check_augmentation(cfg: Config) -> None:
    """Stored WavLM outputs come from clean audio, so on-the-fly augmentation would reach the spectral branch only."""
    if cfg.augment.enabled and cfg.model["name"] in {"wavlm_head", "fusion"} and cfg.augment.views < 1:
        raise ValueError("Set augment.views to at least 1: this model reads stored WavLM outputs.")


class Prepared:
    def __init__(self, cfg: Config, device: str = "cpu"):
        check_augmentation(cfg)
        self.cfg = cfg
        guard = TestGuard(resolve(cfg.paths.locked_dir))
        self.df, self.meta = load_split(resolve(cfg.paths.splits_dir), cfg.experiment.split)
        self.train_df = guard.select(self.df, "train", "train")
        self.val_df = guard.select(self.df, "val", "select")
        both = pd.concat([self.train_df, self.val_df])
        self.store = WaveStore(both, resolve(cfg.paths.audio_root), cfg.audio, resolve("cache/waves"))
        self.licenses = load_license_ids(resolve(cfg.paths.license_log))
        m = cfg.model
        self.feature = m.get("feature", "lfcc")
        self.kind_hint = m["name"]
        self.feat_cache = None
        if m["name"] != "rawnet2" and m["name"] != "wavlm_head":
            self.feat_cache = build_feature_cache(both, self.store, cfg.audio, cfg.features, self.feature,
                                                  resolve(cfg.paths.feature_cache))
        self.ssl_cache = None
        self.ssl_shape: tuple[int, int] | None = None
        self.ssl_ck: str | None = None
        self.views = None
        if m["name"] in {"wavlm_head", "fusion"}:
            enc, self.ssl_ck = _encoder(m)
            self.ssl_cache = build_ssl_cache(both, self.store, cfg.audio, enc, resolve(cfg.paths.feature_cache),
                                             device=device)
            if cfg.augment.enabled:
                self.views = build_view_caches(self.train_df, self.store, cfg,
                                               self.feature if m["name"] == "fusion" else None, enc,
                                               resolve(cfg.paths.feature_cache), device, cfg.train.num_workers)
            del enc  # free GPU memory before the classifier trains
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            sample = self.ssl_cache.get(both["audio_id"].iloc[0])[0]
            self.ssl_shape = (int(sample.shape[1]), int(sample.shape[2]))


def _calibrate(val_clips: pd.DataFrame, cfg: Config) -> tuple[TemperatureScaler, Any, float, dict[str, float]]:
    z, y = val_clips["logit"].to_numpy(), val_clips["label"].to_numpy()
    ts = TemperatureScaler().fit(z, y, "val")
    p = ts(z)
    three = fit_three_state(p, y, "val", cfg.abstention.target_risk, cfg.abstention.min_support)
    e, thr = eer(p, y)
    metrics = {"val_eer": e, "val_ece_raw": ece(1 / (1 + np.exp(-z)), y, cfg.eval.ece_bins),
               "val_ece_calibrated": ece(p, y, cfg.eval.ece_bins), "temperature": ts.temperature}
    return ts, three, thr, metrics


def same_training_config(old: dict[str, Any], cfg: Config) -> bool:
    """Equal settings, ignoring the worker count: it changes loading speed, not which data a model sees.
    Settings added after a run was saved count as their defaults, which is how that run was trained."""
    def key(c: dict[str, Any]) -> dict[str, Any]:
        return {**c, "train": {**c["train"], "num_workers": 0}}

    return key(json.loads(canonical_json(Config.model_validate(old)))) == key(json.loads(canonical_json(cfg)))


def run_experiment(cfg: Config, seeds: list[int] | None = None, device: str | None = None,
                   resume: bool = False) -> dict[str, Any]:
    """Train every seed. With resume=True a seed is skipped only if its run.json was produced from the identical
    resolved config (worker count aside) AND the identical split hash (anything else retrains)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    prep = Prepared(cfg, device)
    seeds = seeds or cfg.train.seeds
    reg = ExperimentRegistry(resolve(cfg.paths.registry), cfg.tracking.backend, cfg.tracking.mlflow_uri)
    name = cfg.experiment.name
    base = resolve(cfg.paths.runs_dir) / cfg.experiment.id / name
    results = []
    for seed in seeds:
        set_seed(seed)
        run_dir = base / f"seed{seed}"
        if resume and (run_dir / "run.json").exists():
            old = RunArtifacts.load(run_dir)
            if old.split_hash == prep.meta.split_hash and same_training_config(old.config, cfg):
                log.info("%s seed %d: reusing existing run (same config and split hash)", name, seed)
                results.append({"seed": seed, "run_dir": str(run_dir), **old.val_metrics})
                continue
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if cfg.model["name"] == "classical":
            res = _run_classical(cfg, prep, seed, run_dir)
        else:
            res = _run_deep(cfg, prep, seed, run_dir, device)
        res["duration_s"] = time.time() - t0
        ts, three, thr, vm = _calibrate(res["val_clips"], cfg)
        res["val_clips"].assign(p=ts(res["val_clips"]["logit"].to_numpy())).to_parquet(run_dir / "val_clips.parquet")
        art = RunArtifacts(
            name=name, exp_id=cfg.experiment.id, seed=seed, kind=res["kind"], model_cfg=cfg.model,
            config=json.loads(canonical_json(cfg)), checkpoint=Path(res["checkpoint"]).name,
            checkpoint_sha256=sha256_file(res["checkpoint"]), calibration=ts.to_dict(), three_state=three.to_dict(),
            val_threshold_p=thr, val_metrics={**vm, **res.get("extra_metrics", {})}, split_name=cfg.experiment.split,
            split_hash=prep.meta.split_hash, preprocessing_version=prep.store.pre.version,
            ssl_shape=list(prep.ssl_shape) if prep.ssl_shape else None, ssl_checkpoint=prep.ssl_ck,
            extra={"history": res.get("history", []), "balance": res.get("balance", "none")})
        art.save(run_dir)
        reg.log(RunRecord(
            exp_id=cfg.experiment.id, name=name, architecture=cfg.model["name"],
            dataset_version=",".join(sorted(prep.df["dataset"].unique())), split_name=cfg.experiment.split,
            split_manifest_hash=prep.meta.split_hash, preprocessing_version=prep.store.pre.version,
            config_hash=config_hash(cfg), hyperparameters={**cfg.model, "train": cfg.train.model_dump()}, seed=seed,
            duration_s=res["duration_s"], val_metrics=art.val_metrics, checkpoint_path=str(res["checkpoint"]),
            checkpoint_sha256=art.checkpoint_sha256))
        results.append({"seed": seed, "run_dir": str(run_dir), **vm})
        log.info("%s seed %d: val EER %.4f (measured, validation split)", name, seed, vm["val_eer"])
    summary = {"exp_id": cfg.experiment.id, "name": name, "split": cfg.experiment.split,
               "split_hash": prep.meta.split_hash, "runs": results,
               "val_eer": seed_summary([r["val_eer"] for r in results])}
    (base / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _run_deep(cfg: Config, prep: Prepared, seed: int, run_dir: Path, device: str) -> dict[str, Any]:
    model, kind = model_registry.build(cfg.model, cfg, prep.ssl_shape)
    aug = Augmenter(cfg.augment, cfg.audio.sample_rate) if cfg.augment.enabled and not prep.views else None
    window = cfg.model.get("train_window", "random")
    tr = SegmentDataset(prep.train_df, prep.store, cfg.audio, cfg.features, kind, "train", prep.feature,
                        prep.feat_cache, prep.ssl_cache, aug, seed, window, prep.views)
    va = SegmentDataset(prep.val_df, prep.store, cfg.audio, cfg.features, kind, "eval", prep.feature,
                        prep.feat_cache, prep.ssl_cache)
    r = train(model, kind, tr, va, cfg.train, seed, run_dir, device, {"model": cfg.model})
    gate = getattr(model, "_last_gate", None)
    extra: dict[str, Any] = {"best_epoch": r.best_epoch, "epochs_run": r.epochs_run}
    if gate is not None:
        extra["mean_gate_lfcc"] = float(gate.mean())
    return {"kind": kind, "checkpoint": r.checkpoint, "val_clips": r.val_clips, "history": r.history,
            "balance": r.balance, "extra_metrics": extra}


def _segment_matrix(df: pd.DataFrame, cache: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X, y, ids = [], [], []
    for aid, lab in zip(df["audio_id"], df["label"]):
        f = cache.get(aid)[0]
        X.append(classical.pool_stats(f))
        y += [int(lab)] * len(f)
        ids += [aid] * len(f)
    return np.concatenate(X), np.array(y), ids


def _run_classical(cfg: Config, prep: Prepared, seed: int, run_dir: Path) -> dict[str, Any]:
    kind = cfg.model["params"]["kind"]
    Xtr, ytr, _ = _segment_matrix(prep.train_df, prep.feat_cache)
    Xva, yva, ids = _segment_matrix(prep.val_df, prep.feat_cache)
    # grid selection on clip-level validation EER would need refits per combo; segment-level val EER is used
    cw = classical.class_weight_for(cfg.train.balance, ytr, cfg.train.imbalance_threshold)
    model, grid = classical.grid_search(kind, Xtr, ytr, Xva, yva, seed, "val", cfg.model.get("grid"), class_weight=cw)
    seg = pd.DataFrame({"audio_id": ids, "logit": classical.score(model, Xva), "label": yva})
    ckpt = run_dir / "model.joblib"
    joblib.dump(model, ckpt)
    return {"kind": "classical", "checkpoint": str(ckpt), "balance": "class_weight" if cw else "none", "val_clips": clip_scores(seg, cfg.train.clip_aggregation),
            "extra_metrics": {"grid_best": grid.best_params, "grid_val_eer_segment": grid.best_val_eer}}
