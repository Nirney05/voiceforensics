"""Typed configuration: YAML files deep-merged in order, validated by pydantic, hashed for caching."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResampleCfg(_Cfg):
    method: Literal["sinc_interp_kaiser", "sinc_interp_hann"] = "sinc_interp_kaiser"
    lowpass_filter_width: int = 64
    rolloff: float = 0.9475937167399596
    beta: float = 14.769656459379492


class AudioCfg(_Cfg):
    sample_rate: int = 16000
    channels: Literal[1] = 1
    segment_s: float = 4.0
    overlap_s: float = 1.0
    min_duration_s: float = 1.0
    short_clip_s: float = 2.0
    pad_policy: Literal["repeat", "zero", "reflect"] = "repeat"
    amplitude_policy: Literal["none", "peak", "rms"] = "none"
    target_peak: float = 0.95
    target_rms_dbfs: float = -23.0
    silence_frame_ms: float = 25.0
    silence_threshold_dbfs: float = -50.0
    trim_silence: bool = False  # F-002: trim leading/trailing silence in the shared preprocessing path
    trim_top_db: float = 40.0   # frames this far below the loudest frame count as silence
    resample: ResampleCfg = ResampleCfg()

    @model_validator(mode="after")
    def _check(self) -> AudioCfg:
        if not 0 <= self.overlap_s < self.segment_s:
            raise ValueError("overlap_s must be in [0, segment_s)")
        if self.min_duration_s > self.short_clip_s:
            raise ValueError("min_duration_s must be <= short_clip_s")
        return self

    @property
    def hop_s(self) -> float:
        return self.segment_s - self.overlap_s

    @property
    def segment_samples(self) -> int:
        return int(round(self.segment_s * self.sample_rate))


class MfccCfg(_Cfg):
    n: int = Field(default=20, ge=13, le=40)
    win_ms: float = 25
    hop_ms: float = 10
    n_fft: int = 512
    n_mels: int = 40
    deltas: bool = True


class LfccCfg(_Cfg):
    n: int = 20
    win_ms: float = 25
    hop_ms: float = 10
    n_fft: int = 512
    n_filter: int = 20
    deltas: bool = True


class CqccCfg(_Cfg):
    n: int = 20
    bins_per_octave: int = 12
    n_octaves: int = 8
    hop_length: int = 128
    resample_period: int = 16
    deltas: bool = True


class LogmelCfg(_Cfg):
    n_mels: int = 80
    win_ms: float = 25
    hop_ms: float = 10
    n_fft: int = 512


class FeaturesCfg(_Cfg):
    mfcc: MfccCfg = MfccCfg()
    lfcc: LfccCfg = LfccCfg()
    cqcc: CqccCfg = CqccCfg()
    logmel: LogmelCfg = LogmelCfg()


class RirCfg(_Cfg):
    rt60_s: list[float] = [0.3, 0.6, 0.9]
    rir_dir: str | None = None


class AugmentCfg(_Cfg):
    enabled: bool = False
    # Ready-made augmented copies per training clip, for models that read stored WavLM outputs (0 = augment on the fly).
    views: int = Field(default=0, ge=0)
    p: float = Field(default=0.5, ge=0.0, le=1.0)
    same_for_both_classes: bool = True
    snr_db: list[float] = [20, 10, 0]
    noise_types: list[Literal["white", "pink", "brown"]] = ["white", "pink", "brown"]
    noise_dir: str | None = None
    mp3_kbps: list[int] = [128, 64, 32]
    rir: RirCfg = RirCfg()
    band_limit_hz: list[tuple[float, float]] = [(300.0, 3400.0), (50.0, 7000.0)]
    gain_db: tuple[float, float] = (-6.0, 6.0)
    mild_filter_db: float = 3.0
    ops: list[Literal["noise", "reverb", "mp3", "band_limit", "gain", "mild_filter", "rawboost"]] = [
        "noise", "reverb", "mp3", "band_limit", "gain", "mild_filter"]

    @field_validator("same_for_both_classes")
    @classmethod
    def _symmetric(cls, v: bool) -> bool:
        if not v:
            raise ValueError("Rule 3: augmentation must be identical for real and synthetic classes.")
        return v


class TrainCfg(_Cfg):
    loss: Literal["ce"] = "ce"
    optimizer: Literal["adamw"] = "adamw"
    lr_head: float = 1e-4
    lr_encoder: float = 2e-5
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 30
    early_stop_patience: int = 5
    seeds: list[int] = [1, 2, 3, 4, 5]
    amp: bool = True
    grad_clip: float | None = 5.0
    warmup_steps: int = 0
    scheduler: Literal["plateau", "cosine", "none"] = "plateau"
    balance: Literal["auto", "none", "class_weight", "balanced_sampler"] = "auto"
    imbalance_threshold: float = 3.0
    clip_aggregation: Literal["mean", "max"] = "mean"
    num_workers: int = 0
    max_train_segments_per_clip: int = 1


class EvalCfg(_Cfg):
    primary: Literal["eer"] = "eer"
    secondary: list[str] = ["auc", "f1", "ece"]
    bootstrap: int = 1000
    ci_level: float = 0.95
    threshold_from: Literal["validation"] = "validation"
    ece_bins: int = 15
    positive_class: Literal["synthetic"] = "synthetic"


class AbstentionCfg(_Cfg):
    target_risk: float = 0.05
    min_support: int = 20


class PathsCfg(_Cfg):
    audio_root: str = "data/raw"
    manifest: str = "data/manifests/toy.parquet"
    splits_dir: str = "data/splits"
    feature_cache: str = "cache/features"
    runs_dir: str = "runs"
    registry: str = "reports/registry/experiments.jsonl"
    license_log: str = "data/license_log.yaml"
    locked_dir: str = "reports/locked"


class TrackingCfg(_Cfg):
    backend: Literal["jsonl", "mlflow"] = "jsonl"
    mlflow_uri: str | None = None


class ExperimentCfg(_Cfg):
    id: str = "EXP-000"
    name: str = "unnamed"
    split: str = "speaker/default"     # <scheme>/<fold> under paths.splits_dir
    notes: str = ""


class Config(_Cfg):
    audio: AudioCfg = AudioCfg()
    features: FeaturesCfg = FeaturesCfg()
    augment: AugmentCfg = AugmentCfg()
    train: TrainCfg = TrainCfg()
    eval: EvalCfg = EvalCfg()
    abstention: AbstentionCfg = AbstentionCfg()
    paths: PathsCfg = PathsCfg()
    tracking: TrackingCfg = TrackingCfg()
    experiment: ExperimentCfg = ExperimentCfg()
    model: dict[str, Any] = Field(default_factory=dict)  # validated by the model builder
    data: dict[str, Any] = Field(default_factory=dict)   # dataset-builder options


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_override(item: str) -> dict[str, Any]:
    key, _, raw = item.partition("=")
    if not _:
        raise ValueError(f"override must look like a.b=value, got {item!r}")
    value = yaml.safe_load(raw)
    node: dict[str, Any] = {}
    cur = node
    parts = key.split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
    return node


def _load_yaml_tree(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML file, first merging any files listed under `inherits:` (paths relative to repo root)."""
    path = path if path.is_absolute() else (REPO_ROOT / path if not path.exists() else path)
    if path.resolve() in seen:
        raise ValueError(f"circular inherits at {path}")
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    merged: dict[str, Any] = {}
    for parent in data.pop("inherits", []) or []:
        merged = deep_merge(merged, _load_yaml_tree(Path(parent), (*seen, path.resolve())))
    return deep_merge(merged, data)


def load_config(*paths: str | Path, overrides: list[str] | None = None, with_base: bool = True) -> Config:
    merged: dict[str, Any] = {}
    files = ([REPO_ROOT / "configs" / "base.yaml"] if with_base else []) + [Path(p) for p in paths]
    for f in files:
        merged = deep_merge(merged, _load_yaml_tree(f))
    for o in overrides or []:
        merged = deep_merge(merged, _parse_override(o))
    return Config.model_validate(merged)


def canonical_json(obj: Any) -> str:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:n]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
