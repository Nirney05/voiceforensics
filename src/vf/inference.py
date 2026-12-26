"""Load a trained run and score waveforms. Shared by evaluation, robustness, XAI and the API, so every
consumer uses the same preprocessing, segmentation, calibration and validation-fixed thresholds."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from vf.audio.segment import Segment, segment_signal
from vf.config import Config
from vf.eval.abstention import ThreeState
from vf.eval.calibration import TemperatureScaler
from vf.features.spectral import build_extractor
from vf.models import classical
from vf.models import registry as model_registry
from vf.utils.repro import sha256_file

RUN_FILE = "run.json"
_encoders: dict[tuple[str | None, str | None, str], Any] = {}  # frozen, so models can share one copy in memory
_last_embedding: dict[str, Any] = {}


@dataclass
class RunArtifacts:
    name: str
    exp_id: str
    seed: int
    kind: str                         # features | wave | ssl | features+ssl | classical
    model_cfg: dict[str, Any]
    config: dict[str, Any]            # full resolved Config
    checkpoint: str                   # relative to run dir
    checkpoint_sha256: str
    calibration: dict[str, Any]       # {"method": "temperature", "temperature": T, "fitted_on": "val"}
    three_state: dict[str, Any]       # {"t_low", "t_high", "target_risk", "fitted_on"}
    val_threshold_p: float            # EER threshold on calibrated P(synthetic), from validation
    val_metrics: dict[str, Any]
    split_name: str
    split_hash: str
    preprocessing_version: str
    ssl_shape: list[int] | None = None
    ssl_checkpoint: str | None = None
    version: str = "0.1.0"
    extra: dict[str, Any] = field(default_factory=dict)

    def save(self, run_dir: str | Path) -> None:
        (Path(run_dir) / RUN_FILE).write_text(json.dumps(asdict(self), indent=2, default=str))

    @classmethod
    def load(cls, run_dir: str | Path) -> RunArtifacts:
        return cls(**json.loads((Path(run_dir) / RUN_FILE).read_text()))


class Scorer:
    """Scores processed 16 kHz mono waveforms. Higher logit = more likely synthetic."""

    def __init__(self, run_dir: str | Path, device: str = "cpu", verify: bool = True,
                 expected_sha256: str | None = None):
        self.run_dir = Path(run_dir)
        self.art = RunArtifacts.load(self.run_dir)
        self.cfg = Config.model_validate(self.art.config)
        self.device = device
        ckpt = self.run_dir / self.art.checkpoint
        if ckpt.resolve().parent != self.run_dir.resolve():
            raise ValueError("Checkpoint must be inside its model bundle")
        if expected_sha256 is not None and self.art.checkpoint_sha256 != expected_sha256:
            raise ValueError("Checkpoint is inconsistent with the registry")
        if verify and sha256_file(ckpt) != self.art.checkpoint_sha256:
            raise ValueError(f"checkpoint hash mismatch for {ckpt}")
        self.temp = TemperatureScaler(self.art.calibration["temperature"], self.art.calibration.get("fitted_on", ""))
        ts = self.art.three_state
        self.three_state = ThreeState(ts["t_low"], ts["t_high"], ts.get("target_risk", 0.05), ts.get("fitted_on", ""))
        feature = self.art.model_cfg.get("feature", "lfcc")
        self.feature = feature
        self.ext = build_extractor(feature, self.cfg.features, self.cfg.audio.sample_rate) \
            if self.art.kind in {"features", "features+ssl", "classical"} else None
        self._encoder: Any = None
        if self.art.kind == "classical":
            self.model: Any = joblib.load(ckpt)
        else:
            shape = tuple(self.art.ssl_shape) if self.art.ssl_shape else None
            self.model, _ = model_registry.build(self.art.model_cfg, self.cfg, shape)  # type: ignore[arg-type]
            state = torch.load(ckpt, map_location=device, weights_only=True)
            self.model.load_state_dict(state["state_dict"])
            self.model.to(device).eval()

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            from vf.models.wavlm import WavLMEncoder, tiny_config

            ck = self.art.ssl_checkpoint
            if ck and ck.startswith("tiny-random"):
                torch.manual_seed(int(ck.split(":")[1]) if ":" in ck else 0)
                self._encoder = WavLMEncoder(config=tiny_config())
            else:
                key = (ck, self.art.model_cfg.get("ssl_revision"), str(self.device))
                if key not in _encoders:
                    _encoders[key] = WavLMEncoder(ck, key[1])
                    _encoders[key].freeze()
                self._encoder = _encoders[key]
            self._encoder.to(self.device).eval()
        return self._encoder

    def _inputs(self, segs: np.ndarray) -> tuple[torch.Tensor, ...]:
        k = self.art.kind
        x = torch.from_numpy(segs).to(self.device)
        if k == "wave":
            return (x,)
        feats = None
        if k in {"features", "features+ssl"}:
            feats = torch.from_numpy(np.stack([self.ext(s) for s in segs])).to(self.device)  # type: ignore[misc]
        ssl = None
        if k in {"ssl", "features+ssl"}:
            from vf.models.wavlm import pooled_layer_embeddings

            # The app's models read the same windows through the same frozen encoder, so keep the latest result.
            key = (id(self.encoder), hashlib.sha256(segs.tobytes()).hexdigest(), segs.shape)
            last = _last_embedding.get("value")
            if last is not None and last[0] == key:
                ssl = last[1]
            else:
                ssl = pooled_layer_embeddings(self.encoder, x).half().float()  # match float16 cache precision
                _last_embedding["value"] = (key, ssl)
        if k == "features":
            return (feats,)  # type: ignore[return-value]
        if k == "ssl":
            return (ssl,)  # type: ignore[return-value]
        return (feats, ssl)  # type: ignore[return-value]

    @torch.no_grad()
    def logits_for_segments(self, segs: np.ndarray, batch: int = 32) -> np.ndarray:
        if self.art.kind == "classical":
            X = classical.pool_stats(np.stack([self.ext(s) for s in segs]))  # type: ignore[misc]
            return classical.score(self.model, X)
        out = []
        for i in range(0, len(segs), batch):
            z = self.model(*self._inputs(segs[i : i + batch])).float()
            out.append((z[:, 1] - z[:, 0]).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def embed_wave(self, wave: np.ndarray) -> np.ndarray:
        """Mean over windows of the model's pooled embedding (for OOD distance). Torch models only."""
        if self.art.kind == "classical" or not hasattr(self.model, "embed"):
            raise ValueError("embedding not available for this model kind")
        segs, _ = segment_signal(wave, self.cfg.audio)
        e = self.model.embed(*self._inputs(segs)).float().cpu().numpy()
        return e.mean(0)

    def feature_map(self, wave: np.ndarray) -> np.ndarray:
        """Feature maps [n_windows, dims, frames] exactly as the model sees them (for attribution)."""
        segs, _ = segment_signal(wave, self.cfg.audio)
        return np.stack([self.ext(s) for s in segs])  # type: ignore[misc]

    def segment_logits(self, wave: np.ndarray, audio_id: str = "") -> tuple[np.ndarray, list[Segment]]:
        segs, meta = segment_signal(wave, self.cfg.audio, audio_id)
        return self.logits_for_segments(segs), meta

    def score_wave(self, wave: np.ndarray, audio_id: str = "") -> dict[str, Any]:
        z, meta = self.segment_logits(wave, audio_id)
        clip = float(z.mean() if self.cfg.train.clip_aggregation == "mean" else z.max())
        p = float(self.temp(np.array([clip]))[0])
        return {"logit": clip, "p": p, "decision": self.three_state.decide(p), "segment_logits": z,
                "segment_p": self.temp(z), "segments": meta}
