"""Model factory: config dict -> (nn.Module, input kind). Input kinds tell the data loader what to feed."""

from __future__ import annotations

from typing import Any, Literal

from torch import nn

from vf.models.cnn import SpecCNN
from vf.models.fusion import FusionModel
from vf.models.lcnn import LCNN
from vf.models.rawnet2 import RawNet2
from vf.models.wavlm import WavLMHead

InputKind = Literal["features", "wave", "ssl", "features+ssl"]


def feat_dim(feature: str, cfg: Any) -> int:
    f = getattr(cfg.features, feature)
    if feature == "logmel":
        return f.n_mels
    return f.n * (3 if f.deltas else 1)


def build(model_cfg: dict[str, Any], cfg: Any, ssl_shape: tuple[int, int] | None = None) -> tuple[nn.Module, InputKind]:
    name = model_cfg["name"]
    kw = dict(model_cfg.get("params", {}))
    if name == "cnn":
        return SpecCNN(tuple(kw.pop("channels", (32, 64, 128))), **kw), "features"
    if name == "lcnn":
        return LCNN(feat_dim(model_cfg.get("feature", "lfcc"), cfg), **kw), "features"
    if name == "rawnet2":
        return RawNet2(sample_rate=cfg.audio.sample_rate, **kw), "wave"
    if name == "wavlm_head":
        if ssl_shape is None:
            raise ValueError("wavlm_head needs cached embedding shape (layers, dim)")
        return WavLMHead(ssl_shape[0], ssl_shape[1], **kw), "ssl"
    if name == "fusion":
        if ssl_shape is None:
            raise ValueError("fusion needs cached embedding shape (layers, dim)")
        return FusionModel(feat_dim(model_cfg.get("feature", "lfcc"), cfg), ssl_shape[0], ssl_shape[1], **kw), "features+ssl"
    raise ValueError(f"unknown model {name!r}")


def count_params(m: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)
