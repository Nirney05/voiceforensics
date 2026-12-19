"""Dual-branch fusion (weeks 9-10): LFCC branch + WavLM branch, projected to a shared dimension.

Ablation A-E: A LFCC only, B WavLM only, C concatenation, D late fusion, E gated / attention fusion.
Both branches must see the same segment: `assert_aligned` raises on any audio_id / window / label mismatch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from torch import nn

from vf.data.guard import assert_not_protected
from vf.eval.metrics import eer
from vf.models.lcnn import LCNN
from vf.models.wavlm import LayerAggregator


class AlignmentError(AssertionError):
    pass


def assert_aligned(meta_a: Sequence[dict], meta_b: Sequence[dict]) -> None:
    if len(meta_a) != len(meta_b):
        raise AlignmentError(f"branch batch sizes differ: {len(meta_a)} vs {len(meta_b)}")
    for i, (a, b) in enumerate(zip(meta_a, meta_b)):
        for k in ("audio_id", "segment", "start_sample", "label"):
            if a.get(k) != b.get(k):
                raise AlignmentError(f"item {i}: {k} differs ({a.get(k)!r} vs {b.get(k)!r})")


class LFCCBranch(nn.Module):
    def __init__(self, feat_dim: int, d: int, backbone: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone or LCNN(feat_dim)
        self.proj = nn.Linear(self.backbone.embed_dim, d)  # type: ignore[arg-type]

    def forward(self, lfcc: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone.embed(lfcc))  # type: ignore[operator]


class WavLMBranch(nn.Module):
    def __init__(self, n_layers: int, dim: int, d: int, mode: Literal["last", "weighted", "select"] = "weighted"):
        super().__init__()
        self.agg = LayerAggregator(n_layers, mode)
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(self.agg(h))


class FusionModel(nn.Module):
    def __init__(self, feat_dim: int, n_layers: int, ssl_dim: int, d: int = 128,
                 strategy: Literal["concat", "gated", "attention"] = "concat", modality_dropout: float = 0.0,
                 hidden: int = 128, dropout: float = 0.2, n_classes: int = 2):
        super().__init__()
        self.lfcc = LFCCBranch(feat_dim, d)
        self.ssl = WavLMBranch(n_layers, ssl_dim, d)
        self.strategy = strategy
        self.p_drop = modality_dropout
        if strategy == "concat":
            fused = 2 * d
        elif strategy == "gated":
            self.gate = nn.Linear(2 * d, d)
            fused = d
        elif strategy == "attention":
            self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
            self.type_emb = nn.Parameter(torch.zeros(2, d))
            fused = d
        else:
            raise ValueError(strategy)
        self.mlp = nn.Sequential(nn.Linear(fused, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        self._last_gate: torch.Tensor | None = None

    def _modality_dropout(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.p_drop <= 0:
            return a, b
        r = torch.rand(a.shape[0], device=a.device)
        drop_a = (r < self.p_drop / 2).float().unsqueeze(1)
        drop_b = ((r >= self.p_drop / 2) & (r < self.p_drop)).float().unsqueeze(1)  # never both
        return a * (1 - drop_a), b * (1 - drop_b)

    def forward(self, lfcc: torch.Tensor, ssl: torch.Tensor) -> torch.Tensor:
        a, b = self._modality_dropout(self.lfcc(lfcc), self.ssl(ssl))
        if self.strategy == "concat":
            h = torch.cat([a, b], dim=1)
        elif self.strategy == "gated":
            g = torch.sigmoid(self.gate(torch.cat([a, b], dim=1)))
            self._last_gate = g.detach()
            h = g * a + (1 - g) * b
        else:
            tokens = torch.stack([a, b], dim=1) + self.type_emb
            h, w = self.attn(self.query.expand(a.shape[0], -1, -1), tokens, tokens)
            self._last_gate = w.detach().squeeze(1)
            h = h.squeeze(1)
        return self.mlp(h)


def late_fusion(p_lfcc: np.ndarray, p_ssl: np.ndarray, a: float) -> np.ndarray:
    """P_final = a * P_LFCC + (1 - a) * P_WavLM, on CALIBRATED branch probabilities."""
    return a * np.asarray(p_lfcc) + (1 - a) * np.asarray(p_ssl)


def choose_late_weight(p_lfcc_val: np.ndarray, p_ssl_val: np.ndarray, y_val: np.ndarray, split: str,
                       grid: Sequence[float] = tuple(np.round(np.linspace(0, 1, 21), 2))) -> tuple[float, list[dict]]:
    assert_not_protected(split, "choose the late-fusion weight")
    trials = [{"a": float(a), "val_eer": eer(late_fusion(p_lfcc_val, p_ssl_val, a), y_val)[0]} for a in grid]
    best = min(trials, key=lambda t: (t["val_eer"], abs(t["a"] - 0.5)))  # tie-break towards equal weighting
    return best["a"], trials
