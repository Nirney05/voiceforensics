"""LFCC-LCNN with Max-Feature-Map (MFM(a, b) = max(a, b)).

Layout follows the LCNN of Lavrentyeva et al. (STC, Interspeech 2019) as used in the ASVspoof 2021
LFCC-LCNN baseline (B3), which adds two BLSTM layers and average pooling over time (ASVspoof 2021
summary paper, Sec. 4.2). Deviations are listed in reports/lcnn_deviations.md; the main ones:
  * 2-class softmax + CE head instead of the baseline's own loss head (kept identical across models).
  * Layer widths transcribed from the NII reference implementation from memory; verify layer-by-layer
    against https://github.com/nii-yamagishilab/project-NN-Pytorch-scripts before calling it faithful.
Input: LFCC [B, dims=60, frames] (20 static incl. c0 + delta + delta-delta, 20 ms / 10 ms).
"""

from __future__ import annotations

import torch
from torch import nn


class MFM2D(nn.Module):
    """Split channels in half and keep the element-wise max."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return torch.maximum(a, b)


class BLSTM(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2:
            raise ValueError("BLSTM dim must be even")
        self.lstm = nn.LSTM(dim, dim // 2, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lstm(x)[0]


class LCNN(nn.Module):
    def __init__(self, feat_dim: int = 60, n_classes: int = 2, dropout: float = 0.7):
        super().__init__()
        bn = lambda c: nn.BatchNorm2d(c, affine=False)  # noqa: E731
        self.body = nn.Sequential(
            nn.Conv2d(1, 64, 5, 1, 2), MFM2D(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 1), MFM2D(), bn(32),
            nn.Conv2d(32, 96, 3, 1, 1), MFM2D(), nn.MaxPool2d(2, 2), bn(48),
            nn.Conv2d(48, 96, 1), MFM2D(), bn(48),
            nn.Conv2d(48, 128, 3, 1, 1), MFM2D(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 1), MFM2D(), bn(64),
            nn.Conv2d(64, 64, 3, 1, 1), MFM2D(), bn(32),
            nn.Conv2d(32, 64, 1), MFM2D(), bn(32),
            nn.Conv2d(32, 64, 3, 1, 1), MFM2D(), nn.MaxPool2d(2, 2),
            nn.Dropout(dropout),
        )
        self.embed_dim = (feat_dim // 16) * 32
        self.blstm = nn.Sequential(BLSTM(self.embed_dim), BLSTM(self.embed_dim))
        self.head = nn.Linear(self.embed_dim, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, dims, frames] -> [B, embed_dim]."""
        h = self.body(x.transpose(1, 2).unsqueeze(1))          # [B, 32, T/16, F/16]
        b, c, t, f = h.shape
        h = h.permute(0, 2, 1, 3).reshape(b, t, c * f)          # [B, T', 32 * F/16]
        h = h + self.blstm(h)                                   # residual BLSTM as in the baseline
        return h.mean(dim=1)                                    # average pooling over time

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.body[-3]  # MFM before the last pooling
