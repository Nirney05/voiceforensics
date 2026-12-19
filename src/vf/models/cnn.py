"""Spectrogram CNN baseline: Conv2D blocks (32, 64, 128), global average pooling, dropout, 2-class head.
A baseline, not an optimum."""

from __future__ import annotations

import torch
from torch import nn


class SpecCNN(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (32, 64, 128), dropout: float = 0.3, n_classes: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 1
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, n_classes)
        self.embed_dim = c_in

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, dims, frames] -> [B, C] pooled embedding."""
        h = self.features(x.unsqueeze(1))
        return h.mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.embed(x)))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-2]  # last ReLU before final pooling
