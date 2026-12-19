"""RawNet2 (extension; Tak et al., ICASSP 2021, ASVspoof 2021 baseline B4), compact re-implementation.

Sinc-conv front end (mel-spaced band-pass init, fixed) -> residual blocks with filter-wise feature-map
scaling (FMS) -> GRU -> FC. Widths are configurable; defaults follow the published description as far as
recalled (20 sinc filters of length 1024, 2x20 + 4x128 residual filters, GRU 1024). Prefer the
organisers' reference implementation for reported numbers; skip if it threatens the schedule.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SincConv(nn.Module):
    filters: torch.Tensor

    def __init__(self, out_channels: int = 20, kernel_size: int = 1024, sample_rate: int = 16000):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size
        mel = torch.linspace(2595 * math.log10(1 + 30 / 700), 2595 * math.log10(1 + (sample_rate / 2 - 100) / 700),
                             out_channels + 1)
        hz = 700 * (10 ** (mel / 2595) - 1)
        n = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        window = torch.hamming_window(kernel_size, periodic=False)
        filters = []
        for lo, hi in zip(hz[:-1], hz[1:]):
            lo_n, hi_n = lo / sample_rate, hi / sample_rate
            h = 2 * hi_n * torch.sinc(2 * hi_n * n) - 2 * lo_n * torch.sinc(2 * lo_n * n)
            filters.append(h * window)
        self.register_buffer("filters", torch.stack(filters).unsqueeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(x, self.filters, padding=self.kernel_size // 2)


class ResFMS(nn.Module):
    def __init__(self, c_in: int, c_out: int, first: bool = False):
        super().__init__()
        self.pre = nn.Identity() if first else nn.Sequential(nn.BatchNorm1d(c_in), nn.LeakyReLU(0.3))
        self.conv1 = nn.Conv1d(c_in, c_out, 3, padding=1)
        self.bn = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 3, padding=1)
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.pool = nn.MaxPool1d(3)
        self.fms = nn.Linear(c_out, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(F.leaky_relu(self.bn(self.conv1(self.pre(x))), 0.3))
        h = self.pool(h + self.down(x))
        s = torch.sigmoid(self.fms(h.mean(-1))).unsqueeze(-1)
        return h * s + s


class RawNet2(nn.Module):
    def __init__(self, sinc_filters: int = 20, sinc_len: int = 1024, res1: int = 20, res2: int = 128,
                 gru: int = 1024, n_classes: int = 2, sample_rate: int = 16000):
        super().__init__()
        self.sinc = SincConv(sinc_filters, sinc_len, sample_rate)
        self.bn0 = nn.BatchNorm1d(sinc_filters)
        blocks = [ResFMS(sinc_filters, res1, first=True), ResFMS(res1, res1)]
        blocks += [ResFMS(res1 if i == 0 else res2, res2) for i in range(4)]
        self.blocks = nn.Sequential(*blocks)
        self.pre_gru = nn.Sequential(nn.BatchNorm1d(res2), nn.LeakyReLU(0.3))
        self.gru = nn.GRU(res2, gru, num_layers=3, batch_first=True)
        self.fc = nn.Linear(gru, gru)
        self.head = nn.Linear(gru, n_classes)
        self.embed_dim = gru

    def embed(self, wave: torch.Tensor) -> torch.Tensor:
        """wave: [B, samples]."""
        h = self.sinc(wave.unsqueeze(1)).abs()
        h = F.selu(self.bn0(F.max_pool1d(h, 3)))
        h = self.pre_gru(self.blocks(h))
        out, _ = self.gru(h.transpose(1, 2))
        return self.fc(out[:, -1])

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(wave))
