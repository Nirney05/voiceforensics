"""WavLM branch: frozen embeddings + small head first (rubric cat. 5), optional fine-tuning after.

* Embeddings are mean-pooled per layer and cached as [L+1, D] per segment, so the layer study (last /
  learned weighted sum / selected middle layers) needs no re-encoding.
* Checkpoint id and revision are recorded with every run. Default checkpoint: microsoft/wavlm-base-plus.
  Its license must be read from the model card and copied into the model registry before release.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch import nn

DEFAULT_CHECKPOINT = "microsoft/wavlm-base-plus"
DEFAULT_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"


class WavLMEncoder(nn.Module):
    def __init__(self, checkpoint: str | None = DEFAULT_CHECKPOINT, revision: str | None = None,
                 config: object | None = None):
        super().__init__()
        from transformers import WavLMConfig, WavLMModel

        self.checkpoint: str | None
        self.revision: str | None
        if config is not None:
            self.model = WavLMModel(config if isinstance(config, WavLMConfig) else WavLMConfig(**config))  # type: ignore[arg-type]
            self.checkpoint, self.revision = "random-init", None
        else:
            revision = revision or (DEFAULT_REVISION if checkpoint == DEFAULT_CHECKPOINT else None)
            if not checkpoint or (not revision and not Path(checkpoint).is_dir()):
                raise ValueError("Supply a local WavLM checkpoint or pin its immutable remote revision.")
            if revision:
                self.model = WavLMModel.from_pretrained(checkpoint, revision=revision)
            else:
                self.model = WavLMModel.from_pretrained(checkpoint, local_files_only=True)
            self.checkpoint, self.revision = checkpoint, revision
        self.n_layers = self.model.config.num_hidden_layers + 1
        self.dim = self.model.config.hidden_size

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """wave [B, samples] -> hidden states [B, L+1, T, D]."""
        out = self.model(wave, output_hidden_states=True)
        return torch.stack(out.hidden_states, dim=1)

    def freeze(self, trainable_top_layers: int = 0) -> None:
        for p in self.model.parameters():
            p.requires_grad = False
        if trainable_top_layers > 0:
            for layer in self.model.encoder.layers[-trainable_top_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True


@torch.no_grad()
def pooled_layer_embeddings(encoder: WavLMEncoder, wave: torch.Tensor) -> torch.Tensor:
    """[B, samples] -> [B, L+1, D] (mean over time). Used to fill the embedding cache."""
    encoder.eval()
    return encoder(wave).mean(dim=2)


class LayerAggregator(nn.Module):
    def __init__(self, n_layers: int, mode: Literal["last", "weighted", "select"] = "weighted",
                 select: list[int] | None = None):
        super().__init__()
        self.mode = mode
        self.select = select or []
        if mode == "weighted":
            self.w = nn.Parameter(torch.zeros(n_layers))
        if mode == "select" and not self.select:
            raise ValueError("mode=select needs layer indices")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, L+1, D] (pooled) or [B, L+1, T, D]."""
        if self.mode == "last":
            return h[:, -1]
        if self.mode == "select":
            return h[:, self.select].mean(dim=1)
        w = torch.softmax(self.w, dim=0)
        return torch.einsum("l,bl...->b...", w, h)

    def layer_weights(self) -> torch.Tensor | None:
        return torch.softmax(self.w, 0).detach() if self.mode == "weighted" else None


class WavLMHead(nn.Module):
    """Classifier on cached pooled layer embeddings [B, L+1, D]."""

    def __init__(self, n_layers: int, dim: int, hidden: int = 256, dropout: float = 0.2,
                 mode: Literal["last", "weighted", "select"] = "weighted", select: list[int] | None = None,
                 n_classes: int = 2):
        super().__init__()
        self.agg = LayerAggregator(n_layers, mode, select)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, n_classes)
        self.embed_dim = hidden

    def embed(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.agg(h))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(h))


class WavLMFineTune(nn.Module):
    """Encoder with top-k layers unfrozen + aggregator over time-pooled layers + head."""

    def __init__(self, encoder: WavLMEncoder, top_layers: int = 2, **head_kw: object):
        super().__init__()
        self.encoder = encoder
        self.encoder.freeze(top_layers)
        self.head = WavLMHead(encoder.n_layers, encoder.dim, **head_kw)  # type: ignore[arg-type]

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(wave).mean(dim=2))

    def param_groups(self, lr_encoder: float, lr_head: float, weight_decay: float) -> list[dict]:
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        return [{"params": enc, "lr": lr_encoder, "weight_decay": weight_decay},
                {"params": list(self.head.parameters()), "lr": lr_head, "weight_decay": weight_decay}]


def tiny_config() -> dict[str, object]:
    """Random-init WavLM small enough for unit tests and offline smoke runs (NOT a pretrained model)."""
    return {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
            "conv_dim": (32, 32, 32, 32, 32, 32, 32), "conv_stride": (5, 2, 2, 2, 2, 2, 2),
            "conv_kernel": (10, 3, 3, 3, 3, 2, 2), "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4,
            "num_buckets": 32, "max_bucket_distance": 100}
