"""Training harness: AdamW, cross-entropy, validation-driven schedule, early stopping on validation EER,
mixed precision on CUDA, gradient clipping, checkpoint at best validation EER."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from vf.config import TrainCfg
from vf.data.datasets import SegmentDataset, collate
from vf.eval.metrics import eer
from vf.train import imbalance
from vf.utils.repro import sha256_file


def forward(model: nn.Module, batch: dict[str, Any], kind: str, device: str) -> torch.Tensor:
    if kind == "features+ssl":
        return model(batch["x"].to(device), batch["ssl"].to(device))
    return model(batch["x"].to(device))


@torch.no_grad()
def predict_segments(model: nn.Module, ds: SegmentDataset, kind: str, device: str, batch_size: int = 64,
                     num_workers: int = 0) -> pd.DataFrame:
    """Per-segment logit z = logit(synthetic) - logit(genuine)."""
    model.eval()
    rows = []
    for b in DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=num_workers):
        z = forward(model, b, kind, device).float()
        d = (z[:, 1] - z[:, 0]).cpu().numpy()
        for m, s in zip(b["meta"], d):
            rows.append({**m, "logit": float(s)})
    return pd.DataFrame(rows)


def clip_scores(seg: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    g = seg.groupby("audio_id")
    agg = g["logit"].mean() if how == "mean" else g["logit"].max()
    return pd.DataFrame({"audio_id": agg.index, "logit": agg.values, "label": g["label"].first().values,
                         "n_segments": g.size().values})


@dataclass
class TrainResult:
    best_val_eer: float
    best_epoch: int
    epochs_run: int
    history: list[dict[str, float]] = field(default_factory=list)
    checkpoint: str = ""
    checkpoint_sha256: str = ""
    val_segments: pd.DataFrame | None = None
    val_clips: pd.DataFrame | None = None
    duration_s: float = 0.0
    balance: str = "none"


def make_optimizer(model: nn.Module, cfg: TrainCfg) -> torch.optim.Optimizer:
    if hasattr(model, "param_groups"):
        groups = model.param_groups(cfg.lr_encoder, cfg.lr_head, cfg.weight_decay)  # type: ignore[operator]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr_head,
                   "weight_decay": cfg.weight_decay}]
    return torch.optim.AdamW(groups)


def train(model: nn.Module, kind: str, train_ds: SegmentDataset, val_ds: SegmentDataset, cfg: TrainCfg, seed: int,
          run_dir: str | Path, device: str = "cpu", extra_meta: dict[str, Any] | None = None) -> TrainResult:
    t0 = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    labels = train_ds.df["label"].to_numpy(int)
    info = imbalance.inspect(train_ds.df)
    strategy = imbalance.resolve_strategy(cfg.balance, info["ratio"], cfg.imbalance_threshold)
    loss_w = imbalance.class_weights(labels).to(device) if strategy == "class_weight" else None
    crit = nn.CrossEntropyLoss(weight=loss_w)
    g = torch.Generator().manual_seed(seed)
    sampler = imbalance.balanced_sampler(labels, seed) if strategy == "balanced_sampler" else None
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler,
                        collate_fn=collate, num_workers=cfg.num_workers, generator=g, drop_last=len(train_ds) > cfg.batch_size)
    opt = make_optimizer(model, cfg)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    steps_per_epoch = max(1, len(loader))
    total = steps_per_epoch * cfg.epochs
    if cfg.scheduler == "cosine":
        sched: Any = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps))
                                                       * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    elif cfg.scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    else:
        sched = None
    use_amp = cfg.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = (float("inf"), -1)
    history: list[dict[str, float]] = []
    ckpt = run_dir / "best.pt"
    bad_epochs = 0
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        train_ds.set_epoch(epoch)
        losses = []
        for b in loader:
            if cfg.warmup_steps and cfg.scheduler != "cosine" and step <= cfg.warmup_steps:
                for grp, base in zip(opt.param_groups, base_lrs):  # linear warmup, then hand over to plateau
                    grp["lr"] = base * min(1.0, (step + 1) / cfg.warmup_steps)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = crit(forward(model, b, kind, device), b["label"].to(device))
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if cfg.scheduler == "cosine":
                sched.step()
            losses.append(float(loss.detach()))
            step += 1
        seg = predict_segments(model, val_ds, kind, device, num_workers=cfg.num_workers)
        clips = clip_scores(seg, cfg.clip_aggregation)
        val_eer = eer(clips["logit"].to_numpy(), clips["label"].to_numpy())[0]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                        "val_eer": val_eer, "lr": opt.param_groups[-1]["lr"]})
        if cfg.scheduler == "plateau":
            sched.step(val_eer)
        if val_eer < best[0] - 1e-9:
            best = (val_eer, epoch)
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_eer": val_eer, "seed": seed,
                        "meta": extra_meta or {}}, ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stop_patience:
                break
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["state_dict"])
    seg = predict_segments(model, val_ds, kind, device, num_workers=cfg.num_workers)
    clips = clip_scores(seg, cfg.clip_aggregation)
    return TrainResult(best[0], best[1], len(history), history, str(ckpt), sha256_file(ckpt), seg, clips,
                       time.time() - t0, strategy)
