"""Attribution for feature-input models (LCNN / CNN on [dims, frames]) and model-agnostic occlusion.

* Integrated Gradients (Sundararajan et al. 2017) with a stated baseline; two baselines are supported
  ("zeros" in normalised feature space and "mean" = the training-set mean feature map, or "blur").
  Completeness delta (sum(attr) - (f(x) - f(x'))) is returned so convergence can be checked.
* Grad-CAM (Selvaraju et al. 2017) on the model's `gradcam_layer`.
* Occlusion over time and over frequency bands on the feature map, and over time on the waveform
  through any score function (works for every model, used by the API).
Sanity checks: randomised-weights test (Adebayo et al. 2018) and deletion curves.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from torch import nn


def _target(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    z = model(x)
    return z[:, 1] - z[:, 0]  # synthetic-vs-genuine logit


def baseline_for(x: torch.Tensor, kind: str, mean_map: torch.Tensor | None = None) -> torch.Tensor:
    if kind == "zeros":
        return torch.zeros_like(x)
    if kind == "mean":
        if mean_map is None:
            raise ValueError("mean baseline needs the training mean feature map")
        return mean_map.expand_as(x).clone()
    if kind == "blur":
        return torch.from_numpy(gaussian_filter(x.detach().cpu().numpy(), sigma=(0, 3, 8))).to(x)
    raise ValueError(kind)


def integrated_gradients(model: nn.Module, x: torch.Tensor, baseline: torch.Tensor, steps: int = 32) -> dict[str, Any]:
    """x, baseline: [1, dims, frames]. Riemann (trapezoid) approximation of the path integral."""
    model.eval()
    alphas = torch.linspace(0, 1, steps + 1, device=x.device).view(-1, 1, 1)
    path = baseline + alphas * (x - baseline)
    path.requires_grad_(True)
    out = _target(model, path)
    grads = torch.autograd.grad(out.sum(), path)[0]
    avg = (grads[:-1] + grads[1:]).mean(0, keepdim=True) / 2
    attr = ((x - baseline) * avg).detach()
    with torch.no_grad():
        fx, fb = _target(model, x).item(), _target(model, baseline).item()
    return {"attr": attr[0].cpu().numpy(), "delta": float(attr.sum().item() - (fx - fb)), "f_x": fx, "f_baseline": fb}


def grad_cam(model: nn.Module, x: torch.Tensor, layer: nn.Module | None = None) -> np.ndarray:
    """Returns a [dims, frames] map (upsampled, ReLU, max-normalised)."""
    layer = layer or model.gradcam_layer  # type: ignore[assignment]
    store: dict[str, torch.Tensor] = {}

    def hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
        o.retain_grad()
        store["a"] = o

    h = layer.register_forward_hook(hook)  # type: ignore[union-attr]
    try:
        model.eval()
        x = x.clone().requires_grad_(True)
        _target(model, x).sum().backward()
    finally:
        h.remove()
    a = store["a"]
    w = a.grad.mean(dim=(2, 3), keepdim=True)  # type: ignore[union-attr]
    cam_t = torch.relu((w * a).sum(1, keepdim=True))  # [1, 1, h, w] in the model's (time, freq) or (freq, time) layout
    cam = cam_t.detach()[0, 0].cpu().numpy()
    dims, frames = x.shape[1], x.shape[2]
    if getattr(model, "gradcam_time_first", type(model).__name__ == "LCNN"):
        cam = cam.T  # LCNN feeds [B, 1, frames, dims]
    from scipy.ndimage import zoom

    cam = zoom(cam, (dims / cam.shape[0], frames / cam.shape[1]), order=1)
    return cam / (cam.max() + 1e-12)


@torch.no_grad()
def occlusion_feature(model: nn.Module, x: torch.Tensor, axis: str, width: int, stride: int | None = None,
                      fill: float | None = None) -> np.ndarray:
    """Drop in synthetic logit when a time span (axis='time') or band (axis='freq') is replaced."""
    model.eval()
    stride = stride or width
    base = _target(model, x).item()
    dims, frames = x.shape[1], x.shape[2]
    n = frames if axis == "time" else dims
    heat = np.zeros(n)
    count = np.zeros(n)
    fill_v = float(x.mean()) if fill is None else fill
    for s in range(0, n, stride):
        e = min(n, s + width)
        xo = x.clone()
        if axis == "time":
            xo[:, :, s:e] = fill_v
        else:
            xo[:, s:e, :] = fill_v
        heat[s:e] += base - _target(model, xo).item()
        count[s:e] += 1
    return heat / np.maximum(count, 1)


def occlusion_wave(score_fn: Callable[[np.ndarray], float], wave: np.ndarray, sr: int, width_s: float = 0.5,
                   stride_s: float = 0.25) -> dict[str, Any]:
    """Model-agnostic: silence a span of the waveform, record the change in clip P(synthetic)."""
    base = score_fn(wave)
    w, st = int(width_s * sr), int(stride_s * sr)
    starts = list(range(0, max(1, len(wave) - w + 1), st))
    drops = []
    for s in starts:
        y = wave.copy()
        y[s : s + w] = 0.0
        drops.append(base - score_fn(y))
    return {"base_p": base, "starts_s": [s / sr for s in starts], "width_s": width_s, "drop": drops}


def randomized_weights_test(model: nn.Module, x: torch.Tensor, attr_fn: Callable[[nn.Module, torch.Tensor], np.ndarray],
                            seed: int = 0) -> dict[str, float]:
    """Spearman correlation between attributions of the trained and a re-initialised model.
    A faithful method should give LOW correlation (the explanation depends on what was learned)."""
    a = attr_fn(model, x)
    rnd = copy.deepcopy(model)
    torch.manual_seed(seed)
    for m in rnd.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()  # type: ignore[operator]
    b = attr_fn(rnd, x)
    rho = spearmanr(np.abs(a).ravel(), np.abs(b).ravel()).statistic
    return {"spearman_trained_vs_random": float(rho)}


@torch.no_grad()
def deletion_curve(model: nn.Module, x: torch.Tensor, attr: np.ndarray, steps: int = 10, fill: float | None = None,
                   seed: int = 0) -> dict[str, Any]:
    """Remove the most-attributed cells first vs in random order; faithful attributions drop faster."""
    model.eval()
    fill_v = float(x.mean()) if fill is None else fill
    flat = attr.ravel()
    order = np.argsort(-flat)
    rnd = np.random.default_rng(seed).permutation(len(flat))

    def curve(idx_order: np.ndarray) -> list[float]:
        ys = []
        for k in range(steps + 1):
            xo = x.clone().reshape(-1)
            n = int(len(flat) * k / steps)
            xo[torch.as_tensor(idx_order[:n], dtype=torch.long)] = fill_v
            ys.append(float(_target(model, xo.reshape_as(x)).item()))
        return ys

    att, ran = curve(order), curve(rnd)
    fr = np.linspace(0, 1, steps + 1)
    return {"fraction": fr.tolist(), "attributed": att, "random": ran,
            "auc_attributed": float(np.trapezoid(att, fr)), "auc_random": float(np.trapezoid(ran, fr))}
