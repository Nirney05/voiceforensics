"""Cost profiling: parameters, FLOPs estimate, peak memory, latency per 4 s segment (CPU and GPU)."""

from __future__ import annotations

import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from vf.models.registry import count_params


def _peak_rss_mb() -> float | None:
    """Peak resident memory of this process, or None where the `resource` module does not exist (Windows)."""
    if sys.platform == "win32":
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def flops(model: nn.Module, *inputs: torch.Tensor) -> int | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(*inputs)
        return int(fc.get_total_flops())
    except Exception:  # noqa: BLE001 - some ops are not covered; report as unknown rather than guess
        return None


def latency_ms(fn: Callable[[], Any], warmup: int = 3, runs: int = 20, cuda: bool = False) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": statistics.median(times), "p90_ms": sorted(times)[int(0.9 * (len(times) - 1))]}


def profile(model: nn.Module, make_inputs: Callable[[str], tuple[torch.Tensor, ...]], runs: int = 20) -> dict[str, Any]:
    """`make_inputs(device)` builds a batch-of-1 input for one 4 s segment."""
    out: dict[str, Any] = {"params": count_params(model), "trainable_params": count_params(model, True)}
    model = model.eval()
    cpu_in = make_inputs("cpu")
    out["flops"] = flops(model, *cpu_in)
    rss0 = _peak_rss_mb()
    with torch.no_grad():
        out["cpu"] = latency_ms(lambda: model(*cpu_in), runs=runs)
    rss1 = _peak_rss_mb()
    out["cpu"]["peak_rss_delta_mb_approx"] = None if rss0 is None or rss1 is None else rss1 - rss0
    if torch.cuda.is_available():
        m = model.to("cuda")
        gin = make_inputs("cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            out["gpu"] = latency_ms(lambda: m(*gin), runs=runs, cuda=True)
        out["gpu"]["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        model.to("cpu")
    else:
        out["gpu"] = None
    return out
