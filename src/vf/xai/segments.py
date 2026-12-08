"""Segment timeline with correlated-score handling.

Overlapping windows share samples, so their scores are correlated. On a fine time grid we report:
  * max_p      : the maximum calibrated P(synthetic) over windows covering each instant
  * smooth_p   : the mean over covering windows, then Gaussian-smoothed
  * consistent : True where ALL covering windows fall on the same side of the threshold
and the number of effectively independent windows (non-overlapping count), never the raw window count.
"""

from __future__ import annotations

import warnings
from math import ceil
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from vf.audio.segment import Segment


def timeline(window_p: np.ndarray, segments: list[Segment], duration_s: float, threshold: float,
             frame_s: float = 0.1, smooth_sigma_s: float = 0.5, segment_s: float = 4.0) -> dict[str, Any]:
    n = max(1, int(ceil(duration_s / frame_s)))
    starts = np.arange(n) * frame_s
    t = (starts + np.minimum(starts + frame_s, duration_s)) / 2
    cover = np.zeros((len(segments), n), dtype=bool)
    for i, s in enumerate(segments):
        cover[i] = (t >= s.start_s) & (t < max(s.end_s, s.start_s + frame_s))
    p = np.asarray(window_p, float)[:, None]
    n_cov = cover.sum(0)
    masked = np.where(cover, p, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames covered by no window -> NaN, handled below
        max_p = np.max(np.where(cover, p, -np.inf), axis=0, initial=-np.inf)
        mean_p = np.nanmean(masked, axis=0)
        above = np.where(cover, p > threshold, True).all(0) & (n_cov > 0)
        below = np.where(cover, p <= threshold, True).all(0) & (n_cov > 0)
    mean_p = np.where(n_cov > 0, mean_p, np.nan)
    filled = np.where(np.isnan(mean_p), np.nanmean(mean_p) if np.isfinite(mean_p).any() else 0.5, mean_p)
    smooth = gaussian_filter1d(filled, smooth_sigma_s / frame_s, mode="nearest")
    regions = []
    state, start = None, 0.0
    lab = np.where(above, "synthetic", np.where(below, "genuine", "mixed"))
    for i, s in enumerate(lab):
        if s != state:
            if state in {"synthetic", "genuine"}:
                regions.append({"start_s": start, "end_s": i * frame_s, "consistent": state})
            state, start = s, i * frame_s
    if state in {"synthetic", "genuine"}:
        regions.append({"start_s": start, "end_s": duration_s, "consistent": state})
    return {"frame_s": frame_s, "t": t.tolist(),
            "max_p": [float(v) if np.isfinite(v) else None for v in max_p],
            "smooth_p": smooth.tolist(), "n_covering": n_cov.tolist(), "consistent": lab.tolist(),
            "regions": regions, "threshold": threshold,
            "n_windows": len(segments), "n_effective_windows": max(1, int(ceil(duration_s / segment_s))),
            "windows": [{"index": s.index, "start_s": s.start_s, "end_s": s.end_s, "p": float(pp)}
                        for s, pp in zip(segments, np.asarray(window_p, float))]}
