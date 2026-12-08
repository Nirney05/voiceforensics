"""Tables, figures, error analysis and branch-complementarity analysis for the report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vf.eval import metrics  # noqa: E402
from vf.eval.abstention import coverage_risk  # noqa: E402
from vf.eval.stats import fmt, seed_summary  # noqa: E402

MEASURED_NOTE = "All numbers measured by `vf` on the named split; mean ± std [95% t-CI] over seeds."


def _cell(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, (float, np.floating)) and float(v).is_integer() and abs(float(v)) >= 1:
        return f"{int(v):,}"
    if isinstance(v, (int, np.integer)) and abs(int(v)) >= 1000:
        return f"{int(v):,}"
    return str(v)


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in r) + " |")
    return "\n".join(lines)


def seed_table(rows: list[dict[str, Any]], keys: Sequence[str], pct: Sequence[str] = ("eer",),
               extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """rows: one per (model, seed) with metric values -> one row per model with mean ± std [CI] (clipped to
    [0, 1]; every metric here is a rate or a probability). `extra` (indexed by model) adds e.g. cost columns."""
    df = pd.DataFrame(rows)
    out = []
    for model, part in df.groupby("model", sort=False):
        rec: dict[str, Any] = {"model": model, "seeds": len(part)}
        for k in keys:
            if k in part:
                vals = part[k].dropna().to_numpy(float)
                rec[k] = fmt(seed_summary(vals, bounds=(0.0, 1.0)), pct=k in pct) if len(vals) else "n/a"
        if extra is not None and model in extra.index:
            rec.update(extra.loc[model].to_dict())
        out.append(rec)
    return pd.DataFrame(out)


def error_analysis(scores: pd.DataFrame, threshold: float, k: int = 10) -> dict[str, pd.DataFrame]:
    """Worst false accepts (synthetic scored most genuine) and false rejects (genuine scored most synthetic)."""
    cols = [c for c in ["audio_id", "generator_id", "generator_family", "duration", "p", "logit", "speaker_id"]
            if c in scores]
    fa = scores[(scores["label"] == 1) & (scores["p"] < threshold)].nsmallest(k, "p")[cols]
    fr = scores[(scores["label"] == 0) & (scores["p"] >= threshold)].nlargest(k, "p")[cols]
    return {"false_accepts": fa, "false_rejects": fr}


def complementarity(a: pd.DataFrame, b: pd.DataFrame, thr_a: float, thr_b: float) -> dict[str, Any]:
    """Do two branches fail on the same clips? a, b: clip scores with audio_id, label, p."""
    m = a.merge(b, on=["audio_id", "label"], suffixes=("_a", "_b"))
    err_a = (m["p_a"] >= thr_a).astype(int) != m["label"]
    err_b = (m["p_b"] >= thr_b).astype(int) != m["label"]
    both = int((err_a & err_b).sum())
    union = int((err_a | err_b).sum())
    out: dict[str, Any] = {"n": len(m), "errors_a": int(err_a.sum()), "errors_b": int(err_b.sum()), "errors_both": both,
           "jaccard_error_overlap": both / union if union else 0.0,
           "score_correlation_spearman": float(m[["p_a", "p_b"]].corr(method="spearman").iloc[0, 1])}
    if "generator_id_a" in m:
        g = []
        gen = m[m["label"] == 0]
        for gid, part in m[m["label"] == 1].groupby("generator_id_a"):
            both_df = pd.concat([gen, part])
            g.append({"generator_id": gid, "eer_a": metrics.eer(both_df["p_a"], both_df["label"])[0],
                      "eer_b": metrics.eer(both_df["p_b"], both_df["label"])[0]})
        out["per_generator"] = g
    return out


def plot_reliability(probs: np.ndarray, labels: np.ndarray, path: str | Path, title: str, n_bins: int = 15) -> None:
    r = metrics.reliability(probs, labels, n_bins)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
    c = np.array(r["confidence"])
    f = np.array(r["frequency"])
    ok = np.isfinite(c)
    ax.plot(c[ok], f[ok], "o-", color="#2a6f97")
    ax.set_xlabel("predicted P(synthetic)")
    ax.set_ylabel("observed fraction synthetic")
    ax.set_title(f"{title}\nECE={metrics.ece(probs, labels, n_bins):.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_coverage_risk(curves: dict[str, tuple[np.ndarray, np.ndarray]], threshold: float, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for name, (p, y) in curves.items():
        cr = coverage_risk(p, y, threshold)
        ax.plot(cr["coverage"], cr["risk"], label=f"{name} (AURC {cr['aurc']:.3f})")
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_eer_vs(xs: Sequence[float], series: Mapping[str, Sequence[float]], xlabel: str, path: str | Path,
                invert_x: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for name, ys in series.items():
        ax.plot(xs, np.asarray(ys) * 100, "o-", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("EER (%)")
    if invert_x:
        ax.invert_xaxis()
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def eer_by_duration(scores: pd.DataFrame, bins: Sequence[float] = (0, 2, 4, 6, 10, 1e9)) -> pd.DataFrame:
    s = scores.assign(dbin=pd.cut(scores["duration"], list(bins)))
    rows = []
    for b, part in s.groupby("dbin", observed=True):
        if part["label"].nunique() == 2:
            rows.append({"duration_bin": str(b), "n": len(part), "eer": metrics.eer(part["p"], part["label"])[0]})
    return pd.DataFrame(rows)
