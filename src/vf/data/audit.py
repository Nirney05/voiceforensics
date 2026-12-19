"""Class-symmetry audit (rule 3) and shortcut probe.

Compares genuine vs synthetic distributions of nuisance properties the label should NOT be predictable
from: duration, loudness, bandwidth, silence (incl. leading/trailing, cf. Mueller et al. 2021, "Speech is
Silver, Silence is Golden"), original sample rate and codec history. A gap above threshold is flagged for
investigation. The shortcut probe trains a logistic regression on these nuisance features only, with
speaker-grouped CV: an EER far below 50% means a model can win without looking at speech.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from vf.audio.augment import Augmenter
from vf.audio.pipeline import Preprocessor
from vf.config import AudioCfg
from vf.data.leakage import Finding

NUMERIC = ["duration_s", "rms_dbfs", "processed_rms_dbfs", "bandwidth_hz", "silence_ratio",
           "leading_silence_s", "trailing_silence_s", "clipping_ratio", "dc_offset"]
CATEGORICAL = ["original_sample_rate", "codec"]


@dataclass(frozen=True)
class AuditThresholds:
    smd: float = 0.2      # |standardised mean difference| (Cohen's d "small" = 0.2)
    ks: float = 0.15
    tvd: float = 0.1      # total variation distance for categoricals
    probe_eer: float = 0.35  # probe EER below this => shortcut warning


def clip_stats(df: pd.DataFrame, audio_root: str | Path, cfg: AudioCfg) -> pd.DataFrame:
    pre = Preprocessor(cfg)
    rows = []
    root = Path(audio_root)
    for r in df.itertuples(index=False):
        p = pre(str(root / r.file_path))
        q = dict(p.meta.get("model_quality", p.meta["quality"]))  # describe what the model sees
        q.pop("bucket", None)
        rows.append({"audio_id": r.audio_id, "label": int(r.label), "speaker_id": r.speaker_id,
                     "generator_family": r.generator_family, "original_sample_rate": p.meta["original_sample_rate"],
                     "codec": getattr(r, "codec", "unknown"), **q})
    return pd.DataFrame(rows)


def smd(a: np.ndarray, b: np.ndarray) -> float:
    s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else 0.0
    return float((np.mean(b) - np.mean(a)) / s) if s > 1e-12 else 0.0


def symmetry_report(stats: pd.DataFrame, th: AuditThresholds = AuditThresholds()) -> dict[str, Any]:
    g, s = stats[stats["label"] == 0], stats[stats["label"] == 1]
    rows, findings = [], []
    for col in NUMERIC:
        if col not in stats:
            continue
        a, b = g[col].to_numpy(float), s[col].to_numpy(float)
        d = smd(a, b)
        ks = float(ks_2samp(a, b).statistic) if len(a) and len(b) else 0.0
        flag = abs(d) > th.smd or ks > th.ks
        rows.append({"feature": col, "genuine_mean": float(np.mean(a)), "synthetic_mean": float(np.mean(b)),
                     "genuine_median": float(np.median(a)), "synthetic_median": float(np.median(b)),
                     "smd": d, "ks": ks, "flag": flag})
        if flag:
            findings.append(Finding("class_symmetry", "warning", f"{col}: SMD={d:+.2f}, KS={ks:.2f}"))
    for col in CATEGORICAL:
        if col not in stats:
            continue
        pa = g[col].astype(str).value_counts(normalize=True)
        pb = s[col].astype(str).value_counts(normalize=True)
        keys = pa.index.union(pb.index)
        tvd = 0.5 * float(np.abs(pa.reindex(keys, fill_value=0) - pb.reindex(keys, fill_value=0)).sum())
        flag = tvd > th.tvd
        rows.append({"feature": col, "tvd": tvd, "flag": flag})
        if flag:
            findings.append(Finding("class_symmetry", "warning", f"{col}: TVD={tvd:.2f}"))
    return {"rows": rows, "findings": [f.__dict__ for f in findings], "n_genuine": len(g), "n_synthetic": len(s),
            "thresholds": th.__dict__}


def shortcut_probe(stats: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from vf.eval.metrics import eer

    cols = [c for c in ["duration_s", "leading_silence_s", "trailing_silence_s", "silence_ratio", "rms_dbfs",
                        "bandwidth_hz"] if c in stats]
    X, y = stats[cols].to_numpy(float), stats["label"].to_numpy(int)
    groups = stats["speaker_id"].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    scores = np.zeros(len(y))
    folds = min(n_splits, n_groups)
    if folds < 2:
        return {"features": cols, "eer": float("nan"), "note": "not enough speaker groups"}
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)).fit(X[tr], y[tr])
        scores[te] = clf.decision_function(X[te])
    e, _ = eer(scores, y)
    return {"features": cols, "eer": float(e), "folds": folds}


def augmentation_symmetry(waves: list[np.ndarray], labels: list[int], aug: Augmenter, seed: int = 0) -> dict[str, Any]:
    """Run the augmenter over both classes and compare op application rates."""
    rng = np.random.default_rng(seed)
    counts: dict[int, dict[str, int]] = {0: {}, 1: {}}
    n = {0: 0, 1: 0}
    for x, lab in zip(waves, labels):
        _, ops = aug(x, rng)
        n[lab] += 1
        for o in ops:
            counts[lab][o["op"]] = counts[lab].get(o["op"], 0) + 1
    ops_all = sorted(set(counts[0]) | set(counts[1]))
    rates = {op: {"genuine": counts[0].get(op, 0) / max(n[0], 1), "synthetic": counts[1].get(op, 0) / max(n[1], 1)}
             for op in ops_all}
    return {"n": n, "rates": rates}


def run_audit(stats: pd.DataFrame, out_dir: str | Path, name: str,
              th: AuditThresholds = AuditThresholds()) -> tuple[dict[str, Any], list[Finding]]:
    rep = symmetry_report(stats, th)
    probe = shortcut_probe(stats)
    rep["shortcut_probe"] = probe
    findings = [Finding(**f) for f in rep["findings"]]
    if np.isfinite(probe["eer"]) and probe["eer"] < th.probe_eer:
        findings.append(Finding("shortcut_probe", "warning",
                                f"nuisance-only probe EER={probe['eer']:.3f} < {th.probe_eer}: label is predictable "
                                "without speech content; investigate before training"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rep, indent=2, default=float))
    lines = [f"# Class-symmetry audit: {name}", "",
             f"Genuine n={rep['n_genuine']}, synthetic n={rep['n_synthetic']}. Thresholds: {th.__dict__}", "",
             "| feature | genuine | synthetic | SMD | KS / TVD | flag |", "|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        if "smd" in r:
            lines.append(f"| {r['feature']} | {r['genuine_median']:.3g} | {r['synthetic_median']:.3g} | "
                         f"{r['smd']:+.2f} | {r['ks']:.2f} | {'**yes**' if r['flag'] else 'no'} |")
        else:
            lines.append(f"| {r['feature']} | - | - | - | {r['tvd']:.2f} | {'**yes**' if r['flag'] else 'no'} |")
    lines += ["", f"Shortcut probe (LR on {', '.join(probe['features'])}; speaker-grouped CV): "
              f"EER = {probe['eer']:.3f} (measured). Chance is 0.5.", "",
              "Medians shown. Flags are prompts to investigate, not automatic failures."]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    return rep, findings
