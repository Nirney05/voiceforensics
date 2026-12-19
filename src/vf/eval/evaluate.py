"""Score a trained run on a split (optionally transformed) and compute every reported metric.

Thresholds and calibration always come from the run's validation artefacts. Protected splits go through
the TestGuard, which logs access and refuses silent re-runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vf.config import resolve
from vf.data.datasets import WaveStore
from vf.data.guard import TestGuard
from vf.data.manifest import CORE_ATTACK_TYPES
from vf.data.splits import load_split
from vf.eval import metrics
from vf.eval.abstention import coverage_risk, operating_point
from vf.eval.robustness import Transform
from vf.eval.stats import bootstrap_ci
from vf.inference import Scorer


def safe_filename(name: str) -> str:
    """Replace characters that Windows rejects in file names, such as the '>' in `resample_chain:11025->44100`."""
    return re.sub(r'[<>:"/\\|?*]', "_", name)


def stratified_subset(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Fixed subset of about n clips that keeps each generator's share (genuine clips count as one group).

    Every group keeps at least one clip. Rows are sorted first, so the choice does not depend on file order."""
    if n <= 0:
        raise ValueError("subset size must be positive")
    if n >= len(df):
        return df
    ordered = df.sort_values("audio_id")
    parts = [g.sample(n=max(1, round(n * len(g) / len(df))), random_state=seed)
             for _, g in ordered.groupby("generator_id", sort=True)]
    return pd.concat(parts).sort_values("audio_id")


def score_df(scorer: Scorer, df: pd.DataFrame, store: WaveStore, transform: Transform | None = None) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        x = store.get(r.audio_id)
        if transform is not None:
            x = transform(x, scorer.cfg.audio.sample_rate, r.audio_id)
        out = scorer.score_wave(x, r.audio_id)
        rows.append({"audio_id": r.audio_id, "label": int(r.label), "speaker_id": r.speaker_id,
                     "generator_id": r.generator_id, "generator_family": r.generator_family,
                     "attack_type": r.attack_type, "duration": float(r.duration), "logit": out["logit"], "p": out["p"],
                     "decision": out["decision"], "n_segments": len(out["segments"])})
    return pd.DataFrame(rows)


def metric_block(scores: pd.DataFrame, scorer: Scorer, n_boot: int = 1000, seed: int = 0,
                 cluster_by_speaker: bool = True) -> dict[str, Any]:
    y, p = scores["label"].to_numpy(), scores["p"].to_numpy()
    if len(np.unique(y)) < 2:
        return {"n": len(y), "note": "single class: EER undefined"}
    out = metrics.summary(scores["logit"].to_numpy(), y, None, p, scorer.cfg.eval.ece_bins)
    out.update({f"{k}_at_val_threshold": v for k, v in metrics.prf(p, y, scorer.art.val_threshold_p).items()})
    groups = scores["speaker_id"].to_numpy() if cluster_by_speaker and scores["speaker_id"].nunique() > 5 else None
    out["eer_ci"] = bootstrap_ci(lambda s, t: metrics.eer(s, t)[0], p, y, n_boot, scorer.cfg.eval.ci_level, seed, groups)
    out["abstention"] = operating_point(p, y, scorer.three_state)
    out["aurc"] = coverage_risk(p, y, scorer.art.val_threshold_p)["aurc"]
    return out


def per_generator(scores: pd.DataFrame) -> pd.DataFrame:
    """EER of each generator against ALL genuine clips of the set (pooled averages hide failures)."""
    gen = scores[scores["label"] == 0]
    rows = []
    for g, part in scores[scores["label"] == 1].groupby("generator_id"):
        both = pd.concat([gen, part])
        rows.append({"generator_id": g, "family": part["generator_family"].iloc[0], "n": len(part),
                     "eer": metrics.eer(both["p"].to_numpy(), both["label"].to_numpy())[0]})
    return pd.DataFrame(rows)


def slices(scores: pd.DataFrame, held_out: list[str]) -> dict[str, pd.DataFrame]:
    core = scores[(scores["label"] == 0) | scores["attack_type"].isin(CORE_ATTACK_TYPES | {"unknown"})]
    out = {"all_core": core}
    if held_out:
        gen = core[core["label"] == 0]
        out["unseen_families"] = pd.concat([gen, core[(core["label"] == 1) & core["generator_family"].isin(held_out)]])
        out["seen_families"] = pd.concat([gen, core[(core["label"] == 1) & ~core["generator_family"].isin(held_out)]])
    if (scores["attack_type"] == "replay").any():
        out["replay_extension"] = scores[(scores["label"] == 0) | (scores["attack_type"] == "replay")]
    return out


def evaluate_run(run_dir: str | Path, split_name: str, target: str, transform: Transform | None = None,
                 n_boot: int = 1000, allow_repeat: bool = False, reason: str = "", out_dir: str | Path | None = None,
                 store: WaveStore | None = None, device: str = "cpu", subset: int | None = None,
                 subset_seed: int = 0) -> dict[str, Any]:
    scorer = Scorer(run_dir, device=device)
    cfg = scorer.cfg
    df, meta = load_split(resolve(cfg.paths.splits_dir), split_name)
    guard = TestGuard(resolve(cfg.paths.locked_dir))
    subset_key = f"|subset={subset}:{subset_seed}" if subset else ""
    part = guard.select(df, target, "evaluate", model_id=f"{scorer.art.name}/seed{scorer.art.seed}",
                        checkpoint_sha=scorer.art.checkpoint_sha256 + (f"|{transform.key}" if transform else "") + subset_key,
                        split_hash=meta.split_hash, allow_repeat=allow_repeat, reason=reason)
    if subset:
        part = stratified_subset(part, subset, subset_seed)
    store = store or WaveStore(part, resolve(cfg.paths.audio_root), cfg.audio, resolve("cache/waves"))
    store.add(part)
    scores = score_df(scorer, part, store, transform)
    res: dict[str, Any] = {"run": str(run_dir), "split": split_name, "target": target, "split_hash": meta.split_hash,
                           "transform": transform.key if transform else "clean", "threshold_source": "validation",
                           "n_clips": len(part), "subset": {"size": subset, "seed": subset_seed} if subset else None,
                           "slices": {}}
    for k, s in slices(scores, meta.held_out_families).items():
        res["slices"][k] = metric_block(s, scorer, n_boot)
    res["per_generator"] = per_generator(scores).to_dict("records") if scores["label"].nunique() == 2 else []
    if out_dir:
        o = Path(out_dir)
        o.mkdir(parents=True, exist_ok=True)
        tag = safe_filename(f"{scorer.art.name}_s{scorer.art.seed}_{target}_{res['transform']}"
                            + (f"_sub{subset}-{subset_seed}" if subset else ""))
        scores.to_parquet(o / f"{tag}.scores.parquet")
        (o / f"{tag}.json").write_text(json.dumps(res, indent=2, default=float))
    res["_scores"] = scores
    return res
