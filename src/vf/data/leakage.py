"""Leakage checks (Part C weeks 1-2, task 9). Each returns findings; `run_all` fails on any error."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str  # error | warning
    message: str


def _pairs() -> list[tuple[str, str]]:
    return [("train", "val"), ("train", "test"), ("val", "test"), ("train", "external"), ("val", "external")]


def speaker_overlap(df: pd.DataFrame) -> list[Finding]:
    out = []
    known = df[~df["speaker_id"].isin(["unknown", ""])]
    for a, b in _pairs():
        sa = set(known.loc[known["split"] == a, "speaker_id"])
        sb = set(known.loc[known["split"] == b, "speaker_id"])
        both = sa & sb
        if both:
            out.append(Finding("speaker_overlap", "error", f"{a}/{b} share {len(both)} speakers, e.g. {sorted(both)[:3]}"))
    n_unknown = int((df["speaker_id"] == "unknown").sum())
    if n_unknown:
        out.append(Finding("speaker_overlap", "warning", f"{n_unknown} rows with unknown speaker: overlap unverifiable"))
    return out


def generator_holdout(df: pd.DataFrame, held_out: list[str]) -> list[Finding]:
    if not held_out:
        return []
    seen = df[(df["label"] == 1) & df["split"].isin(["train", "val"])]
    bad = seen[seen["generator_family"].isin(held_out)]
    if len(bad):
        return [Finding("generator_holdout", "error",
                        f"{len(bad)} held-out-family rows in train/val: {sorted(bad['generator_family'].unique())}")]
    gens_tr = set(seen["generator_id"])
    test_ho = df[(df["label"] == 1) & (df["split"] == "test") & df["generator_family"].isin(held_out)]
    shared = gens_tr & set(test_ho["generator_id"])
    if shared:
        return [Finding("generator_holdout", "error", f"generator ids shared across fold boundary: {sorted(shared)}")]
    return []


def hash_overlap(df: pd.DataFrame) -> list[Finding]:
    out = []
    for a, b in _pairs():
        ha = set(df.loc[df["split"] == a, "sha256_pcm"])
        hb = set(df.loc[df["split"] == b, "sha256_pcm"])
        both = ha & hb
        if both:
            out.append(Finding("hash_overlap", "error", f"{a}/{b} share {len(both)} identical PCM hashes"))
    return out


def near_dup_overlap(df: pd.DataFrame, clusters: pd.Series) -> list[Finding]:
    m = df[["audio_id", "split"]].copy()
    m["cluster"] = m["audio_id"].map(clusters)
    m = m[~m["split"].isin(["unused"])]
    spans = m.groupby("cluster")["split"].nunique()
    bad = spans[spans > 1]
    if len(bad):
        return [Finding("near_dup_overlap", "error", f"{len(bad)} duplicate clusters span multiple splits")]
    return []


def run_all(df: pd.DataFrame, held_out: list[str] | None = None, clusters: pd.Series | None = None,
            audit_findings: list[Finding] | None = None) -> list[Finding]:
    f = speaker_overlap(df) + generator_holdout(df, held_out or []) + hash_overlap(df)
    if clusters is not None:
        f += near_dup_overlap(df, clusters)
    f += audit_findings or []
    return f


def errors(findings: list[Finding]) -> list[Finding]:
    return [x for x in findings if x.severity == "error"]
