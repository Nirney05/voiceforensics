"""Split schemes (Part C, weeks 1-2, task 8).

(a) official   : protocol partitions (ASVspoof train/dev/eval -> train/val/test), for official results only
(b) speaker    : speaker-grouped train/val/test for internal experiments
(c) unseen-gen : one fold per held-out generator family set; held-out families never reach train/val
(d) external   : In-the-Wild / MLAAD / WaveFake, never used for selection

Groups are connected components over (speaker, duplicate cluster), so exact and near duplicates can
never straddle splits even when they carry different speaker labels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vf.data.dedup import _UF
from vf.data.manifest import write_manifest


@dataclass
class SplitMeta:
    scheme: str
    fold: str
    seed: int | None
    split_hash: str
    params: dict[str, Any] = field(default_factory=dict)
    held_out_families: list[str] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)


def split_hash(df: pd.DataFrame) -> str:
    rows = sorted(f"{a}|{s}|{f}" for a, s, f in df[["audio_id", "split", "fold"]].astype(str).itertuples(index=False))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def group_ids(df: pd.DataFrame, dup_cluster: pd.Series | None = None) -> pd.Series:
    """Group = connected component linking rows that share a speaker or a duplicate cluster."""
    uf = _UF()
    for aid, spk in df[["audio_id", "speaker_id"]].itertuples(index=False):
        if spk not in {"unknown", ""}:
            uf.union(f"a:{aid}", f"s:{spk}")
        else:
            uf.find(f"a:{aid}")
    if dup_cluster is not None:
        present = set(df["audio_id"])
        for aid, cl in dup_cluster.items():
            if aid in present:
                uf.union(f"a:{aid}", f"c:{cl}")
    return pd.Series([uf.find(f"a:{a}") for a in df["audio_id"]], index=df.index, name="group")


def _assign_groups(df: pd.DataFrame, groups: pd.Series, ratios: tuple[float, float, float], seed: int) -> pd.Series:
    """Greedy, deterministic: shuffle groups, give each to the split with the largest row deficit."""
    rng = np.random.default_rng(seed)
    sizes = groups.value_counts()
    order = sizes.index.to_numpy().copy()
    rng.shuffle(order)
    # place large groups first (stable within equal sizes thanks to the shuffle above)
    order = sorted(order, key=lambda g: -sizes[g])
    names = ["train", "val", "test"]
    target = np.array(ratios) / sum(ratios) * len(df)
    have = np.zeros(3)
    assign: dict[str, str] = {}
    for g in order:
        k = int(np.argmax(target - have))
        assign[g] = names[k]
        have[k] += sizes[g]
    return groups.map(assign)


def _counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    c = df.groupby(["split", "label"]).size()
    return {s: {str(lab): int(n) for lab, n in c[s].items()} for s in c.index.get_level_values(0).unique()}


def _check_both_classes(df: pd.DataFrame, splits: tuple[str, ...] = ("train", "val", "test")) -> None:
    for s in splits:
        labs = set(df.loc[df["split"] == s, "label"])
        if labs != {0, 1}:
            raise ValueError(f"split {s!r} lacks a class (has {labs}); change seed/ratios or add data")


def official(df: pd.DataFrame) -> tuple[pd.DataFrame, SplitMeta]:
    out = df.copy()
    if (out["split"] == "unassigned").any():
        raise ValueError("official scheme needs protocol partitions; this dataset has none")
    out["fold"] = "official"
    return out, SplitMeta("official", "official", None, split_hash(out), counts=_counts(out))


def speaker_grouped(df: pd.DataFrame, seed: int = 0, ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                    dup_cluster: pd.Series | None = None, fold: str = "default") -> tuple[pd.DataFrame, SplitMeta]:
    out = df.copy()
    g = group_ids(out, dup_cluster)
    out["split"] = _assign_groups(out, g, ratios, seed).values
    out["fold"] = fold
    _check_both_classes(out)
    return out, SplitMeta("speaker", fold, seed, split_hash(out), {"ratios": list(ratios)}, counts=_counts(out))


def unseen_generator(df: pd.DataFrame, held_out: list[str], seed: int = 0,
                     ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                     dup_cluster: pd.Series | None = None) -> tuple[pd.DataFrame, SplitMeta]:
    """Train/val: genuine + seen-family synthetic. Test: everything from test groups (seen and held-out
    families; evaluation slices them). Held-out synthetic in train/val groups -> 'unused'."""
    families = set(df.loc[df["label"] == 1, "generator_family"])
    unknown = set(held_out) - families
    if unknown:
        raise ValueError(f"held-out families not in data: {sorted(unknown)}")
    if families <= set(held_out):
        raise ValueError("cannot hold out every synthetic family")
    fold = "holdout-" + "+".join(sorted(held_out))
    out, _ = speaker_grouped(df, seed, ratios, dup_cluster, fold)
    ho = (out["label"] == 1) & out["generator_family"].isin(held_out)
    out.loc[ho & out["split"].isin(["train", "val"]), "split"] = "unused"
    _check_both_classes(out)
    if not (ho & (out["split"] == "test")).any():
        raise ValueError(f"fold {fold}: no held-out synthetic rows landed in test")
    meta = SplitMeta("unseen_gen", fold, seed, split_hash(out), {"ratios": list(ratios)}, sorted(held_out),
                     _counts(out))
    return out, meta


def external(df: pd.DataFrame) -> tuple[pd.DataFrame, SplitMeta]:
    out = df.copy()
    out["split"] = "external"
    out["fold"] = "external"
    return out, SplitMeta("external", "external", None, split_hash(out), counts=_counts(out))


def save_split(df: pd.DataFrame, meta: SplitMeta, splits_dir: str | Path, license_ids: set[str] | None = None) -> Path:
    d = Path(splits_dir) / meta.scheme
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{meta.fold}.parquet"
    write_manifest(df, path, license_ids, require_assigned=True)
    (d / f"{meta.fold}.json").write_text(json.dumps(asdict(meta), indent=2, sort_keys=True))
    return path


def load_split(splits_dir: str | Path, name: str) -> tuple[pd.DataFrame, SplitMeta]:
    """name = '<scheme>/<fold>'. Verifies the stored hash so a hand-edited split cannot slip through."""
    from vf.data.manifest import read_manifest

    scheme, fold = name.split("/", 1)
    d = Path(splits_dir) / scheme
    df = read_manifest(d / f"{fold}.parquet")
    meta = SplitMeta(**json.loads((d / f"{fold}.json").read_text()))
    h = split_hash(df)
    if h != meta.split_hash:
        raise ValueError(f"split {name}: hash mismatch (stored {meta.split_hash[:12]}, actual {h[:12]})")
    return df, meta
