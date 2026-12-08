"""Manifest schema (Part D) as Parquet, plus a validator that fails loudly on anything missing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

# Column -> pandas dtype. Order is the Part D order.
MANIFEST_COLUMNS: dict[str, str] = {
    "audio_id": "string",
    "file_path": "string",            # relative to paths.audio_root
    "label": "int8",                  # 0 genuine, 1 synthetic
    "dataset": "string",
    "speaker_id": "string",
    "generator_id": "string",         # "bonafide" for label 0
    "generator_family": "string",     # "bonafide" for label 0
    "language": "string",
    "duration": "float64",            # seconds, measured by decoding
    "sample_rate": "int32",           # original, measured by decoding
    "attack_type": "string",          # none | tts | vc | tts_vc | replay | unknown
    "split": "string",
    "fold": "string",
    "sha256_pcm": "string",           # SHA-256 of decoded int16 PCM
    "preprocessing_version": "string",
    "license_id": "string",
}
ATTACK_TYPES = {"none", "tts", "vc", "tts_vc", "replay", "unknown"}
CORE_ATTACK_TYPES = {"tts", "vc", "tts_vc"}  # replay is a labelled extension, never pooled into core scores
SPLITS = {"train", "val", "test", "external", "unused", "unassigned"}
PROTECTED_SPLITS = {"test", "external"}
_SHA = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class ValidationReport:
    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            raise ManifestError("Manifest validation failed:\n  - " + "\n  - ".join(self.errors))


class ManifestError(ValueError):
    pass


def load_license_ids(path: str | Path) -> set[str]:
    with open(path) as fh:
        data = yaml.safe_load(fh)
    return {e["license_id"] for e in data.get("entries", [])}


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with Part D dtypes (extra columns are kept as-is)."""
    out = df.copy()
    for col, dt in MANIFEST_COLUMNS.items():
        if col in out.columns:
            out[col] = out[col].astype(dt)
    ordered = list(MANIFEST_COLUMNS) + [c for c in out.columns if c not in MANIFEST_COLUMNS]
    return out[[c for c in ordered if c in out.columns]]


def validate_manifest(df: pd.DataFrame, license_ids: set[str] | None = None,
                      require_assigned: bool = False) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        return ValidationReport([f"missing required columns: {missing}"], [])
    extra = [c for c in df.columns if c not in MANIFEST_COLUMNS]
    if extra:
        warnings.append(f"extra columns kept: {extra}")
    for col in MANIFEST_COLUMNS:
        n_null = int(df[col].isna().sum())
        if col != "fold" and n_null:
            errors.append(f"{col}: {n_null} null values")
        if MANIFEST_COLUMNS[col] == "string":
            n_empty = int((df[col].astype("string").str.len() == 0).sum())
            if n_empty and col not in {"fold"}:
                errors.append(f"{col}: {n_empty} empty strings")
    if errors:
        return ValidationReport(errors, warnings)

    dup = df["audio_id"][df["audio_id"].duplicated()].unique().tolist()
    if dup:
        errors.append(f"duplicate audio_id ({len(dup)}), e.g. {dup[:3]}")
    bad_label = ~df["label"].isin([0, 1])
    if bad_label.any():
        errors.append(f"label must be 0/1; {int(bad_label.sum())} bad rows")
    bad_attack = ~df["attack_type"].isin(ATTACK_TYPES)
    if bad_attack.any():
        errors.append(f"attack_type not in {sorted(ATTACK_TYPES)}: {sorted(df.loc[bad_attack, 'attack_type'].unique())}")
    genuine = df["label"] == 0
    if (genuine & (df["attack_type"] != "none")).any():
        errors.append("genuine rows must have attack_type 'none'")
    if ((~genuine) & (df["attack_type"] == "none")).any():
        errors.append("synthetic rows cannot have attack_type 'none'")
    if (genuine & ((df["generator_id"] != "bonafide") | (df["generator_family"] != "bonafide"))).any():
        errors.append("genuine rows must have generator_id == generator_family == 'bonafide'")
    if ((~genuine) & (df["generator_id"] == "bonafide")).any():
        errors.append("synthetic rows cannot have generator_id 'bonafide'")
    if (df["duration"] <= 0).any():
        errors.append(f"non-positive duration in {int((df['duration'] <= 0).sum())} rows")
    if (df["sample_rate"] < 8000).any():
        errors.append("sample_rate below 8 kHz present")
    bad_split = ~df["split"].isin(SPLITS)
    if bad_split.any():
        errors.append(f"split not in {sorted(SPLITS)}: {sorted(df.loc[bad_split, 'split'].unique())}")
    if require_assigned and (df["split"] == "unassigned").any():
        errors.append("split manifest contains 'unassigned' rows")
    bad_sha = ~df["sha256_pcm"].astype(str).str.match(_SHA)
    if bad_sha.any():
        errors.append(f"sha256_pcm malformed in {int(bad_sha.sum())} rows (run integrity scan)")
    if license_ids is not None:
        unknown = sorted(set(df["license_id"].unique()) - license_ids)
        if unknown:
            errors.append(f"license_id not in license log: {unknown}")
    if "replay" in set(df["attack_type"]) and df["attack_type"].isin(CORE_ATTACK_TYPES).any():
        warnings.append("replay mixed with TTS/VC: report replay separately (rubric cat. 1)")
    return ValidationReport(errors, warnings)


def read_manifest(path: str | Path) -> pd.DataFrame:
    return coerce(pd.read_parquet(path))


def write_manifest(df: pd.DataFrame, path: str | Path, license_ids: set[str] | None = None,
                   require_assigned: bool = False) -> None:
    df = coerce(df)
    validate_manifest(df, license_ids, require_assigned).raise_if_failed()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
