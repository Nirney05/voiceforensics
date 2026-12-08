"""Decode every file once: duration, sample rate, channels, PCM hash; corrupt files are reported, not dropped silently."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from vf.audio.io import AudioDecodeError, pcm_sha256, probe, read_pcm16


def scan_file(path: str) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "error": "", "duration": float("nan"), "sample_rate": 0,
                           "channels": 0, "sha256_pcm": "", "codec": ""}
    try:
        info = probe(path)
        pcm, sr = read_pcm16(path)
        out.update(ok=True, duration=pcm.shape[0] / sr, sample_rate=sr, channels=pcm.shape[1],
                   sha256_pcm=pcm_sha256(pcm), codec=f"{info.format}/{info.subtype}")
        if pcm.shape[0] == 0:
            out.update(ok=False, error="empty")
    except (AudioDecodeError, RuntimeError, OSError, ValueError) as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def scan(df: pd.DataFrame, audio_root: str | Path, workers: int = 1) -> pd.DataFrame:
    root = Path(audio_root)
    paths = [str(root / p) if not Path(p).is_absolute() else p for p in df["file_path"]]
    if workers > 1 and len(paths) > 64:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(scan_file, paths, chunksize=32))
    else:
        results = [scan_file(p) for p in paths]
    res = pd.DataFrame(results)
    res.insert(0, "audio_id", df["audio_id"].values)
    return res


def apply_scan(df: pd.DataFrame, res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill manifest fields from the scan; return (good rows, corrupt report)."""
    m = df.drop(columns=[c for c in ("duration", "sample_rate", "sha256_pcm") if c in df.columns]).merge(
        res[["audio_id", "ok", "error", "duration", "sample_rate", "channels", "sha256_pcm", "codec"]],
        on="audio_id", how="left", validate="one_to_one")
    bad = m[~m["ok"].fillna(False).astype(bool)][["audio_id", "file_path", "error"]]
    good = m[m["ok"].fillna(False).astype(bool)].drop(columns=["ok", "error"])
    return good.reset_index(drop=True), bad.reset_index(drop=True)
