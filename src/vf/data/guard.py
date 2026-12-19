"""Test-set lock (rule 1). Protected splits cannot feed training or selection, and every evaluation access
is logged; a second evaluation of the same checkpoint on the same split is refused unless forced."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

import pandas as pd

from vf.data.manifest import PROTECTED_SPLITS

Purpose = Literal["train", "select", "calibrate", "evaluate"]


class LockedSplitError(PermissionError):
    pass


def assert_not_protected(split: str, purpose: str) -> None:
    if split in PROTECTED_SPLITS:
        raise LockedSplitError(f"split {split!r} is protected; it cannot be used to {purpose} (rule 1)")


class TestGuard:
    def __init__(self, log_dir: str | Path, unlocked: bool | None = None):
        self.log_path = Path(log_dir) / "access_log.jsonl"
        self.unlocked = unlocked if unlocked is not None else os.environ.get("VF_LOCKED_EVAL") == "1"

    def _history(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines() if line.strip()]

    def select(self, df: pd.DataFrame, split: str, purpose: Purpose, *, model_id: str = "",
               checkpoint_sha: str = "", split_hash: str = "", allow_repeat: bool = False, reason: str = "") -> pd.DataFrame:
        if split not in PROTECTED_SPLITS:
            return df[df["split"] == split]
        if purpose != "evaluate":
            assert_not_protected(split, purpose)
        if not self.unlocked:
            raise LockedSplitError(f"split {split!r} is locked; run the locked evaluation (VF_LOCKED_EVAL=1)")
        prior = [h for h in self._history()
                 if h["checkpoint_sha"] == checkpoint_sha and h["split_hash"] == split_hash and h["split"] == split]
        if prior and not allow_repeat:
            raise LockedSplitError(f"{model_id} already evaluated on {split} at {prior[0]['time']}; "
                                   "re-running needs allow_repeat=True and a logged reason")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": split, "model_id": model_id,
                                 "checkpoint_sha": checkpoint_sha, "split_hash": split_hash,
                                 "repeat": bool(prior), "reason": reason}) + "\n")
        return df[df["split"] == split]
