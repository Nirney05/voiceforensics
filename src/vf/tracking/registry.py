"""Experiment registry (Part D). JSONL is always written; MLflow is mirrored when configured.

Each run records: architecture, dataset version, split manifest hash, preprocessing version,
hyperparameters, seed, duration, validation metrics, checkpoint path + hash, code commit, hardware.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vf.utils.repro import code_commit, hardware_info


class RunRecord(BaseModel):
    exp_id: str
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = ""
    architecture: str
    dataset_version: str
    split_name: str
    split_manifest_hash: str
    preprocessing_version: str
    config_hash: str
    hyperparameters: dict[str, Any]
    seed: int
    duration_s: float
    val_metrics: dict[str, Any]
    checkpoint_path: str = ""
    checkpoint_sha256: str = ""
    code_commit: str = Field(default_factory=code_commit)
    hardware: dict[str, str] = Field(default_factory=hardware_info)
    timestamp: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    status: str = "completed"
    notes: str = ""


class ExperimentRegistry:
    def __init__(self, path: str | Path, backend: str = "jsonl", mlflow_uri: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.backend, self.mlflow_uri = backend, mlflow_uri

    def log(self, rec: RunRecord) -> RunRecord:
        with open(self.path, "a") as fh:
            fh.write(rec.model_dump_json() + "\n")
        if self.backend == "mlflow":
            self._mlflow(rec)
        return rec

    def _mlflow(self, rec: RunRecord) -> None:
        import mlflow  # optional dependency

        if self.mlflow_uri:
            mlflow.set_tracking_uri(self.mlflow_uri)
        mlflow.set_experiment(rec.exp_id)
        with mlflow.start_run(run_name=f"{rec.name}-s{rec.seed}"):
            mlflow.log_params({**{f"hp.{k}": v for k, v in rec.hyperparameters.items()}, "seed": rec.seed,
                               "split_hash": rec.split_manifest_hash, "pp": rec.preprocessing_version,
                               "commit": rec.code_commit})
            mlflow.log_metrics({k: float(v) for k, v in rec.val_metrics.items() if isinstance(v, (int, float))})

    def runs(self, exp_id: str | None = None) -> list[RunRecord]:
        if not self.path.exists():
            return []
        recs = [RunRecord(**json.loads(line)) for line in self.path.read_text().splitlines() if line.strip()]
        return [r for r in recs if exp_id is None or r.exp_id == exp_id]
