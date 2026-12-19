"""On-disk feature cache keyed by a hash of (feature config, audio config, preprocessing version).

Layout: <root>/<name>/<key>/<audio_id>__<sha12>.npz holding `feats` [n_segments, dims, frames] and segment
offsets. The PCM hash in the file name means two corpora that reuse an audio_id can never collide.
Augmented copies (`build_view_caches`) live in their own folders, keyed by the augmentation settings and copy number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from vf.config import config_hash


class FeatureCache:
    def __init__(self, root: str | Path, name: str, key_material: dict[str, Any], shas: dict[str, str] | None = None):
        self.name = name
        self.shas: dict[str, str] = dict(shas or {})
        self.key = config_hash(key_material)
        self.dir = Path(root) / name / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = self.dir / "meta.json"
        if not meta.exists():
            meta.write_text(json.dumps({"name": name, "key": self.key, "material": key_material}, indent=2,
                                       sort_keys=True, default=str))

    def register(self, shas: dict[str, str]) -> None:
        self.shas.update(shas)

    def path(self, audio_id: str) -> Path:
        safe = audio_id.replace("/", "_")
        sha = self.shas.get(audio_id)
        return self.dir / (f"{safe}__{sha[:12]}.npz" if sha else f"{safe}.npz")

    def has(self, audio_id: str) -> bool:
        return self.path(audio_id).exists()

    def put(self, audio_id: str, feats: np.ndarray, starts: np.ndarray, pads: np.ndarray) -> None:
        tmp = self.path(audio_id).with_suffix(".tmp.npz")
        np.savez(tmp, feats=feats.astype(np.float16 if feats.dtype == np.float16 else np.float32),
                 starts=starts, pads=pads)
        tmp.replace(self.path(audio_id))

    def get(self, audio_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(self.path(audio_id)) as z:
            return z["feats"].astype(np.float32), z["starts"], z["pads"]
