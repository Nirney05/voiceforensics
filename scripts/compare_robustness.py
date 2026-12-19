"""Compare trained runs on the same clips, with WavLM run once per clip for all of them.

Dev split under the robustness suite (the locked test set is never opened):
  python scripts/compare_robustness.py --out reports/v3/robust_dev.csv --clips 2000 RUN_DIR [RUN_DIR ...]
Dev holds the same attacks as training, so this compares models; it does not estimate real-world error.

A separate dataset, clean audio, every clip. Locked: needs VF_LOCKED_EVAL=1 and logs each run's access. Never use the
result to choose a model or threshold:
  python scripts/compare_robustness.py --external configs/data/in_the_wild.yaml --out reports/v3/in_the_wild.csv RUN_DIR ...
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from vf.audio.segment import segment_signal
from vf.config import load_config, resolve
from vf.data.datasets import WaveStore
from vf.data.guard import TestGuard
from vf.data.splits import load_split
from vf.eval.evaluate import stratified_subset
from vf.eval.metrics import eer
from vf.eval.robustness import Transform, default_suite
from vf.eval.stats import bootstrap_ci
from vf.inference import Scorer


class Clips(Dataset):
    def __init__(self, ids: list[str], store: WaveStore, transform: Transform, scorer: Scorer):
        self.ids, self.store, self.transform, self.scorer = ids, store, transform, scorer

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        audio = self.scorer.cfg.audio
        segs, _ = segment_signal(self.transform(self.store.get(self.ids[i]), audio.sample_rate, self.ids[i]), audio)
        return segs, np.stack([self.scorer.ext(s) for s in segs])  # type: ignore[misc]


@torch.no_grad()
def clip_logits(scorers: list[Scorer], clips: Clips, device: str, workers: int) -> np.ndarray:
    """[runs, clips]: mean window logit, as Scorer.score_wave computes it."""
    from vf.models.wavlm import pooled_layer_embeddings

    encoder = scorers[0].encoder
    out: list[list[float]] = [[] for _ in scorers]
    for items in DataLoader(clips, batch_size=16, num_workers=workers, collate_fn=list):
        segs = torch.from_numpy(np.concatenate([s for s, _ in items])).to(device)
        feats = torch.from_numpy(np.concatenate([f for _, f in items])).to(device)
        ssl = torch.cat([pooled_layer_embeddings(encoder, b) for b in segs.split(32)]).half().float()
        ends = np.cumsum([len(s) for s, _ in items])[:-1]
        for row, sc in zip(out, scorers):
            z = sc.model(feats, ssl) if sc.art.kind == "features+ssl" else sc.model(ssl)
            d = (z[:, 1] - z[:, 0]).float().cpu().numpy()
            row += [float(part.mean()) for part in np.split(d, ends)]
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips", type=int, default=2000)
    ap.add_argument("--conditions", nargs="*", default=None, help="for example reverb:rt60=0.6s")
    ap.add_argument("--external", default=None, help="data config of a separate dataset, scored once on clean audio")
    ap.add_argument("--reason", default="", help="why an external evaluation is repeated (logged)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorers = [Scorer(r, device=device) for r in a.runs]
    first = scorers[0].art
    same: list[Any] = [first.split_hash, first.preprocessing_version, first.ssl_checkpoint]
    for sc in scorers:
        if [sc.art.split_hash, sc.art.preprocessing_version, sc.art.ssl_checkpoint] != same or \
                sc.art.kind not in {"features+ssl", "ssl"}:
            raise SystemExit(f"{sc.run_dir} cannot be compared: different split, preprocessing or model kind")
    cfg = scorers[0].cfg
    if scorers[0].ext is None:
        raise SystemExit("List a Fusion run first: it defines the spectral features.")
    guard = TestGuard(resolve(cfg.paths.locked_dir))
    paths = cfg.paths
    if a.external:
        ext = load_config(a.external)
        paths, a.conditions = ext.paths, ["clean:-"]
        if ext.audio != cfg.audio:
            raise SystemExit("The dataset config must prepare audio exactly as the trained models expect.")
        df, meta = load_split(resolve(paths.splits_dir), "external/external")
        for sc in scorers:
            dev = guard.select(df, "external", "evaluate", model_id=f"{sc.art.name}/seed{sc.art.seed}",
                               checkpoint_sha=sc.art.checkpoint_sha256, split_hash=meta.split_hash,
                               allow_repeat=bool(a.reason), reason=a.reason or "external comparison of frozen runs")
    else:
        df, _ = load_split(resolve(paths.splits_dir), first.split_name)
        dev = stratified_subset(guard.select(df, "val", "evaluate"), a.clips)
    store = WaveStore(dev, resolve(paths.audio_root), cfg.audio, resolve("cache/waves"))
    y, speakers = dev["label"].to_numpy(), dev["speaker_id"].to_numpy()
    rows, scores = [], dev[["audio_id", "label", "speaker_id"]].copy()
    for t in default_suite():
        if a.conditions and t.key not in a.conditions:
            continue
        z = clip_logits(scorers, Clips(list(dev["audio_id"]), store, t, scorers[0]), device, a.workers)
        for sc, row in zip(scorers, z):
            p = sc.temp(row)
            rows.append({"model": sc.art.name, "seed": sc.art.seed, "condition": t.key, "n": len(dev),
                         "eer": eer(row, y)[0],
                         "genuine_called_synthetic": float(np.mean(p[y == 0] >= sc.three_state.t_high)),
                         "synthetic_called_genuine": float(np.mean(p[y == 1] <= sc.three_state.t_low))})
            if a.external:
                scores[f"{sc.art.name}_s{sc.art.seed}"] = row
                ci = bootstrap_ci(lambda s_, y_: eer(s_, y_)[0], row, y, 200, 0.95, 0, speakers)
                rows[-1] |= {"eer_ci_lo": ci["ci_lo"], "eer_ci_hi": ci["ci_hi"]}
        print(t.key, " ".join(f"{r['model']}/{r['seed']}={100 * r['eer']:.2f}" for r in rows[-len(scorers):]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    if a.external:
        kept = resolve(paths.locked_dir) / "outputs" / f"{a.out.stem}.scores.parquet"  # not in git
        kept.parent.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(kept)


if __name__ == "__main__":
    main()
