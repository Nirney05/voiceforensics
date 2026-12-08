"""End-to-end demo: three sample clips (clear genuine, clear synthetic, ambiguous) through the running API.

Picks the clips from the locked toy test scores of the primary model, so the demo shows the three states the
UI must handle. Usage: python scripts/demo_e2e.py --api http://localhost:8000
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def pick_clips() -> dict[str, Path]:
    files = sorted(glob.glob(str(ROOT / "reports/locked/outputs/lfcc_lcnn_s1_test_clean.scores.parquet")))
    if not files:
        sys.exit("run `make reproduce-toy` (or `make demo-models`) first")
    s = pd.read_parquet(files[0]).sort_values("p")
    man = pd.read_parquet(ROOT / "data/splits/speaker/default.parquet").set_index("audio_id")
    thr = json.loads((ROOT / "runs/EXP-001/lfcc_lcnn/seed1/run.json").read_text())["val_threshold_p"]
    amb = s.iloc[(s["p"] - thr).abs().argsort().iloc[0]]
    picks = {"clear_genuine": s[s["label"] == 0].iloc[0], "clear_synthetic": s[s["label"] == 1].iloc[-1], "ambiguous": amb}
    return {k: ROOT / "data/raw/toy" / man.loc[v["audio_id"], "file_path"] for k, v in picks.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.api, timeout=60)
    print("health:", c.get("/health").json())
    for tag, path in pick_clips().items():
        x, sr = sf.read(path)
        buf = io.BytesIO()
        sf.write(buf, x, sr, format="WAV")
        up = c.post("/audio/upload", files={"file": (f"{tag}.wav", buf.getvalue(), "audio/wav")},
                    data={"consent": "true", "retention_hours": "1"})
        up.raise_for_status()
        job = c.post("/analysis/run", json={"audio_id": up.json()["audio_id"]}).json()
        while (r := c.get(f"/analysis/{job['id']}").json())["status"] in {"queued", "running"}:
            time.sleep(0.3)
        seg = c.get(f"/analysis/{job['id']}/segments").json()
        rob = c.post("/robustness/test", json={"audio_id": up.json()["audio_id"], "transform": "mp3", "param": "32kbps"}).json()
        while (rr := c.get(f"/robustness/{rob['id']}").json())["status"] in {"queued", "running"}:
            time.sleep(0.3)
        models = ", ".join(f"{m['model_name']}={m['score']:.2f}/{m['assessment']}" for m in r["model_assessments"])
        print(f"{tag:16s} -> {r['assessment']:17s} P(synth)={r['calibrated_score']:.3f}  [{models}]  "
              f"windows={seg['n_windows']} regions={len(seg['regions'])}  mp3@32k: "
              f"{rr['before']['score']:.2f} -> {rr['after']['score']:.2f}")
        c.delete(f"/audio/{up.json()['audio_id']}")
    print("disclaimer:", r["disclaimer"])


if __name__ == "__main__":
    main()
