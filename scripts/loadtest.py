"""Small concurrent-upload load test against a running API (Part C weeks 13-14, engineering)."""

from __future__ import annotations

import argparse
import asyncio
import io
import statistics
import time

import httpx
import numpy as np
import soundfile as sf


def clip(seed: int, dur: float = 6.0) -> bytes:
    from vf.toy import Speaker, render

    rng = np.random.default_rng(seed)
    x = render(Speaker("lt", 150, 1.0), int(dur * 5), rng)
    buf = io.BytesIO()
    sf.write(buf, 0.3 * x / np.abs(x).max(), 16000, format="WAV")
    return buf.getvalue()


async def one(c: httpx.AsyncClient, i: int) -> tuple[float, str]:
    t0 = time.perf_counter()
    up = await c.post("/audio/upload", files={"file": (f"{i}.wav", clip(i))}, data={"consent": "true", "retention_hours": "0"})
    up.raise_for_status()
    job = (await c.post("/analysis/run", json={"audio_id": up.json()["audio_id"], "explain": False})).json()
    while (r := (await c.get(f"/analysis/{job['id']}")).json())["status"] in {"queued", "running"}:
        await asyncio.sleep(0.2)
    return time.perf_counter() - t0, r["status"]


async def main(api: str, conc: int, n: int) -> None:
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(base_url=api, timeout=300) as c:
        async def guarded(i: int) -> tuple[float, str]:
            async with sem:
                return await one(c, i)
        t0 = time.perf_counter()
        res = await asyncio.gather(*(guarded(i) for i in range(n)))
    lat = [r[0] for r in res]
    ok = sum(r[1] == "done" for r in res)
    print(f"{ok}/{n} done in {time.perf_counter() - t0:.1f}s; end-to-end latency median {statistics.median(lat):.2f}s, "
          f"max {max(lat):.2f}s (measured, concurrency {conc})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=32)
    a = ap.parse_args()
    asyncio.run(main(a.api, a.concurrency, a.requests))
