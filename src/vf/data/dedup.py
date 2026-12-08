"""Exact (PCM SHA-256) and near-duplicate detection.

Near duplicates use a Haitsma-Kalker style binary fingerprint: 33 log-spaced bands, one 32-bit
sub-fingerprint per frame from the sign of the time/frequency energy-difference. Two clips are near
duplicates when the bit error rate (BER) at the best alignment is below a threshold. Haitsma & Kalker
(ISMIR 2002) used 0.35 for music; our default is the same and MUST be calibrated on hand-labelled
pairs from your data (record the result in reports/protocol.md). Candidate pairs come from exact
sub-fingerprint hits (inverted index), so the search is not all-pairs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FingerprintCfg:
    sample_rate: int = 16000
    n_fft: int = 2048
    hop: int = 256
    f_lo: float = 300.0
    f_hi: float = 3000.0
    n_bands: int = 33
    ber_threshold: float = 0.35
    min_hits: int = 3
    min_overlap_frames: int = 64
    max_bucket: int = 50  # ignore sub-fingerprint values shared by too many clips (uninformative)
    knn: int = 5
    max_shift: int = 64   # frames scanned either side when verifying kNN candidates (~1 s at hop 256)


def _band_log_energy(x: np.ndarray, cfg: FingerprintCfg) -> np.ndarray:
    if len(x) < cfg.n_fft + cfg.hop:
        x = np.pad(x, (0, cfg.n_fft + cfg.hop - len(x)))
    n = 1 + (len(x) - cfg.n_fft) // cfg.hop
    idx = np.arange(cfg.n_fft)[None, :] + cfg.hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(cfg.n_fft), axis=1)) ** 2
    freqs = np.fft.rfftfreq(cfg.n_fft, 1 / cfg.sample_rate)
    edges = np.geomspace(cfg.f_lo, cfg.f_hi, cfg.n_bands + 1)
    band = np.stack([spec[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for lo, hi in zip(edges[:-1], edges[1:])], 1)
    return np.log(band + 1e-10)


def descriptor(x: np.ndarray, cfg: FingerprintCfg = FingerprintCfg()) -> np.ndarray:
    """Level-invariant 66-d clip descriptor (mean / std of band log-energies minus the clip mean)."""
    e = _band_log_energy(x, cfg)
    e = e - e.mean()
    return np.concatenate([e.mean(0), e.std(0)]).astype(np.float32)


def fingerprint(x: np.ndarray, cfg: FingerprintCfg = FingerprintCfg()) -> np.ndarray:
    """uint32 sub-fingerprint per frame."""
    e = _band_log_energy(x, cfg)
    d = (e[1:, :-1] - e[1:, 1:]) - (e[:-1, :-1] - e[:-1, 1:])  # [frames-1, 32]
    bits = (d > 0).astype(np.uint32)
    weights = (1 << np.arange(32, dtype=np.uint64)).astype(np.uint64)
    return (bits.astype(np.uint64) @ weights).astype(np.uint32)


def _popcount32(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32)
    a = a - ((a >> 1) & 0x55555555)
    a = (a & 0x33333333) + ((a >> 2) & 0x33333333)
    a = (a + (a >> 4)) & 0x0F0F0F0F
    return ((a * 0x01010101) & 0xFFFFFFFF) >> 24


def ber_at_offset(fa: np.ndarray, fb: np.ndarray, offset: int) -> tuple[float, int]:
    """BER when frame i of a aligns with frame i - offset of b."""
    a0, b0 = max(0, offset), max(0, -offset)
    n = min(len(fa) - a0, len(fb) - b0)
    if n <= 0:
        return 1.0, 0
    diff = np.bitwise_xor(fa[a0 : a0 + n], fb[b0 : b0 + n])
    return float(_popcount32(diff).sum() / (32 * n)), n


def best_ber(fa: np.ndarray, fb: np.ndarray, offsets: list[int], cfg: FingerprintCfg) -> float:
    best = 1.0
    for off in offsets:
        b, n = ber_at_offset(fa, fb, off)
        if n >= min(cfg.min_overlap_frames, len(fa), len(fb)):
            best = min(best, b)
    return best


def near_duplicate_pairs(prints: dict[str, np.ndarray], cfg: FingerprintCfg = FingerprintCfg(),
                         descriptors: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    index: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for aid, fp in prints.items():
        for i, v in enumerate(fp.tolist()):
            index[v].append((aid, i))
    hits: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    for entries in index.values():
        if len(entries) < 2 or len(entries) > 4 * cfg.max_bucket or len({a for a, _ in entries}) > cfg.max_bucket:
            continue
        for i in range(len(entries)):
            a, ia = entries[i]
            for j in range(i + 1, len(entries)):
                b, ib = entries[j]
                if a == b:
                    continue
                key, off = ((a, b), ia - ib) if a < b else ((b, a), ib - ia)
                hits[key][off] += 1
    cands: dict[tuple[str, str], list[int]] = {
        k: [o for o, _ in offs.most_common(3)] for k, offs in hits.items() if sum(offs.values()) >= cfg.min_hits}
    if descriptors is not None and len(descriptors) > 1:
        from sklearn.neighbors import NearestNeighbors

        ids = sorted(descriptors)
        X = np.stack([descriptors[i] for i in ids])
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        nn = NearestNeighbors(n_neighbors=min(cfg.knn + 1, len(ids))).fit(X)
        scan = list(range(-cfg.max_shift, cfg.max_shift + 1))
        for i, row in enumerate(nn.kneighbors(X, return_distance=False)):
            for j in row[1:]:
                key = (ids[i], ids[j]) if ids[i] < ids[j] else (ids[j], ids[i])
                cands.setdefault(key, scan)
    rows = []
    for (a, b), cand in cands.items():
        ber = best_ber(prints[a], prints[b], cand, cfg)
        if ber < cfg.ber_threshold:
            rows.append({"audio_id_a": a, "audio_id_b": b, "ber": ber, "offset_frames": cand[0]})
    return pd.DataFrame(rows, columns=["audio_id_a", "audio_id_b", "ber", "offset_frames"])


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.p[self.find(a)] = self.find(b)


def duplicate_clusters(df: pd.DataFrame, near_pairs: pd.DataFrame | None = None) -> pd.Series:
    """cluster id per audio_id; singletons get their own id. Exact hash duplicates are always merged."""
    uf = _UF()
    for aid in df["audio_id"]:
        uf.find(aid)
    for _, grp in df.groupby("sha256_pcm"):
        ids = grp["audio_id"].tolist()
        for other in ids[1:]:
            uf.union(ids[0], other)
    if near_pairs is not None:
        for a, b in near_pairs[["audio_id_a", "audio_id_b"]].itertuples(index=False):
            uf.union(a, b)
    return pd.Series({aid: uf.find(aid) for aid in df["audio_id"]}, name="dup_cluster")


def exact_duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("sha256_pcm")["audio_id"].agg(list)
    g = g[g.map(len) > 1]
    return pd.DataFrame({"sha256_pcm": g.index, "audio_ids": g.values})
