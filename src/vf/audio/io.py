"""Audio I/O with SoundFile (ffmpeg fallback for formats libsndfile cannot decode)."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioDecodeError(RuntimeError):
    pass


@dataclass(frozen=True)
class AudioInfo:
    sample_rate: int
    channels: int
    frames: int
    format: str
    subtype: str

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate if self.sample_rate else 0.0


def _ffmpeg_decode(src: bytes | str | Path) -> tuple[np.ndarray, int]:
    """Decode anything ffmpeg understands to int16 at the native rate."""
    if shutil.which("ffmpeg") is None:
        raise AudioDecodeError("ffmpeg not available for fallback decoding")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels",
         "-of", "csv=p=0", "-i", "pipe:0" if isinstance(src, bytes) else str(src)],
        input=src if isinstance(src, bytes) else None, capture_output=True, timeout=60)
    try:
        sr_s, ch_s = probe.stdout.decode().strip().split(",")[:2]
        sr, ch = int(sr_s), int(ch_s)
    except ValueError as e:
        raise AudioDecodeError(f"ffprobe failed: {probe.stderr.decode()[:200]}") from e
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0" if isinstance(src, bytes) else str(src), "-f", "s16le",
         "-acodec", "pcm_s16le", "pipe:1"],
        input=src if isinstance(src, bytes) else None, capture_output=True, timeout=300)
    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError(f"ffmpeg decode failed: {proc.stderr.decode()[:200]}")
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).reshape(-1, ch)
    return pcm, sr


def probe(path: str | Path) -> AudioInfo:
    try:
        i = sf.info(str(path))
        return AudioInfo(i.samplerate, i.channels, i.frames, i.format, i.subtype)
    except (RuntimeError, sf.LibsndfileError):
        pcm, sr = _ffmpeg_decode(path)
        return AudioInfo(sr, pcm.shape[1], pcm.shape[0], Path(path).suffix.lstrip(".").upper(), "ffmpeg")


def read_pcm16(src: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Decode to int16 [frames, channels]. Used for hashing and integrity checks."""
    try:
        with sf.SoundFile(io.BytesIO(src) if isinstance(src, bytes) else str(src)) as f:
            sr, is_float = f.samplerate, f.subtype in {"FLOAT", "DOUBLE"}
            data = f.read(dtype="float64" if is_float else "int16", always_2d=True)
        if data.size == 0:
            raise AudioDecodeError("decoded zero samples")
    except (RuntimeError, sf.LibsndfileError, TypeError, ValueError):
        # SoundFile can fail to allocate PCM for FLAC streams with no frame count in the header.
        pcm, sr = _ffmpeg_decode(src)
        if pcm.size == 0:
            raise AudioDecodeError("decoded zero samples") from None
        return pcm, sr
    if is_float:  # SoundFile does not scale float samples to int16: [-1, 1] would become silence
        if not np.isfinite(data).all():
            raise AudioDecodeError("invalid (non-finite) samples")
        data = np.clip(np.rint(data * 32768.0), -32768, 32767).astype(np.int16)
    return data, int(sr)


def load(src: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Decode to float32 in [-1, 1], shape [frames, channels] (channels kept; see resample.to_mono)."""
    pcm, sr = read_pcm16(src)
    return (pcm.astype(np.float32) / 32768.0), sr


def pcm_sha256(pcm: np.ndarray) -> str:
    """SHA-256 of the decoded PCM (little-endian int16, interleaved). Container/codec independent."""
    return hashlib.sha256(np.ascontiguousarray(pcm.astype("<i2")).tobytes()).hexdigest()


def write(path: str | Path, x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype=subtype)


def make_read_only(path: str | Path) -> None:
    """Originals are stored read-only so no pipeline step can overwrite them in place."""
    mode = os.stat(path).st_mode
    os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
