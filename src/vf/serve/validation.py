"""Serve-path decoding with an explicit format, a bounded PCM output, and timeouts."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np

from vf.serve.settings import Settings


class UploadError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def sniff(data: bytes) -> str | None:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:3] == b"ID3" or (
        len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
    ):
        return "mp3"
    return None


@dataclass(frozen=True)
class AudioMeta:
    format: str
    duration_s: float
    sample_rate: int
    channels: int
    size_bytes: int


def _decode_command(exe: str, options: list[str], data: bytes, timeout: float) -> bytes:
    try:
        result = subprocess.run([exe, "-v", "error", "-max_alloc", str(64 * 1024**2), *options],
                                input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                check=True, timeout=timeout)
    except FileNotFoundError:
        raise UploadError(503, "Audio decoding is temporarily unavailable.") from None
    except (subprocess.SubprocessError, OSError):
        raise UploadError(422, "The recording could not be decoded within the audio limits.") from None
    return result.stdout


def decode_upload(data: bytes, settings: Settings) -> tuple[AudioMeta, np.ndarray]:
    if not data:
        raise UploadError(400, "The upload is empty.")
    if len(data) > settings.max_upload_mb * 1024**2:
        raise UploadError(413, f"File exceeds {settings.max_upload_mb:g} MB.")
    fmt = sniff(data)
    if fmt is None:
        raise UploadError(415, "Only WAV, MP3 and FLAC recordings are accepted.")
    source = ["-protocol_whitelist", "pipe", "-f", fmt, "-i", "pipe:0"]
    info = _decode_command("ffprobe", [*source, "-select_streams", "a:0", "-show_entries",
                                    "stream=sample_rate,channels", "-of", "json"], data, 4)
    try:
        stream = json.loads(info)["streams"][0]
        sr, channels = int(stream["sample_rate"]), int(stream["channels"])
    except (ValueError, IndexError, KeyError, TypeError):
        raise UploadError(422, "The recording has no readable audio stream.") from None
    if not (4000 <= sr <= 192000 and 1 <= channels <= 8):
        raise UploadError(422, "Use 1 to 8 audio channels at 4 to 192 kHz.")
    limit = min(int(sr * settings.max_duration_s), settings.max_decoded_samples // channels)
    pcm = _decode_command("ffmpeg", ["-nostdin", "-threads", "1", *source, "-map", "0:a:0", "-vn", "-sn", "-dn",
                                    "-af", f"atrim=end_sample={limit + 1}", "-t", f"{(limit + 2) / sr:.8f}",
                                    "-fs", str(2 * channels * (limit + 1) + 65536),
                                    "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"], data, 15)
    if not pcm or len(pcm) % (2 * channels):
        raise UploadError(422, "The recording has no complete decoded audio frames.")
    frames = len(pcm) // (2 * channels)
    if frames > limit:
        raise UploadError(422, "The recording exceeds the duration or decoded sample limit.")
    dur = frames / sr
    if dur < settings.min_duration_s:
        raise UploadError(422, f"Audio is shorter than {settings.min_duration_s:g} seconds.")
    wave = np.frombuffer(pcm, dtype="<i2").reshape(frames, channels).astype(np.float32) / 32768.0
    return AudioMeta(fmt, dur, sr, channels, len(data)), wave
