"""Draw the home page picture from the bundled recording: web/public/sample.flac -> sample.webp."""

from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

PUBLIC = Path(__file__).resolve().parents[1] / "web/public"
STOPS = np.array([[13, 12, 10], [58, 47, 14], [138, 109, 18], [243, 198, 35], [255, 246, 214]])  # web/lib/spectrum.ts
N_FFT, COLUMNS, MAX_HZ, RANGE_DB = 1024, 1600, 5000, 62

for clip in sorted(PUBLIC.glob("sample.flac")):
    x, rate = sf.read(clip)
    padded = np.pad(x, N_FFT // 2)
    starts = np.linspace(0, len(x) - 1, COLUMNS).astype(int)
    frames = np.stack([padded[s : s + N_FFT] for s in starts]) * np.hanning(N_FFT)
    power = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)[:, : MAX_HZ * N_FFT // rate]
    level = np.clip((power - power.max() + RANGE_DB) / RANGE_DB, 0, 1).T[::-1]
    at = np.linspace(0, 1, len(STOPS))
    rgb = np.stack([np.interp(level, at, STOPS[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).resize((COLUMNS, 480), Image.Resampling.BICUBIC).save(clip.with_suffix(".webp"), quality=82)
