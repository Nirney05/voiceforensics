// One-hue ramp for spectrograms, quiet to loud. scripts/render_sample_spectrogram.py uses the same stops.
const STOPS = [[13, 12, 10], [58, 47, 14], [138, 109, 18], [243, 198, 35], [255, 246, 214]];

export const spectrumMap = Array.from({ length: 256 }, (_, index) => {
  const at = (index / 255) * (STOPS.length - 1);
  const low = Math.min(Math.floor(at), STOPS.length - 2);
  return [...STOPS[low].map((value, channel) => (value + (STOPS[low + 1][channel] - value) * (at - low)) / 255), 1];
});
