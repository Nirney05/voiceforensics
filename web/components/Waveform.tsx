"use client";

import { useEffect, useRef, useState } from "react";
import type { Region } from "@/lib/types";

/** WaveSurfer waveform + spectrogram with consistent-score regions overlaid. Uses the user's local file only. */
export function Waveform({ file, regions, onTime, seek }: {
  file: File;
  regions: Region[];
  onTime: (seconds: number) => void;
  seek: { seconds: number } | null;
}) {
  const wave = useRef<HTMLDivElement>(null);
  const spec = useRef<HTMLDivElement>(null);
  const ws = useRef<import("wavesurfer.js").default | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [loaded, setLoaded] = useState<{ file: File; regions: Region[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const ready = loaded?.file === file && loaded.regions === regions;

  useEffect(() => {
    let destroyed = false;
    (async () => {
      const WaveSurfer = (await import("wavesurfer.js")).default;
      const Spectrogram = (await import("wavesurfer.js/dist/plugins/spectrogram.esm.js")).default;
      const Regions = (await import("wavesurfer.js/dist/plugins/regions.esm.js")).default;
      if (destroyed || !wave.current || !spec.current) return;
      const w = WaveSurfer.create({ container: wave.current, height: 90, waveColor: "#6a9195", progressColor: "#5aced0" });
      ws.current = w;
      w.registerPlugin(Spectrogram.create({ container: spec.current, labels: true, height: 140, fftSamples: 512 }));
      const reg = w.registerPlugin(Regions.create());
      w.on("decode", () => {
        regions.forEach((r) =>
          reg.addRegion({
            start: r.start_s, end: r.end_s, drag: false, resize: false,
            color: r.consistent === "synthetic" ? "rgba(163,59,43,0.18)" : "rgba(31,122,90,0.15)",
          }),
        );
      });
      w.on("timeupdate", (seconds) => { setElapsed(seconds); onTime(seconds); });
      w.on("play", () => setPlaying(true));
      w.on("pause", () => setPlaying(false));
      w.on("finish", () => setPlaying(false));
      await w.loadBlob(file);
      if (!destroyed) {
        setError(null);
        setPlaying(false);
        setElapsed(0);
        onTime(0);
        setDuration(w.getDuration());
        setLoaded({ file, regions });
      }
    })().catch(() => {
      if (!destroyed) setError("This browser could not display the audio waveform. Segment scores are still available.");
    });
    return () => {
      destroyed = true;
      ws.current?.destroy();
      ws.current = null;
    };
  }, [file, regions, onTime]);

  useEffect(() => {
    if (ready && seek) ws.current?.setTime(seek.seconds);
  }, [ready, seek]);

  return (
    <div>
      <div ref={wave} aria-label="Audio waveform" />
      <div ref={spec} className="mt-2" aria-label="Audio spectrogram, frequency in hertz" />
      <p className="mt-2 text-xs text-slate-500">Spectrogram of the local recording. Brighter areas represent stronger relative energy.</p>
      {error && <p role="status" className="mt-2 text-sm text-slate-600">{error}</p>}
      <div className="no-print mt-3 flex flex-wrap items-center gap-3">
        <button type="button" disabled={!ready} onClick={() => {
          void ws.current?.playPause().catch(() => setError("Playback failed. Try playing the recording again."));
        }} className="secondary-action disabled:opacity-50">{playing ? "Pause" : "Play"}</button>
        <span className="font-mono text-xs text-slate-400">{elapsed.toFixed(2)} / {duration.toFixed(2)} s</span>
        <label className="flex items-center gap-2 text-xs">
          Seek <input type="range" min={0} max={duration} step={0.01} value={Math.min(elapsed, duration)} disabled={!ready}
            onChange={(event) => ws.current?.setTime(Number(event.target.value))} />
        </label>
        <label className="flex items-center gap-2 text-xs">
          Speed <select defaultValue="1" disabled={!ready} className="rounded border border-slate-300 px-1 py-1"
            onChange={(event) => ws.current?.setPlaybackRate(Number(event.target.value))}>
            <option value="0.75">0.75×</option><option value="1">1×</option><option value="1.25">1.25×</option><option value="1.5">1.5×</option>
          </select>
        </label>
        <label className="flex items-center gap-2 text-xs">
          Volume <input type="range" min={0} max={1} step={0.05} defaultValue={1} disabled={!ready}
            className="w-16" onChange={(event) => ws.current?.setVolume(Number(event.target.value))} />
        </label>
      </div>
    </div>
  );
}
