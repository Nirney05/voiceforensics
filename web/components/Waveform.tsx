"use client";

import { useEffect, useRef, useState } from "react";
import { spectrumMap } from "@/lib/spectrum";
import type { Region } from "@/lib/types";
import { Icon } from "./icons";

const NONE: Region[] = [];

/** Player lanes for an audio display. Uses the user's local file only. `detailed` adds the spectrogram, speed and volume. */
export function Waveform({ file, regions = NONE, onTime, onDuration, seek = null, detailed = false }: {
  file: File;
  regions?: Region[];
  onTime?: (seconds: number) => void;
  onDuration?: (seconds: number) => void;
  seek?: { seconds: number } | null;
  detailed?: boolean;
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
      const Spectrogram = detailed ? (await import("wavesurfer.js/dist/plugins/spectrogram.esm.js")).default : null;
      const Regions = (await import("wavesurfer.js/dist/plugins/regions.esm.js")).default;
      if (destroyed || !wave.current) return;
      // Literal colours: the display is dark in both themes.
      const w = WaveSurfer.create({
        container: wave.current, height: detailed ? 104 : 88, waveColor: "#a09986", progressColor: "#f3c623",
        cursorColor: "#f3c623", cursorWidth: 2, normalize: true, sampleRate: 16000,
      });
      ws.current = w;
      if (Spectrogram && spec.current) {
        w.registerPlugin(Spectrogram.create({
          container: spec.current, labels: true, height: 190, fftSamples: 512, colorMap: spectrumMap,
          labelsBackground: "rgba(13,12,10,.72)", labelsColor: "#f2efe6", labelsHzColor: "#c5bfb0",
        }));
      }
      const reg = w.registerPlugin(Regions.create());
      w.on("decode", () => {
        regions.forEach((r) =>
          reg.addRegion({
            start: r.start_s, end: r.end_s, drag: false, resize: false,
            color: r.consistent === "synthetic" ? "rgba(232,98,63,.26)" : "rgba(91,159,214,.16)",
          }),
        );
      });
      w.on("timeupdate", (seconds) => { setElapsed(seconds); onTime?.(seconds); });
      w.on("play", () => setPlaying(true));
      w.on("pause", () => setPlaying(false));
      w.on("finish", () => setPlaying(false));
      await w.loadBlob(file);
      if (!destroyed) {
        setError(null);
        setPlaying(false);
        setElapsed(0);
        onTime?.(0);
        setDuration(w.getDuration());
        onDuration?.(w.getDuration());
        setLoaded({ file, regions });
      }
    })().catch(() => {
      if (!destroyed) setError("This browser can’t draw or play this file. You can still analyze it.");
    });
    return () => {
      destroyed = true;
      ws.current?.destroy();
      ws.current = null;
    };
  }, [file, regions, onTime, onDuration, detailed]);

  useEffect(() => {
    if (ready && seek) ws.current?.setTime(seek.seconds);
  }, [ready, seek]);

  return (
    <>
      <div className="lane">
        {detailed && <span className="lane-label">Loudness</span>}
        <div ref={wave} role="group" aria-label="Audio waveform" />
      </div>
      {detailed && <div className="lane"><div ref={spec} role="group" aria-label="Spectrogram: pitch from low to high, brighter where louder" /></div>}
      {error && <p role="status" className="p-4 text-sm">{error}</p>}
      <div className="transport">
        <button type="button" disabled={!ready} onClick={() => {
          void ws.current?.playPause().catch(() => setError("Playback failed. Try playing the recording again."));
        }} className="btn btn-quiet"><Icon name={playing ? "pause" : "play"} />{playing ? "Pause" : "Play"}</button>
        <span>{elapsed.toFixed(2)} / {duration.toFixed(2)} s</span>
        <label>
          Position <input type="range" min={0} max={duration} step={0.01} value={Math.min(elapsed, duration)} disabled={!ready}
            onChange={(event) => ws.current?.setTime(Number(event.target.value))} />
        </label>
        {detailed && <>
          <label>
            Speed <select defaultValue="1" disabled={!ready} onChange={(event) => ws.current?.setPlaybackRate(Number(event.target.value))}>
              <option value="0.5">0.5×</option><option value="0.75">0.75×</option><option value="1">1×</option><option value="1.5">1.5×</option>
            </select>
          </label>
          <label>
            Volume <input type="range" min={0} max={1} step={0.05} defaultValue={1} disabled={!ready}
              onChange={(event) => ws.current?.setVolume(Number(event.target.value))} />
          </label>
        </>}
      </div>
    </>
  );
}
