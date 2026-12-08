"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Icon } from "./icons";

/** The bundled sample as a full-width spectrogram that plays and can be scrubbed. */
export function SampleTape({ seconds }: { seconds: number }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return;
    let frame = requestAnimationFrame(function tick() {
      setTime(audio.current?.currentTime ?? 0);
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  return (
    <div className="display tape">
      <audio ref={audio} src="/procedural-sample.wav" preload="metadata" onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)} onEnded={() => { setPlaying(false); setTime(0); }} />
      <div className="tape-picture">
        {/* eslint-disable-next-line @next/next/no-img-element -- already sized and compressed */}
        <img src="/sample-spectrogram.webp" width={1600} height={480} alt="Spectrogram of the sample: bands of sound energy rising and falling over time" />
        {time > 0 && <i className="tape-head" style={{ left: `${(time / seconds) * 100}%` }} />}
        <input type="range" min={0} max={seconds} step={0.01} value={time} aria-label="Position in sample"
          aria-valuetext={`${time.toFixed(1)} of ${seconds.toFixed(1)} seconds`}
          onChange={(event) => {
            const next = Number(event.target.value);
            if (audio.current) audio.current.currentTime = next;
            setTime(next);
          }} />
      </div>
      <div className="shell tape-bar">
        <button type="button" className="btn btn-quiet" onClick={() => {
          if (playing) audio.current?.pause();
          else void audio.current?.play().catch(() => setPlaying(false));
        }}><Icon name={playing ? "pause" : "play"} />{playing ? "Pause" : "Play sample"}</button>
        <span className="small text-ink-2">{time.toFixed(2)} / {seconds.toFixed(2)} s</span>
        <span className="small text-ink-2">A computer-generated test sound, not a person</span>
        <Link href="/upload?sample=procedural" className="link ml-auto font-semibold">Analyze sample</Link>
      </div>
    </div>
  );
}
