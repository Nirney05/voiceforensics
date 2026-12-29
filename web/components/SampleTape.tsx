"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { SAMPLE } from "@/lib/samples";
import { Icon } from "./icons";

const [FROM, TO] = SAMPLE.fake;
const at = (seconds: number) => `${(seconds / SAMPLE.seconds) * 100}%`;

/** The sample as a full-width spectrogram that plays and can be scrubbed. The visitor guesses which part is fake. */
export function SampleTape() {
  const audio = useRef<HTMLAudioElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [revealed, setRevealed] = useState(false);

  useEffect(() => {
    if (!playing) return;
    let frame = requestAnimationFrame(function tick() {
      setTime(audio.current?.currentTime ?? 0);
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  return (
    <section className="display tape" aria-labelledby="guess">
      <audio ref={audio} src={`/${SAMPLE.file}`} preload="metadata" onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)} onEnded={() => { setPlaying(false); setTime(0); }} />
      <div className="shell tape-ask">
        <h2 id="guess">Part of this recording is fake. Can you hear where?</h2>
        <button type="button" className="btn btn-quiet" aria-expanded={revealed} onClick={() => setRevealed(!revealed)}>
          {revealed ? "Hide the answer" : "Show the answer"}</button>
      </div>
      <div className="tape-picture">
        {/* eslint-disable-next-line @next/next/no-img-element -- already sized and compressed */}
        <img src="/sample.webp" width={1600} height={480} alt="Spectrogram of the sample: bands of sound energy rising and falling over time" />
        {revealed && <i className="tape-fake" style={{ left: at(FROM), width: at(TO - FROM) }}><b>Computer voice</b></i>}
        {time > 0 && <i className="tape-head" style={{ left: at(Math.min(time, SAMPLE.seconds)) }} />}
        <input type="range" min={0} max={SAMPLE.seconds} step={0.01} value={time} aria-label="Position in sample"
          aria-valuetext={`${time.toFixed(1)} of ${SAMPLE.seconds.toFixed(1)} seconds`}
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
        <span className="small text-ink-2">{time.toFixed(1)} / {SAMPLE.seconds.toFixed(1)} s</span>
        <span className="small text-ink-2" aria-live="polite">{revealed && `A computer voice speaks from ${FROM.toFixed(1)} to ${TO.toFixed(1)} seconds. The rest is a person.`}</span>
        <Link href="/upload?sample=1" className="link ml-auto font-semibold">Analyze sample</Link>
      </div>
    </section>
  );
}
