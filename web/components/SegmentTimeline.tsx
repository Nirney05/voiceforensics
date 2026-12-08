"use client";

import { useState, type PointerEvent } from "react";
import type { Segments } from "@/lib/types";

const at = (event: PointerEvent<HTMLDivElement>) => {
  const box = event.currentTarget.getBoundingClientRect();
  return Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
};

/** Score lane under the waveform, on the same time axis: smoothed mean, highest window score, agreement shading and cut-off. */
export function SegmentTimeline({ seg, duration, playhead, onSeek }: {
  seg: Segments; duration: number; playhead: number | null; onSeek?: (seconds: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const x = (t: number) => Math.min(1, Math.max(0, t / Math.max(duration, 1e-6))) * 1000;
  const y = (p: number) => 6 + (1 - p) * 88;
  const path = (values: (number | null)[]) =>
    values.map((value, index) => {
      if (value == null || seg.t[index] > duration) return "";
      const command = index === 0 || values[index - 1] == null ? "M" : "L";
      return `${command}${x(seg.t[index]).toFixed(1)},${y(value).toFixed(1)}`;
    }).join(" ");
  const occ = seg.occlusion;
  const maxDrop = occ ? Math.max(1e-6, ...occ.drop.map((d) => Math.abs(d))) : 1;
  const nearest = hover === null || !seg.t.length ? null
    : seg.t.reduce((best, t, index) => Math.abs(t - hover * duration) < Math.abs(seg.t[best] - hover * duration) ? index : best, 0);
  const value = nearest === null ? null : seg.smooth_p[nearest];
  return (
    <>
      <div className="lane score-lane" onPointerMove={(e) => setHover(at(e))} onPointerLeave={() => setHover(null)}
        onPointerDown={(e) => onSeek?.(at(e) * duration)}>
        <span className="lane-label">Synthetic score, 1 at the top</span>
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="segment score timeline">
          {seg.regions.map((r, i) => (
            <rect key={i} x={x(r.start_s)} y={0} width={Math.max(1, x(r.end_s) - x(r.start_s))} height={100}
              fill={r.consistent === "synthetic" ? "var(--synthetic-fill)" : "var(--genuine-fill)"} fillOpacity={0.22} />
          ))}
          <line x1={0} x2={1000} y1={y(seg.threshold)} y2={y(seg.threshold)} stroke="var(--ink-3)" strokeDasharray="5 5" vectorEffect="non-scaling-stroke" />
          {playhead !== null && <line x1={x(playhead)} x2={x(playhead)} y1={0} y2={100} stroke="var(--mark)" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
          {hover !== null && <line x1={hover * 1000} x2={hover * 1000} y1={0} y2={100} stroke="var(--ink-2)" vectorEffect="non-scaling-stroke" />}
        </svg>
        {/* Separate layer so the lines can be revealed left to right on load. */}
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" className="score-lines" fill="none" aria-hidden="true">
          <path d={path(seg.max_p)} stroke="var(--synthetic)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
          <path d={path(seg.smooth_p)} stroke="var(--ink)" strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
        </svg>
        {hover !== null && value != null && (
          <span className="score-tip" style={{ left: `${hover * 100}%`, transform: `translateX(-${hover * 100}%)` }}>
            {(hover * duration).toFixed(2)} s, score {value.toFixed(2)}
          </span>
        )}
      </div>
      {occ && (
        <div className="lane" style={{ height: "3rem" }}>
          <span className="lane-label">Effect of silencing each part</span>
          <svg viewBox="0 0 1000 10" preserveAspectRatio="none" className="absolute inset-0 h-full w-full" aria-hidden="true">
            {occ.starts_s.map((s, i) => (
              <rect key={i} x={x(s)} y={0} width={Math.max(1, x(s + occ.width_s) - x(s))} height={10}
                fill={occ.drop[i] > 0 ? "var(--synthetic-fill)" : "var(--genuine-fill)"} fillOpacity={Math.min(1, Math.abs(occ.drop[i]) / maxDrop)} />
            ))}
          </svg>
        </div>
      )}
    </>
  );
}

export function TimelineKey({ seg }: { seg: Segments }) {
  return (
    <div className="mt-4 space-y-3">
      <div className="key">
        <span><i className="text-ink" />Average score</span>
        <span><i className="text-synthetic" />Highest score</span>
        <span><i className="text-ink-3" style={{ borderTopStyle: "dashed" }} />Cut-off between genuine and synthetic</span>
        <span><i className="block" style={{ background: "var(--genuine-fill)" }} />All sections agree: genuine</span>
        <span><i className="block" style={{ background: "var(--synthetic-fill)" }} />All sections agree: synthetic</span>
      </div>
      <details className="note">
        <summary className="text-ink-2">How to read this timeline</summary>
        <div className="mt-2 space-y-2">
          <p>The model scores the recording in {seg.n_windows} {seg.n_windows === 1 ? "section" : "overlapping sections"}, worth about {seg.n_effective_windows} independent {seg.n_effective_windows === 1 ? "reading" : "readings"}.</p>
          <p>{seg.timeline_caveat}</p>
          {seg.occlusion && <p>In the bottom lane, red-orange marks parts that lowered the synthetic score when silenced, and blue marks parts that raised it. {seg.attribution_caveat}</p>}
        </div>
      </details>
    </div>
  );
}
