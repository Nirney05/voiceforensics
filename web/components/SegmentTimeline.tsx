import type { Segments } from "@/lib/types";

/** SVG timeline: per-instant max over covering windows, smoothed mean, consistent regions, occlusion strip. */
export function SegmentTimeline({ seg, duration, playhead }: { seg: Segments; duration: number; playhead: number | null }) {
  const W = 800;
  const H = 150;
  const top = 10;
  const plotH = 100;
  const x = (t: number) => Math.min(1, Math.max(0, t / Math.max(duration, 1e-6))) * W;
  const y = (p: number) => top + (1 - p) * plotH;
  const path = (values: (number | null)[]) =>
    values.map((value, index) => {
      if (value == null || seg.t[index] > duration) return "";
      const command = index === 0 || values[index - 1] == null ? "M" : "L";
      return `${command}${x(seg.t[index]).toFixed(1)},${y(value).toFixed(1)}`;
    }).join(" ");
  const occ = seg.occlusion;
  const maxDrop = occ ? Math.max(1e-6, ...occ.drop.map((d) => Math.abs(d))) : 1;
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="segment score timeline">
        {seg.regions.map((r, i) => (
          <rect key={i} x={x(r.start_s)} y={top} width={Math.max(1, x(r.end_s) - x(r.start_s))} height={plotH}
            className={r.consistent === "synthetic" ? "fill-synthetic-soft" : "fill-genuine-soft"} />
        ))}
        <line x1={0} x2={W} y1={y(seg.threshold)} y2={y(seg.threshold)} className="stroke-slate-400" strokeDasharray="4 4" />
        <path d={path(seg.max_p)} className="fill-none stroke-synthetic" strokeWidth={1.5} />
        <path d={path(seg.smooth_p)} className="fill-none stroke-slate-700" strokeWidth={2} />
        {playhead !== null && <line x1={x(playhead)} x2={x(playhead)} y1={top} y2={top + plotH} className="stroke-genuine" strokeWidth={2} />}
        {occ &&
          occ.starts_s.map((s, i) => (
            <rect key={`o${i}`} x={x(s)} y={top + plotH + 12} width={Math.max(1, x(s + occ.width_s) - x(s))} height={14}
              fill={occ.drop[i] > 0 ? "#a33b2b" : "#1f7a5a"} fillOpacity={Math.min(1, Math.abs(occ.drop[i]) / maxDrop)} />
          ))}
        <text x={2} y={top + 8} className="fill-slate-400 text-[9px]">P(synthetic)=1</text>
        <text x={2} y={top + plotH - 2} className="fill-slate-400 text-[9px]">0</text>
        {occ && <text x={2} y={H - 1} className="fill-slate-500 text-[9px]">occlusion sensitivity</text>}
      </svg>
      <figcaption className="mt-2 space-y-1 text-xs text-slate-500">
        <p>
          The <span className="font-semibold text-synthetic">coral line</span> shows the maximum score among windows covering each time. The{" "}
          <span className="font-semibold text-slate-700">solid neutral line</span> shows the smoothed mean. Shading marks where all
          covering windows agree. The dashed line marks the threshold from validation. {seg.n_windows} windows,
          approximately {seg.n_effective_windows} independent.
        </p>
        <p>{seg.timeline_caveat}</p>
        {occ && <p>Coral marks where occluding a region lowered the score. Teal marks where occlusion raised it. {seg.attribution_caveat}</p>}
      </figcaption>
    </figure>
  );
}
