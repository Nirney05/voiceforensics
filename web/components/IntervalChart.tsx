export type IntervalRow = { label: string; value: number; lo: number; hi: number };

/** Dot and 95% interval per row on one percentage axis, with the 50% guessing line. Values are printed, so nothing needs hover. */
export function IntervalChart({ rows, max, label }: { rows: IntervalRow[]; max: number; label: string }) {
  const x = (v: number) => `${(v / max) * 100}%`;
  const step = max > 60 ? 25 : 10; // both steps land on 50, where the guessing line sits
  const ticks = Array.from({ length: Math.floor(max / step) + 1 }, (_, index) => index * step);
  const guess = <i className="guess" style={{ left: x(50) }} />;
  return (
    <div>
      <div className="chart-row" style={{ background: "none" }} aria-hidden="true">
        <span />
        <div className="axis">
          {ticks.filter((tick) => tick !== 50).map((tick) => <span key={tick} style={{ left: x(tick) }}>{tick}%</span>)}
          <span className="text-ink" style={{ left: x(50) }}>Guessing</span>
        </div>
        <span />
      </div>
      <ul aria-label={label}>
        {rows.map((row) => (
          <li key={row.label} className="chart-row" title={`${row.label}: ${row.value.toFixed(1)}%, 95% interval ${row.lo.toFixed(1)} to ${row.hi.toFixed(1)}%`}>
            <span>{row.label}</span>
            <div className="plot" aria-hidden="true" style={{ backgroundSize: `${(step / max) * 100}% 100%` }}>
              {guess}
              <i className="range" style={{ left: x(row.lo), width: x(row.hi - row.lo) }} />
              <i className="dot" style={{ left: x(row.value) }} />
            </div>
            <span>{row.value.toFixed(1)}%<span className="sr-only">, 95% interval {row.lo.toFixed(1)} to {row.hi.toFixed(1)}%</span></span>
          </li>
        ))}
      </ul>
    </div>
  );
}
