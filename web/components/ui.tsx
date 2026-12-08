import type { Assessment } from "@/lib/types";
import type { ReactNode } from "react";

export const LABEL: Record<Assessment, string> = {
  likely_genuine: "Likely genuine",
  likely_synthetic: "Likely synthetic",
  inconclusive: "Inconclusive",
};

const STYLE: Record<Assessment, string> = {
  likely_genuine: "bg-genuine-soft text-genuine border-genuine",
  likely_synthetic: "bg-synthetic-soft text-synthetic border-synthetic",
  inconclusive: "bg-unsure-soft text-unsure border-unsure",
};

export function AssessmentBadge({ value, large = false }: { value: Assessment; large?: boolean }) {
  return (
    <span className={`inline-block rounded-md border font-medium ${STYLE[value]} ${large ? "px-4 py-2 text-xl" : "px-2 py-0.5 text-sm"}`}>
      {LABEL[value]}
    </span>
  );
}

export function Card({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 flex items-baseline justify-between gap-4">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

/** Calibrated P(synthetic) on a 0-1 bar with the validation-fixed abstention band drawn on it. */
export function ScoreBar({ p, tLow, tHigh }: { p: number; tLow: number; tHigh: number }) {
  const pct = (v: number) => `${Math.max(0, Math.min(100, v * 100))}%`;
  return (
    <div className="w-full">
      <div className="relative h-4 w-full overflow-hidden rounded bg-slate-100" aria-label="calibrated score">
        <div className="absolute inset-y-0 bg-genuine-soft" style={{ left: 0, width: pct(tLow) }} />
        <div className="absolute inset-y-0 bg-unsure-soft" style={{ left: pct(tLow), width: pct(tHigh - tLow) }} />
        <div className="absolute inset-y-0 bg-synthetic-soft" style={{ left: pct(tHigh), right: 0 }} />
        <div className="absolute inset-y-0 w-1 -translate-x-1/2 bg-slate-900" style={{ left: pct(p) }} />
      </div>
      <div className="mt-1 flex justify-between font-mono text-xs text-slate-500">
        <span>0</span>
        <span>
          inconclusive band [{tLow.toFixed(2)}, {tHigh.toFixed(2)}] (fixed on validation)
        </span>
        <span>1</span>
      </div>
    </div>
  );
}

export function Warnings({ items }: { items: string[] }) {
  if (!items.length) return <p className="text-sm text-slate-500">No input-quality warnings.</p>;
  return (
    <ul className="list-disc space-y-1 pl-5 text-sm text-unsure">
      {items.map((w) => (
        <li key={w}>{w}</li>
      ))}
    </ul>
  );
}

export function ErrorBox({ message }: { message: string }) {
  return <div role="alert" className="rounded-md border border-synthetic bg-synthetic-soft p-3 text-sm text-synthetic">{message}</div>;
}
