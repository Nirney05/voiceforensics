import type { Assessment } from "@/lib/types";
import type { CSSProperties, ReactNode } from "react";
import { Icon } from "./icons";

export const LABEL: Record<Assessment, string> = {
  likely_genuine: "Likely genuine",
  likely_synthetic: "Likely synthetic",
  inconclusive: "Inconclusive",
};

const INK: Record<Assessment, string> = {
  likely_genuine: "text-genuine",
  likely_synthetic: "text-synthetic",
  inconclusive: "text-ink",
};

/** Label plus a miniature of the scale with one zone filled, so the result never depends on colour alone. */
export function Verdict({ value }: { value: Assessment }) {
  const zone = { likely_genuine: 0, inconclusive: 1, likely_synthetic: 2 }[value];
  return (
    <span className={`verdict ${INK[value]}`}>
      <svg viewBox="0 0 38 14" aria-hidden="true">
        {[0, 13, 26].map((x, index) => (
          <rect key={x} x={x + 1} y={1} width={10} height={12} stroke="currentColor" strokeWidth={1.5}
            fill={index === zone ? "currentColor" : "none"} opacity={index === zone ? 1 : 0.55} />
        ))}
      </svg>
      {LABEL[value]}
    </span>
  );
}

const pct = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;

/** Synthetic score on a 0-1 track: genuine zone, hatched inconclusive band (fixed on validation data), synthetic zone.
    `from` adds a hollow pin for the score before a change, and the solid pin slides out from it. */
export function Scale({ p, tLow, tHigh, large = false, from }: {
  p: number; tLow: number; tHigh: number; large?: boolean; from?: number;
}) {
  const description = `Synthetic score ${p.toFixed(2)} on a scale from 0 to 1. Inconclusive between ${tLow.toFixed(2)} and ${tHigh.toFixed(2)}.`
    + (from === undefined ? "" : ` The score before was ${from.toFixed(2)}.`);
  return (
    <div className={large ? "scale scale-lg" : "scale"} role="img" aria-label={description}>
      {large && <span className="scale-value" style={{ left: pct(p), transform: `translateX(-${pct(p)})` }}>Score {p.toFixed(2)}</span>}
      <div className="scale-track">
        <i className="zone-genuine" style={{ width: pct(tLow) }} />
        <i className="zone-unsure" style={{ width: pct(tHigh - tLow) }} />
        <i className="zone-synthetic" />
        {from !== undefined && <b className="scale-pin from" style={{ left: pct(from) }} />}
        <b className={from === undefined ? "scale-pin" : "scale-pin moved"}
          style={{ left: pct(p), ...(from !== undefined && { "--from": pct(from) }) } as CSSProperties} />
      </div>
      {large && <div className="scale-ends"><span>0, like genuine audio</span><span>1, like synthetic audio</span></div>}
    </div>
  );
}

export function Section({ title, children, aside, id }: { title: string; children: ReactNode; aside?: ReactNode; id?: string }) {
  return (
    <section className="section" id={id}>
      <div className="section-head"><h2 className="section-title">{title}</h2>{aside}</div>
      {children}
    </section>
  );
}

export function DemoNote({ children }: { children?: ReactNode }) {
  return (
    <p className="demo-note">
      <Icon name="info" />
      <span><strong>Demo models.</strong> They learned from computer-generated test sounds, not human voices, so don’t rely on
        their answers for real recordings. {children}</span>
    </p>
  );
}

export function ErrorBox({ message }: { message: string }) {
  return <div role="alert" className="alert">{message}</div>;
}

export function Loading({ label, rows = 3 }: { label: string; rows?: number }) {
  return (
    <div role="status" className="space-y-3">
      <span className="sr-only">{label}</span>
      {Array.from({ length: rows }, (_, index) => <div key={index} className="skeleton h-14" />)}
    </div>
  );
}
