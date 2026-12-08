import type { ReactNode } from "react";

// One small set on a 20-unit grid with a 1.75 stroke. Icons are decorative: the control always has a text label.
const PATHS = {
  arrow: <path d="M4 10h12M11 5l5 5-5 5" />,
  back: <path d="M16 10H4M9 5l-5 5 5 5" />,
  play: <path d="M6 4l10 6-10 6z" fill="currentColor" />,
  pause: <path d="M7 4v12M13 4v12" strokeWidth={3} />,
  sun: <><circle cx="10" cy="10" r="3.5" /><path d="M10 2v2M10 16v2M2 10h2M16 10h2M4.3 4.3l1.5 1.5M14.2 14.2l1.5 1.5M4.3 15.7l1.5-1.5M14.2 5.8l1.5-1.5" /></>,
  moon: <path d="M16.5 12A7 7 0 0 1 8 3.5a7 7 0 1 0 8.5 8.5z" />,
  upload: <path d="M10 13V3M6 7l4-4 4 4M3 13v4h14v-4" />,
  download: <path d="M10 3v10M6 9l4 4 4-4M3 14v3h14v-3" />,
  print: <path d="M6 7V3h8v4M6 14H3V7h14v7h-3M6 12h8v5H6z" />,
  info: <><circle cx="10" cy="10" r="7.5" /><path d="M10 9v5M10 6v.5" /></>,
  done: <><circle cx="10" cy="10" r="7.5" /><path className="tick" pathLength={1} d="M6.5 10l2.5 2.5 4.5-5" /></>,
  open: <circle cx="10" cy="10" r="7.5" />,
} satisfies Record<string, ReactNode>;

export function Icon({ name, className }: { name: keyof typeof PATHS; className?: string }) {
  return (
    <svg viewBox="0 0 20 20" className={className} fill="none" stroke="currentColor" strokeWidth={1.75}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{PATHS[name]}</svg>
  );
}

/** A length of tape with a diagonal splice: the join between two recordings. */
export function Logo() {
  return (
    <svg viewBox="0 0 40 18" aria-hidden="true">
      <path d="M0 1h22l-8 16H0z" fill="currentColor" />
      <path d="M26 1h14v16H18z" fill="var(--mark)" />
    </svg>
  );
}
