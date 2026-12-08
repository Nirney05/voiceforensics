"use client";

import { useEffect, useSyncExternalStore } from "react";

function theme() {
  try { return localStorage.getItem("vf-theme") ?? "dark"; } catch { return "dark"; }
}

function subscribe(update: () => void) {
  window.addEventListener("storage", update);
  return () => window.removeEventListener("storage", update);
}

export function ThemeToggle() {
  const selected = useSyncExternalStore(subscribe, theme, () => "dark");
  const light = selected === "light";
  useEffect(() => { document.documentElement.dataset.theme = selected; }, [selected]);
  return (
    <button type="button" className="quiet-control" aria-label={light ? "Use dark theme" : "Use light theme"} onClick={() => {
      localStorage.setItem("vf-theme", light ? "dark" : "light");
      document.documentElement.dataset.theme = theme();
      window.dispatchEvent(new Event("storage"));
    }}>
      <span aria-hidden="true">{light ? "◐" : "☼"}</span>
    </button>
  );
}
