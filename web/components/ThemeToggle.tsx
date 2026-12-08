"use client";

import { useSyncExternalStore } from "react";
import { Icon } from "./icons";

function theme() {
  try { return localStorage.getItem("vf-theme") ?? "dark"; } catch { return "dark"; }
}

function subscribe(update: () => void) {
  const apply = () => { document.documentElement.dataset.theme = theme(); update(); };
  window.addEventListener("storage", apply);
  return () => window.removeEventListener("storage", apply);
}

export function ThemeToggle() {
  const light = useSyncExternalStore(subscribe, theme, () => "dark") === "light";
  return (
    <button type="button" className="btn btn-icon" aria-label={light ? "Use dark theme" : "Use light theme"} onClick={() => {
      localStorage.setItem("vf-theme", light ? "dark" : "light");
      window.dispatchEvent(new Event("storage"));
    }}>
      <Icon name={light ? "moon" : "sun"} />
    </button>
  );
}
