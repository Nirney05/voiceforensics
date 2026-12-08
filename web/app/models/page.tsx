"use client";

import Link from "next/link";
import { errorMessage } from "@/lib/presentation";
import { useEffect, useState } from "react";
import { Card, ErrorBox } from "@/components/ui";
import { api } from "@/lib/api";
import type { ModelsOut } from "@/lib/types";

export default function Models() {
  const [info, setInfo] = useState<ModelsOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    api.models(controller.signal).then(setInfo).catch((e) => {
      if (!controller.signal.aborted) setError(errorMessage(e));
    });
    return () => controller.abort();
  }, []);
  if (error) return <ErrorBox message={error} />;
  if (!info) return <p role="status" className="text-slate-600">Loading model cards…</p>;
  return (
    <div className="space-y-6">
      <header>
        <h1 className="screen-title">Model cards</h1>
        <p className="screen-intro">Training scope, validation metrics and artifact identifiers for the models available to this workspace.</p>
      </header>
      {info.models.length === 0 && <ErrorBox message="No models are available." />}
      {info.models.map((m) => (
        <Card key={m.name} title={m.name} aside={<span className="font-mono text-xs text-slate-400">{m.version}</span>}>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm md:grid-cols-4">
            <dt className="text-slate-500">Architecture</dt><dd className="font-mono">{m.architecture}{m.primary ? " (primary)" : ""}</dd>
            <dt className="text-slate-500">Training data</dt><dd>{m.trained_on || "Unavailable"}</dd>
            <dt className="text-slate-500">Scope</dt><dd>{m.scope === "demo" ? "Procedural demo" : m.scope}</dd>
            <dt className="text-slate-500">Domain check</dt><dd>{m.domain_check ? "Artifact loaded" : "Unavailable"}</dd>
            <dt className="text-slate-500">Validation EER</dt><dd className="font-mono">{typeof m.val_metrics.val_eer === "number" ? `${(m.val_metrics.val_eer * 100).toFixed(1)}%` : "n/a"}</dd>
            <dt className="text-slate-500">Temperature</dt><dd className="font-mono">{typeof m.calibration.temperature === "number" ? m.calibration.temperature.toFixed(2) : "Unavailable"}</dd>
          </dl>
          <details className="mt-3 text-sm"><summary className="cursor-pointer">Bundle SHA-256</summary><code className="break-all text-xs">{m.bundle_hash}</code></details>
          {m.note && <p className="mt-3 text-xs text-unsure">{m.note}</p>}
        </Card>
      ))}
      <p className="text-xs text-slate-500">
        Unfamiliar generators and recording conditions can affect estimates. The <Link href="/research" className="inline-link">research page</Link> contains the measured held-out and robustness results.
      </p>
    </div>
  );
}
