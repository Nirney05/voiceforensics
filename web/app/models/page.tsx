"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { DemoNote, ErrorBox, Loading } from "@/components/ui";
import { modelsWhenAwake } from "@/lib/api";
import { errorMessage, modelAbout, modelLabel } from "@/lib/presentation";
import type { ModelsOut } from "@/lib/types";

export default function Models() {
  const [info, setInfo] = useState<ModelsOut | null>(null);
  const [waking, setWaking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    modelsWhenAwake(controller.signal, () => setWaking(true)).then(setInfo).catch((e) => {
      if (!controller.signal.aborted) setError(errorMessage(e));
    });
    return () => controller.abort();
  }, []);
  return (
    <>
      <header className="page-head">
        <div>
          <h1 className="page-title">Models</h1>
          <p className="page-intro">Each model listens for different things, so comparing them says more than any single score. The main model decides the overall answer, unless the models clearly contradict each other.</p>
        </div>
      </header>
      {error && <ErrorBox message={error} />}
      {!error && !info && <Loading label={waking ? "Starting the analysis server, this can take a minute or two" : "Loading models"} />}
      {info?.models.length === 0 && <ErrorBox message="No models are available." />}
      {info?.models.some((m) => m.scope === "demo") && <div className="mb-8"><DemoNote /></div>}
      {info && <div className="rows">
        {info.models.map((m) => (
          <section key={m.name} className="two-col" style={{ paddingBlock: "1.75rem" }}>
            <div>
              <h2 className="section-title">{modelLabel(m.name)}{m.primary && <span className="font-normal text-ink-3"> (main model)</span>}</h2>
              <p className="mt-1 text-ink-2">{modelAbout(m.name)}</p>
              {m.note && m.scope !== "demo" && <p className="note mt-3">{m.note}</p>}
            </div>
            <div>
              <dl className="facts">
                <div><dt>Validation error rate</dt><dd>{typeof m.val_metrics.val_eer === "number" ? `${(m.val_metrics.val_eer * 100).toFixed(1)}%` : "Not available"}</dd></div>
                <div><dt>Trained on</dt><dd>{m.scope === "demo" ? "Generated test sounds" : m.trained_on || "Not available"}</dd></div>
                <div><dt>Checks for unfamiliar audio</dt><dd>{m.domain_check ? "Yes" : "No"}</dd></div>
              </dl>
              <details className="mt-5">
                <summary className="small">Technical details</summary>
                <dl className="facts mt-3">
                  <div><dt>Name</dt><dd>{m.name}</dd></div>
                  <div><dt>Version</dt><dd>{m.version}</dd></div>
                  <div><dt>Architecture</dt><dd>{m.architecture}</dd></div>
                  <div><dt>Training data</dt><dd>{m.trained_on || "Not available"}</dd></div>
                  <div><dt>Calibration temperature</dt><dd>{typeof m.calibration.temperature === "number" ? m.calibration.temperature.toFixed(2) : "Not available"}</dd></div>
                </dl>
                <p className="small mt-3 text-ink-3">File fingerprint (SHA-256)</p>
                <code className="break-all">{m.bundle_hash}</code>
              </details>
            </div>
          </section>
        ))}
      </div>}
      <p className="note mt-6">The error rate is measured at the setting where a model wrongly flags genuine audio as often as it misses synthetic audio. Guessing scores 50%. <Link href="/research" className="link">See the full test results</Link></p>
    </>
  );
}
