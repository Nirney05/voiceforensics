"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import { Icon } from "@/components/icons";
import { ErrorBox, Scale, Section, Verdict } from "@/components/ui";
import { api, poll } from "@/lib/api";
import { downloadJson } from "@/lib/download";
import { errorMessage, jobStatus, modelLabel, paramLabel, transformLabel } from "@/lib/presentation";
import type { ModelsOut, RobustnessOut } from "@/lib/types";

export default function RobustnessLab() {
  const { audioId } = useParams<{ audioId: string }>();
  const [info, setInfo] = useState<ModelsOut | null>(null);
  const [transform, setTransform] = useState("");
  const [param, setParam] = useState("");
  const [model, setModel] = useState("");
  const [runs, setRuns] = useState<RobustnessOut[]>([]);
  const active = useRef<AbortController | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<RobustnessOut["status"] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    api.models(controller.signal).then((m) => {
      if (controller.signal.aborted) return;
      setInfo(m);
      setTransform(m.transforms[0]?.name ?? "");
      setParam(m.transforms[0]?.params[0] ?? "");
      setModel(m.models.find((x) => x.primary)?.name ?? m.models[0]?.name ?? "");
    }).catch((e) => {
      if (!controller.signal.aborted) setError(errorMessage(e));
    });
    return () => { controller.abort(); active.current?.abort(); };
  }, [audioId]);

  const params = useMemo(() => info?.transforms.find((t) => t.name === transform)?.params ?? [], [info, transform]);

  async function run() {
    setBusy(true);
    setError(null);
    setStatus(null);
    const controller = new AbortController();
    active.current = controller;
    try {
      const job = await api.robustness(audioId, transform, param, model, crypto.randomUUID());
      if (controller.signal.aborted) return;
      setJobId(job.id);
      setStatus(job.status);
      const result = await poll(async (signal) => {
        const snapshot = await api.robustnessResult(job.id, signal);
        if (!controller.signal.aborted) setStatus(snapshot.status);
        return snapshot;
      }, controller.signal);
      if (result.status === "done") setRuns((previous) => [result, ...previous]);
      else setError(result.error ?? `The comparison is ${jobStatus[result.status].toLowerCase()}.`);
    } catch (e) {
      if (!controller.signal.aborted) setError(errorMessage(e));
    } finally {
      if (!controller.signal.aborted) { setBusy(false); setJobId(null); }
    }
  }

  return (
    <>
      <header className="page-head">
        <div>
          <h1 className="page-title">Stress test</h1>
          <p className="page-intro">Make your recording worse on purpose and see whether the answer holds. If a little noise or compression
            changes it, don’t put much weight on the original result.</p>
        </div>
      </header>
      <div className="flex flex-wrap items-end gap-5">
        <div className="field">
          <label htmlFor="transform">Change</label>
          <select id="transform" value={transform} disabled={!info} onChange={(e) => { setTransform(e.target.value); setParam(info?.transforms.find((t) => t.name === e.target.value)?.params[0] ?? ""); }}>
            {info?.transforms.map((t) => <option key={t.name} value={t.name}>{transformLabel(t.name)}</option>)}
          </select>
        </div>
        <div className="field">
          <label htmlFor="parameter">Amount</label>
          <select id="parameter" value={param} disabled={!info} onChange={(e) => setParam(e.target.value)}>
            {params.map((p) => <option key={p} value={p}>{paramLabel(p)}</option>)}
          </select>
        </div>
        <div className="field">
          <label htmlFor="model">Model</label>
          <select id="model" value={model} disabled={!info} onChange={(e) => setModel(e.target.value)}>
            {info?.models.map((m) => <option key={m.name} value={m.name}>{modelLabel(m.name)}</option>)}
          </select>
        </div>
        <button type="button" onClick={run} disabled={busy || !transform || !param || !model} className="btn btn-primary">
          {busy ? "Comparing…" : "Run comparison"}
        </button>
        {jobId && <button type="button" className="btn btn-quiet" onClick={() => {
          void api.cancel(jobId).catch((e) => setError(errorMessage(e)));
        }}>Cancel</button>}
        {busy && status && <span role="status" className="small self-center text-ink-2">{jobStatus[status]}</span>}
      </div>
      {transform.startsWith("noise") && <p className="note mt-3">For noise, a lower number means louder noise. At 0 dB it’s as loud as the recording.</p>}
      {error && <div className="mt-6"><ErrorBox message={error} /></div>}
      {runs.length === 0 && !error && <p className="mt-12 border-t border-line pt-6 text-ink-2">Your comparisons will appear here, newest first. They’re cleared when you leave this page, so export any you want to keep.</p>}
      {runs.length > 0 && (
        <Section title="Comparisons" aside={<button type="button" className="btn btn-quiet" onClick={() => downloadJson("voiceforensics-comparisons.json", {
          report_version: "1",
          comparisons: runs.map(({ transform, param, before, after, disclaimer }) => ({ transform, param, before, after, disclaimer })),
        })}><Icon name="download" />Export comparisons</button>}>
          <div className="rows">
            {runs.map((r) => r.before && r.after && (
              <div key={r.id} className="model-row">
                <div>
                  <h3 className="font-semibold">{transformLabel(r.transform)}, {paramLabel(r.param)}</h3>
                  <p className="small text-ink-2">{modelLabel(r.model_name ?? "")}. {r.before.assessment === r.after.assessment ? "The answer held." : "The answer changed."}</p>
                </div>
                <Scale p={r.after.score} from={r.before.score} tLow={r.after.thresholds.t_low} tHigh={r.after.thresholds.t_high} />
                <div>
                  <Verdict value={r.after.assessment} />
                  <p className="small text-ink-2">Score {r.before.score.toFixed(2)} → {r.after.score.toFixed(2)}</p>
                </div>
              </div>
            ))}
          </div>
          <p className="note mt-4">The hollow marker is the original score and the solid one is the score after the change. {runs[0].disclaimer}</p>
        </Section>
      )}
      <p className="note mt-10"><Link href="/workspace" className="link">Back to my analyses</Link></p>
    </>
  );
}
