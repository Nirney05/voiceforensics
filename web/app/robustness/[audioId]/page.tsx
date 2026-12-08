"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import { AssessmentBadge, Card, ErrorBox } from "@/components/ui";
import { api, poll } from "@/lib/api";
import { downloadJson } from "@/lib/download";
import { errorMessage, jobStatus } from "@/lib/presentation";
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
    <div className="space-y-6">
      <h1 className="screen-title">Robustness lab</h1>
      <p className="max-w-3xl text-sm text-slate-600">
        Apply a controlled degradation to your recording and compare the estimate before and after. A large swing means the
        estimate for this recording is fragile under that condition. The underlying source stays the same.
        A comparison requires a retained recording. <Link href="/workspace" className="inline-link">Back to workspace</Link>.
      </p>
      <Card title="Transform">
        <div className="flex flex-wrap items-end gap-4 text-sm">
          <div className="flex flex-col gap-1">
            <label htmlFor="transform">Transform</label>
            <select id="transform" value={transform} onChange={(e) => { setTransform(e.target.value); setParam(info?.transforms.find((t) => t.name === e.target.value)?.params[0] ?? ""); }}
              className="rounded border border-slate-300 px-2 py-1">
              {info?.transforms.map((t) => <option key={t.name} value={t.name}>{t.name} ({t.category})</option>)}
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="parameter">Parameter</label>
            <select id="parameter" value={param} onChange={(e) => setParam(e.target.value)} className="rounded border border-slate-300 px-2 py-1">
              {params.map((p) => <option key={p}>{p}</option>)}
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="model">Model</label>
            <select id="model" value={model} onChange={(e) => setModel(e.target.value)} className="rounded border border-slate-300 px-2 py-1">
              {info?.models.map((m) => <option key={m.name}>{m.name}</option>)}
            </select>
          </div>
          <button type="button" onClick={run} disabled={busy || !transform || !param || !model}
            className="primary-action">
            {busy ? "Comparing…" : "Re-run with transform"}
          </button>
          {jobId && <button type="button" className="secondary-action" onClick={() => {
            void api.cancel(jobId).catch((e) => setError(errorMessage(e)));
          }}>Cancel comparison</button>}
          {status && <span role="status" className="text-sm text-slate-500">{jobStatus[status]}</span>}
        </div>
      </Card>
      {error && <ErrorBox message={error} />}
      {runs.length > 0 && (
        <Card title="Comparisons" aside={<button type="button" className="inline-link text-sm" onClick={() => downloadJson("voiceforensics-comparisons.json", {
          report_version: "1",
          comparisons: runs.map(({ transform, param, before, after, disclaimer }) => ({ transform, param, before, after, disclaimer })),
        })}>Export comparisons</button>}>
          <div className="overflow-x-auto">
          <table className="data-table w-full text-left text-sm">
            <thead className="text-xs uppercase text-slate-500">
              <tr><th className="py-1">Transform</th><th>Model</th><th>Before</th><th>After</th><th>Change in P(synthetic)</th></tr>
            </thead>
            <tbody>
              {runs.map((r) => r.before && r.after && (
                <tr key={r.id} className="border-t border-slate-100">
                  <td className="py-2 font-mono">{r.transform}:{r.param}</td>
                  <td className="font-mono">{r.model_name}<br /><span className="text-xs text-slate-500">{r.before.model_version}</span></td>
                  <td><AssessmentBadge value={r.before.assessment} /> <span className="font-mono text-xs">{r.before.score.toFixed(3)}</span></td>
                  <td><AssessmentBadge value={r.after.assessment} /> <span className="font-mono text-xs">{r.after.score.toFixed(3)}</span></td>
                  <td className="font-mono">{(r.after.score - r.before.score >= 0 ? "+" : "") + (r.after.score - r.before.score).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
          <p className="mt-3 text-xs text-slate-500">{runs[0].disclaimer}</p>
        </Card>
      )}
    </div>
  );
}
