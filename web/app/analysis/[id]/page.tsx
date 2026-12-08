"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { useAudioStore } from "@/components/AudioStore";
import { SegmentTimeline } from "@/components/SegmentTimeline";
import { AssessmentBadge, Card, ErrorBox, ScoreBar, Warnings } from "@/components/ui";
import { Waveform } from "@/components/Waveform";
import { api, poll, terminal } from "@/lib/api";
import { downloadJson } from "@/lib/download";
import { decisionReason, domainStatus, errorMessage, jobStatus } from "@/lib/presentation";
import type { AnalysisResult, Segments } from "@/lib/types";

export default function AnalysisPage() {
  const { id } = useParams<{ id: string }>();
  return <Analysis key={id} id={id} />;
}

function Analysis({ id }: { id: string }) {
  const store = useAudioStore();
  const router = useRouter();
  const [res, setRes] = useState<AnalysisResult | null>(null);
  const [seg, setSeg] = useState<Segments | null>(null);
  const [model, setModel] = useState<string | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  const [visualizerError, setVisualizerError] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleted, setDeleted] = useState(false);
  const [expired, setExpired] = useState(false);
  const [retry, setRetry] = useState(0);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState(false);
  const [confirmPurge, setConfirmPurge] = useState(false);
  const [playhead, setPlayhead] = useState(0);
  const [seek, setSeek] = useState<{ seconds: number } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    poll(async (signal) => {
      const result = await api.analysis(id, signal);
      if (!controller.signal.aborted) setRes(result);
      return result;
    }, controller.signal).catch((e) => {
      if (!controller.signal.aborted) setError(errorMessage(e));
    });
    return () => controller.abort();
  }, [id, retry]);

  const recording = res?.recording;
  useEffect(() => {
    if (recording?.status !== "retained" || !recording.retain_until) return;
    const remaining = Date.parse(recording.retain_until) - Date.now();
    const timer = setTimeout(() => setExpired(true), Math.max(remaining, 0));
    return () => clearTimeout(timer);
  }, [recording?.status, recording?.retain_until]);

  useEffect(() => {
    if (res?.status !== "done" || res.id !== id) return;
    const controller = new AbortController();
    api.segments(id, model, controller.signal).then((segments) => {
      if (controller.signal.aborted) return;
      setSeg(segments);
      setVisualizerError(null);
    }).catch((e) => {
      if (!controller.signal.aborted) setVisualizerError(errorMessage(e));
    });
    return () => controller.abort();
  }, [res, id, model]);

  async function deleteRecording(audioId: string) {
    setDeleting(true);
    setDeleteError(null);
    try {
      const result = await api.deleteAudio(audioId);
      if (!result.audio_deleted) throw new Error("The recording could not be deleted.");
      store.remove(audioId);
      setDeleted(true);
    } catch (e) {
      setDeleteError(errorMessage(e));
    } finally {
      setDeleting(false);
    }
  }

  async function perform(operation: () => Promise<unknown>) {
    setActionBusy(true);
    setActionError(null);
    try {
      await operation();
    } catch (e) {
      setActionError(errorMessage(e));
    } finally {
      setActionBusy(false);
    }
  }

  const removed = deleted || recording?.status === "deleted";
  const expiredRecording = expired || recording?.status === "expired";
  const canRunRobustness = res?.status === "done" && recording?.status === "retained" && !removed && !expiredRecording;
  const canDelete = !!recording && !removed && !expiredRecording;
  const actions = (
    <div className="no-print flex flex-wrap items-center gap-2 text-sm">
      {res?.status === "done" && <>
        <button type="button" className="secondary-action" disabled={actionBusy} onClick={() => perform(async () => {
          downloadJson(`voiceforensics-${id.slice(0, 8)}.json`, await api.report(id));
        })}>Export JSON</button>
        <button type="button" className="secondary-action" onClick={() => window.print()}>Print report</button>
      </>}
      {canRunRobustness && (
        <Link href={`/robustness/${res.audio_id}`} className="secondary-action">Robustness lab</Link>
      )}
    </div>
  );
  const retention = (
    <div className="space-y-3 text-sm">
      {canDelete && res && <>
        <p className="text-slate-600">{recording?.retain_until ? `Retained until ${new Date(recording.retain_until).toLocaleString()}.` : "Temporary server copy."}</p>
        <button type="button" className="secondary-action text-synthetic" disabled={deleting} onClick={() => deleteRecording(res.audio_id)}>
          {deleting ? "Deleting…" : "Delete my audio now"}
        </button>
      </>}
      {removed && <p role="status" className="text-genuine">Audio deleted from the server.</p>}
      {!removed && expiredRecording && <p role="status">Audio retention expired.</p>}
      {deleteError && <ErrorBox message={deleteError} />}
    </div>
  );

  if (res?.status !== "done") {
    return (
      <div className="space-y-4">
        <h1 className="text-2xl font-semibold">Analysis</h1>
        {error ? (
          <>
            <ErrorBox message={error} />
            <button type="button" className="rounded-md border border-slate-300 px-3 py-1 text-sm"
              onClick={() => { setError(null); setRetry((previous) => previous + 1); }}>
              Check analysis again
            </button>
          </>
        ) : res && terminal(res.status) ? (
          <div className="space-y-3">
            <p role="status">{jobStatus[res.status]}. {res.error}</p>
            {res.recording?.status === "retained" && ["storage_unavailable", "retry_exhausted"].includes(res.error_code ?? "") && (
              <button type="button" disabled={actionBusy} className="primary-action" onClick={() => perform(async () => {
                await api.retry(id);
                setRes(null);
                setRetry((value) => value + 1);
              })}>Retry job</button>
            )}
          </div>
        ) : (
          <p role="status" className="text-slate-600">{res ? jobStatus[res.status] : "Checking analysis…"}{res?.attempts ? ` · attempt ${res.attempts}` : ""}</p>
        )}
        {res && !terminal(res.status) && (
          <button type="button" disabled={actionBusy} className="secondary-action" onClick={() => perform(async () => {
            const cancelled = await api.cancel(id);
            setRes((previous) => previous ? { ...previous, ...cancelled } : previous);
            setRetry((value) => value + 1);
          })}>Cancel analysis</button>
        )}
        {retention}
        {actionError && <ErrorBox message={actionError} />}
        <Link className="inline-link text-sm" href="/workspace">Back to workspace</Link>
      </div>
    );
  }

  const file = store.get(res.audio_id);
  const primary = res.model_assessments.find((m) => m.model_name === res.primary_model) ?? res.model_assessments[0];
  const activeSegments = seg?.analysis_id === id && seg.model_name === (model ?? res.primary_model) ? seg : null;
  const duration = typeof res.provenance?.duration_s === "number"
    ? res.provenance.duration_s : activeSegments?.windows.at(-1)?.end_s ?? 0;
  const qualityFields = {
    duration_s: "Duration (seconds)", rms_dbfs: "RMS level (dBFS)", peak_dbfs: "Peak level (dBFS)",
    clipping_ratio: "Clipped sample fraction", silence_ratio: "Silence fraction",
    leading_silence_s: "Leading silence (seconds)", trailing_silence_s: "Trailing silence (seconds)", bucket: "Quality category",
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <Link className="inline-link text-sm" href="/workspace">Workspace</Link>
          <h1 className="screen-title mt-2">Analysis</h1>
          <p className="screen-intro">{res.scope === "demo" ? "Procedural audio demo" : res.scope ?? "Research"} · {jobStatus[res.status]}</p>
        </div>
        {actions}
      </div>
      {actionError && <ErrorBox message={actionError} />}
      <div className="workstation-grid">
      <div className="space-y-4">
      <Card title="Overall estimate" aside={<span className="font-mono text-xs text-slate-400">{res.processing_ms?.toFixed(0)} ms</span>}>
        <div className="flex flex-wrap items-center gap-6">
          {res.assessment && <AssessmentBadge value={res.assessment} large />}
          <div className="text-sm text-slate-600">
            <p>
              Calibrated P(synthetic) from <span className="font-mono">{res.primary_model}</span>:{" "}
              <span className="font-mono text-slate-900">{res.calibrated_score?.toFixed(3)}</span>
            </p>
            {res.uncertainty && (
              <p>
                Model agreement {(res.uncertainty.agreement * 100).toFixed(0)}%, score spread across models{" "}
                {res.uncertainty.model_spread.toFixed(3)}
              </p>
            )}
          </div>
        </div>
        {primary && res.calibrated_score != null && (
          <div className="mt-4">
            <ScoreBar p={res.calibrated_score} tLow={primary.thresholds.t_low} tHigh={primary.thresholds.t_high} />
          </div>
        )}
        {res.uncertainty && <p className="mt-3 text-sm text-slate-600">{domainStatus[res.uncertainty.domain_status]}</p>}
        {(res.reasons?.length ?? 0) > 0 && <ul className="mt-3 list-disc space-y-1 pl-4 text-sm text-slate-600">
          {res.reasons?.map((reason) => <li key={reason}>{decisionReason[reason] ?? reason}</li>)}
        </ul>}
        {res.uncertainty && <p className="mt-3 text-xs text-slate-500">{res.uncertainty.note}</p>}
        <p className="mt-1 text-xs text-slate-500">{res.disclaimer}</p>
      </Card>

      <Card title="Input quality">
        <Warnings items={res.input_quality_warnings} />
        {res.quality && <details className="mt-3 text-sm text-slate-600">
          <summary className="cursor-pointer">Quality measurements</summary>
          <dl className="mt-2 grid grid-cols-2 gap-2">
            {Object.entries(qualityFields).map(([key, label]) => {
              const value = res.quality?.[key];
              return typeof value === "number" || typeof value === "string" ? <div key={key}>
                <dt className="text-xs text-slate-500">{label}</dt>
                <dd>{typeof value === "number" ? value.toFixed(3) : value.replaceAll("_", " ")}</dd>
              </div> : null;
            })}
          </dl>
        </details>}
      </Card>
      <Card title="Recording">{retention}</Card>
      </div>

      <Card title="Forensic visualizer" aside={
        <select aria-label="Visualizer model" className="rounded border border-slate-300 px-2 py-0.5 text-xs" value={model ?? res.primary_model ?? ""}
          onChange={(e) => { setVisualizerError(null); setModel(e.target.value); }}>
          {res.model_assessments.map((m) => <option key={m.model_name} value={m.model_name}>{m.model_name}</option>)}
        </select>}>
        {file && activeSegments && <Waveform file={file} regions={activeSegments.regions} onTime={setPlayhead} seek={seek} />}
        {!file && (
          <p className="mb-3 text-sm text-slate-500">
            The server does not send audio back. The waveform is shown only in the browser tab that uploaded the file.
          </p>
        )}
        {visualizerError ? <ErrorBox message={visualizerError} /> : !activeSegments && <p role="status">Loading segments…</p>}
        {activeSegments && <div className="mt-4">
          <SegmentTimeline seg={activeSegments} duration={duration} playhead={file ? playhead : null} />
          {file && <label className="mt-3 flex flex-wrap items-center gap-2 text-sm">
            Jump to a model window
            <select className="rounded border border-slate-300 px-2 py-1" value="" onChange={(e) => {
              const row = activeSegments.windows[Number(e.target.value)];
              if (row) setSeek({ seconds: row.start_s });
            }}>
              <option value="">Select a window</option>
              {activeSegments.windows.map((row, index) => <option key={row.index} value={index}>
                {row.start_s.toFixed(2)}–{Math.min(row.end_s, duration).toFixed(2)} s · P(synthetic) {row.p.toFixed(3)}
              </option>)}
            </select>
          </label>}
        </div>}
      </Card>
      </div>

      <Card title="Model comparison">
        <div className="overflow-x-auto">
        <table className="data-table w-full text-left text-sm">
          <thead className="text-xs uppercase text-slate-500">
            <tr><th className="py-1">Model</th><th>Version</th><th>P(synthetic)</th><th>Estimate</th><th>Band</th><th>Latency</th></tr>
          </thead>
          <tbody>
            {res.model_assessments.map((m) => (
              <tr key={m.model_name} className="border-t border-slate-100">
                <td className="py-2 font-mono">{m.model_name}{m.model_name === res.primary_model ? " (primary)" : ""}</td>
                <td className="font-mono text-xs">{m.model_version}</td>
                <td className="font-mono">{m.score.toFixed(3)}</td>
                <td><AssessmentBadge value={m.assessment} /></td>
                <td className="font-mono text-xs">[{m.thresholds.t_low.toFixed(2)}, {m.thresholds.t_high.toFixed(2)}]</td>
                <td className="font-mono text-xs">{m.latency_ms.toFixed(0)} ms / {m.n_windows} win</td>
              </tr>
            ))}
          </tbody>
        </table>
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Temperature-scaled scores; bands and thresholds fixed on validation data. Models can disagree; when they confidently
          disagree the overall estimate is inconclusive.
        </p>
      </Card>
      <Card title="Provenance and report">
        <details className="text-sm">
          <summary className="cursor-pointer">View model bundle hashes and decision policy</summary>
          <pre className="mt-3 max-h-48 overflow-auto rounded bg-slate-50 p-3 text-xs">{JSON.stringify(res.provenance, null, 2)}</pre>
          <p className="mt-2 text-xs text-slate-500">Completed {res.finished_at ? new Date(res.finished_at).toLocaleString() : "at a time unavailable in history"}.</p>
        </details>
        <div className="no-print mt-4 flex flex-wrap items-center gap-3">
          {confirmPurge ? <>
            <p className="text-sm">Delete this analysis and its timeline from your workspace?</p>
            <button type="button" disabled={actionBusy} className="secondary-action text-synthetic" onClick={() => perform(async () => {
              await api.deleteAnalysis(id);
              if (recording?.status !== "retained") store.remove(res.audio_id);
              router.push("/workspace");
            })}>Delete result</button>
            <button type="button" className="secondary-action" onClick={() => setConfirmPurge(false)}>Keep result</button>
          </> : <button type="button" className="secondary-action" onClick={() => setConfirmPurge(true)}>Remove analysis</button>}
        </div>
      </Card>
    </div>
  );
}
