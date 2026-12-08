"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { useAudioStore } from "@/components/AudioStore";
import { Icon } from "@/components/icons";
import { SegmentTimeline, TimelineKey } from "@/components/SegmentTimeline";
import { DemoNote, ErrorBox, LABEL, Loading, Scale, Section, Verdict } from "@/components/ui";
import { Waveform } from "@/components/Waveform";
import { api, poll, terminal } from "@/lib/api";
import { downloadJson } from "@/lib/download";
import { decisionReason, domainStatus, errorMessage, jobStatus, modelAbout, modelLabel, verdictLead, when } from "@/lib/presentation";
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
    <div className="no-print flex flex-wrap items-center gap-2">
      {canRunRobustness && <Link href={`/robustness/${res.audio_id}`} className="btn btn-quiet">Stress test</Link>}
      <button type="button" className="btn btn-quiet" onClick={() => window.print()}><Icon name="print" />Print report</button>
      <button type="button" className="btn btn-quiet" disabled={actionBusy} onClick={() => perform(async () => {
        downloadJson(`voiceforensics-${id.slice(0, 8)}.json`, await api.report(id));
      })}><Icon name="download" />Export JSON</button>
    </div>
  );
  const retention = (
    <div className="space-y-3">
      {canDelete && res && <>
        <p className="text-ink-2">{recording?.retain_until ? `Kept on the server until ${when(recording.retain_until)}.` : "A temporary copy is on the server. It’s deleted when the analysis finishes."}</p>
        <button type="button" className="no-print btn btn-danger" disabled={deleting} onClick={() => deleteRecording(res.audio_id)}>
          {deleting ? "Deleting…" : "Delete my audio now"}
        </button>
      </>}
      {removed && <p role="status" className="text-ink-2">Audio deleted from the server.</p>}
      {!removed && expiredRecording && <p role="status" className="text-ink-2">The audio has expired and is no longer available.</p>}
      {deleteError && <ErrorBox message={deleteError} />}
    </div>
  );
  const backLink = <Link className="no-print small inline-flex items-center gap-2 text-ink-2 hover:text-ink" href="/workspace"><Icon name="back" className="h-4 w-4" />My analyses</Link>;

  if (res?.status !== "done") {
    const waiting = !error && !(res && terminal(res.status));
    return (
      <div className="max-w-2xl space-y-6">
        {backLink}
        <h1 className="page-title">{error ? "Couldn’t load this analysis" : waiting ? "Analyzing your recording" : `Analysis ${jobStatus[res!.status].toLowerCase()}`}</h1>
        {error && (
          <>
            <ErrorBox message={error} />
            <button type="button" className="btn btn-quiet" onClick={() => { setError(null); setRetry((previous) => previous + 1); }}>
              Try again
            </button>
          </>
        )}
        {!error && res && terminal(res.status) && (
          <>
            {res.error && <ErrorBox message={res.error} />}
            {res.recording?.status === "retained" && ["storage_unavailable", "retry_exhausted"].includes(res.error_code ?? "") && (
              <button type="button" disabled={actionBusy} className="btn btn-primary" onClick={() => perform(async () => {
                await api.retry(id);
                setRes(null);
                setRetry((value) => value + 1);
              })}>Retry analysis</button>
            )}
          </>
        )}
        {waiting && (
          <div role="status" className="space-y-3">
            <progress aria-label="Analysis in progress" className="w-full" />
            <p className="text-ink-2">{res ? jobStatus[res.status] : "Checking progress"}{res?.attempts && res.attempts > 1 ? `, attempt ${res.attempts}` : ""}. You can leave this page and come back from My analyses.</p>
          </div>
        )}
        {res && !terminal(res.status) && (
          <button type="button" disabled={actionBusy} className="btn btn-quiet" onClick={() => perform(async () => {
            const cancelled = await api.cancel(id);
            setRes((previous) => previous ? { ...previous, ...cancelled } : previous);
            setRetry((value) => value + 1);
          })}>Cancel analysis</button>
        )}
        {retention}
        {actionError && <ErrorBox message={actionError} />}
      </div>
    );
  }

  const file = store.get(res.audio_id);
  const primary = res.model_assessments.find((m) => m.model_name === res.primary_model) ?? res.model_assessments[0];
  const activeSegments = seg?.analysis_id === id && seg.model_name === (model ?? res.primary_model) ? seg : null;
  const duration = typeof res.provenance?.duration_s === "number"
    ? res.provenance.duration_s : activeSegments?.windows.at(-1)?.end_s ?? 0;
  const count = res.model_assessments.length;
  const tally = (Object.keys(LABEL) as (keyof typeof LABEL)[])
    .map((value) => [value, res.model_assessments.filter((m) => m.assessment === value).length] as const).filter(([, n]) => n > 0);
  const agreement = count < 2 ? null : tally.length === 1
    ? `All ${count} models gave the same answer.`
    : `The models are split: ${tally.map(([value, n]) => `${n} ${LABEL[value].toLowerCase()}`).join(", ")}.`;
  const why = [agreement, ...(res.reasons ?? []).map((reason) => reason in decisionReason ? decisionReason[reason] : reason),
    res.uncertainty && domainStatus[res.uncertainty.domain_status]].filter(Boolean);
  const measurements: [string, string, string][] = [
    ["duration_s", "Length", " s"], ["rms_dbfs", "Average level", " dBFS"], ["peak_dbfs", "Peak level", " dBFS"],
    ["silence_ratio", "Silence", "%"], ["clipping_ratio", "Clipped samples", "%"],
    ["leading_silence_s", "Silence at start", " s"], ["trailing_silence_s", "Silence at end", " s"],
  ];

  return (
    <div>
      <div className="mb-10 flex flex-wrap items-center justify-between gap-4">{backLink}{actions}</div>
      {actionError && <div className="mb-6"><ErrorBox message={actionError} /></div>}

      <section className="answer" aria-label="Overall estimate">
        <div>
          <h1 className={res.assessment === "likely_genuine" ? "text-genuine" : res.assessment === "likely_synthetic" ? "text-synthetic" : undefined}>
            {res.assessment ? LABEL[res.assessment] : "No estimate"}
          </h1>
          {res.assessment && <p className="answer-lead">{verdictLead[res.assessment]}</p>}
          {res.scope === "demo" && <div className="mt-6"><DemoNote /></div>}
        </div>
        <div className="answer-why">
          <h2 className="section-title mb-3">Why this answer</h2>
          <ul>{why.map((reason) => <li key={reason}>{reason}</li>)}</ul>
        </div>
      </section>
      {primary && res.calibrated_score != null && (
        <div className="mt-10">
          <Scale large p={res.calibrated_score} tLow={primary.thresholds.t_low} tHigh={primary.thresholds.t_high} />
          <p className="note mt-3">Score from {modelLabel(primary.model_name)}, the main model. The hatched band, {primary.thresholds.t_low.toFixed(2)} to {primary.thresholds.t_high.toFixed(2)}, is where it gives no answer.</p>
        </div>
      )}

      <Section title="Through the recording" aside={
        <label className="small flex items-center gap-3">Show scores from
          <select aria-label="Visualizer model" value={model ?? res.primary_model ?? ""}
            onChange={(e) => { setVisualizerError(null); setModel(e.target.value); }}>
            {res.model_assessments.map((m) => <option key={m.model_name} value={m.model_name}>{modelLabel(m.model_name)}</option>)}
          </select>
        </label>}>
        {visualizerError && <ErrorBox message={visualizerError} />}
        {!visualizerError && !activeSegments && <Loading label="Loading the timeline" rows={4} />}
        {activeSegments && <>
          <div className="display">
            <SegmentTimeline seg={activeSegments} duration={duration} playhead={file ? playhead : null}
              onSeek={file ? (seconds) => setSeek({ seconds }) : undefined} />
            {file && <Waveform detailed file={file} regions={activeSegments.regions} onTime={setPlayhead} seek={seek} />}
          </div>
          {!file && <p className="note mt-3">There’s no waveform or playback here because the server does not send audio back. They only appear in the browser tab that uploaded the file.</p>}
          <TimelineKey seg={activeSegments} />
          {file && activeSegments.windows.length > 1 && <label className="no-print small mt-4 flex flex-wrap items-center gap-3">
            Go to section
            <select value="" onChange={(e) => {
              const row = activeSegments.windows[Number(e.target.value)];
              if (row) setSeek({ seconds: row.start_s });
            }}>
              <option value="">Choose a section</option>
              {activeSegments.windows.map((row, index) => <option key={row.index} value={index}>
                {row.start_s.toFixed(1)} to {Math.min(row.end_s, duration).toFixed(1)} s, score {row.p.toFixed(2)}
              </option>)}
            </select>
          </label>}
        </>}
      </Section>

      <Section title="What each model said">
        <div className="rows">
          {res.model_assessments.map((m) => (
            <div key={m.model_name} className="model-row">
              <div>
                <h3 className="font-semibold">{modelLabel(m.model_name)}{m.model_name === res.primary_model && <span className="font-normal text-ink-3"> (main model)</span>}</h3>
                <p className="small text-ink-2">{modelAbout(m.model_name)}</p>
              </div>
              <Scale p={m.score} tLow={m.thresholds.t_low} tHigh={m.thresholds.t_high} />
              <div><Verdict value={m.assessment} /><p className="small text-ink-2">Score {m.score.toFixed(2)}</p></div>
            </div>
          ))}
        </div>
        <p className="note mt-4">Each model has its own scale, so compare where the marker sits between the colours, not the raw scores.</p>
      </Section>

      <div className="two-col section">
        <section>
          <h2 className="section-title mb-4">Recording quality</h2>
          {res.input_quality_warnings.length
            ? <ul className="list-disc space-y-1 pl-5">{res.input_quality_warnings.map((w) => <li key={w}>{w}</li>)}</ul>
            : <p className="text-ink-2">No problems found.</p>}
          {res.quality && <details className="mt-4">
            <summary>Measurements</summary>
            <dl className="facts mt-4">
              {measurements.map(([key, label, unit]) => {
                const value = res.quality?.[key];
                return typeof value === "number" && <div key={key}><dt>{label}</dt><dd>{(unit === "%" ? value * 100 : value).toFixed(unit === " s" ? 2 : 1)}{unit}</dd></div>;
              })}
            </dl>
          </details>}
        </section>
        <section><h2 className="section-title mb-4">Your audio</h2>{retention}</section>
      </div>

      <Section title="Limits and technical details">
        <div className="space-y-3 text-ink-2" style={{ maxWidth: "72ch" }}>
          <p>{res.disclaimer}</p>
          {res.uncertainty && <p>{res.uncertainty.note}</p>}
        </div>
        <details className="mt-5">
          <summary>Versions, timing and file fingerprints</summary>
          <div className="mt-3 overflow-x-auto">
            <table className="data">
              <thead><tr><th scope="col">Model</th><th scope="col">Version</th><th scope="col">Score</th><th scope="col">Inconclusive band</th><th scope="col">Sections</th><th scope="col">Time</th></tr></thead>
              <tbody>{res.model_assessments.map((m) => (
                <tr key={m.model_name}><td>{m.model_name}</td><td>{m.model_version}</td><td>{m.score.toFixed(3)}</td>
                  <td>{m.thresholds.t_low.toFixed(3)} to {m.thresholds.t_high.toFixed(3)}</td><td>{m.n_windows}</td><td>{m.latency_ms.toFixed(0)} ms</td></tr>
              ))}</tbody>
            </table>
          </div>
          {res.uncertainty && <p className="small mt-3">Model agreement {(res.uncertainty.agreement * 100).toFixed(0)}%, score spread {res.uncertainty.model_spread.toFixed(3)}.</p>}
          <pre className="mt-4 max-h-56 overflow-auto bg-panel p-4">{JSON.stringify(res.provenance, null, 2)}</pre>
          {res.finished_at && <p className="note mt-3">Finished {when(res.finished_at)}{res.processing_ms != null && ` in ${res.processing_ms.toFixed(0)} ms`}.</p>}
        </details>
        <div className="no-print mt-8 flex flex-wrap items-center gap-3">
          {confirmPurge ? <>
            <p className="w-full">Delete this result for good? Export it first if you want a copy.</p>
            <button type="button" disabled={actionBusy} className="btn btn-danger" onClick={() => perform(async () => {
              await api.deleteAnalysis(id);
              if (recording?.status !== "retained") store.remove(res.audio_id);
              router.push("/workspace");
            })}>Delete result</button>
            <button type="button" className="btn btn-quiet" onClick={() => setConfirmPurge(false)}>Keep result</button>
          </> : <button type="button" className="btn btn-quiet" onClick={() => setConfirmPurge(true)}>Remove analysis</button>}
        </div>
      </Section>
    </div>
  );
}
