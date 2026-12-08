"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type DragEvent } from "react";
import { useAudioStore } from "@/components/AudioStore";
import { Card, ErrorBox } from "@/components/ui";
import { api } from "@/lib/api";
import { errorMessage } from "@/lib/presentation";
import type { ModelsOut } from "@/lib/types";

const EXTENSIONS = [".wav", ".mp3", ".flac"];

export default function Upload() {
  const router = useRouter();
  const store = useAudioStore();
  const chosen = useRef(false);
  const uploadController = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [consent, setConsent] = useState(false);
  const [acknowledged, setAcknowledged] = useState(false);
  const [explain, setExplain] = useState(false);
  const [retentionChoice, setRetentionChoice] = useState<number | null>(null);
  const [info, setInfo] = useState<ModelsOut | null>(null);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [configurationError, setConfigurationError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stage, setStage] = useState<"upload" | "queue" | "discard" | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [pending, setPending] = useState<{ audioId: string; key: string } | null>(null);
  const [over, setOver] = useState(false);
  const busy = stage !== null;

  useEffect(() => {
    const controller = new AbortController();
    api.models(controller.signal).then(setInfo).catch((e) => {
      if (!controller.signal.aborted) setConfigurationError(errorMessage(e));
    });
    if (new URLSearchParams(window.location.search).get("sample") === "procedural") {
      fetch("/procedural-sample.wav", { signal: controller.signal })
        .then((response) => {
          if (!response.ok) throw new Error("The procedural sample is unavailable.");
          return response.blob();
        }).then((blob) => {
          if (controller.signal.aborted || chosen.current) return;
          const sample = new File([blob], "procedural-sample.wav", { type: "audio/wav" });
          setFile(sample);
          setUrl(URL.createObjectURL(sample));
        }).catch((e) => {
          if (!controller.signal.aborted && !chosen.current) setError(errorMessage(e));
        });
    }
    return () => {
      controller.abort();
      uploadController.current?.abort();
    };
  }, []);

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  const policy = info?.upload_policy;
  const retention = retentionChoice ?? policy?.default_retention_h ?? 0;
  const retentionOptions = [...new Set([0, 1, 24, retention, policy?.max_retention_h ?? 0])]
    .filter((hours) => hours <= (policy?.max_retention_h ?? 0)).sort((a, b) => a - b);
  const selected = info?.models.filter((model) => !excluded.includes(model.name)).map((model) => model.name) ?? [];
  const durationError = policy && duration !== null && (duration < policy.min_duration_s || duration > policy.max_duration_s)
    ? `Choose a recording between ${policy.min_duration_s} and ${policy.max_duration_s} seconds.` : null;
  const ready = file && consent && acknowledged && selected.length > 0 && !durationError && !busy;

  function choose(next: File | undefined) {
    if (!next || busy || pending) return;
    chosen.current = true;
    const message = !EXTENSIONS.some((type) => next.name.toLowerCase().endsWith(type))
      ? "Only WAV, MP3 or FLAC files are accepted."
      : policy && next.size > policy.max_upload_mb * 1024 * 1024
        ? `File is larger than ${policy.max_upload_mb} MiB.` : null;
    setError(message);
    setDuration(null);
    setFile(message ? null : next);
    setUrl(message ? null : URL.createObjectURL(next));
  }

  async function submit() {
    if (!file || !ready) return;
    setError(null);
    let submission = pending;
    setStage(submission ? "queue" : "upload");
    const controller = new AbortController();
    uploadController.current = controller;
    try {
      if (!submission) {
        setProgress(null);
        const up = await api.upload(file, consent, retention, controller.signal, setProgress);
        submission = { audioId: up.audio_id, key: crypto.randomUUID() };
        setPending(submission);
      }
      setStage("queue");
      const job = await api.run(submission.audioId, selected, explain, submission.key);
      store.put(submission.audioId, file);
      router.push(`/analysis/${job.id}`);
    } catch (e) {
      if (!controller.signal.aborted) setError(errorMessage(e));
      setStage(null);
    } finally {
      uploadController.current = null;
    }
  }

  async function discard() {
    if (!pending) return;
    setStage("discard");
    setError(null);
    try {
      await api.deleteAudio(pending.audioId);
      setPending(null);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setStage(null);
    }
  }

  const drop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    choose(event.dataTransfer.files[0]);
  };

  return (
    <div className="space-y-6">
      <header>
        <p className="eyebrow mb-3 text-slate-500">Audio intake</p>
        <h1 className="screen-title">Analyze a recording</h1>
        <p className="screen-intro">Select one recording, choose its retention window, and review the model estimates.</p>
      </header>
      <div className="workstation-grid">
        <div className="space-y-4">
          <Card title="Audio file">
            <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}
              className={`flex flex-col items-center gap-2 rounded-lg border border-dashed p-6 text-center ${over ? "border-genuine bg-genuine-soft" : "border-slate-300 bg-slate-50"}`}>
              <label htmlFor="recording" className="text-sm font-medium">Drop an audio file here or browse</label>
              <input id="recording" type="file" accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac"
                className="w-full max-w-full cursor-pointer rounded text-xs file:mr-3 file:rounded file:border-0 file:bg-slate-200 file:px-3 file:py-2 file:text-slate-900"
                disabled={busy || !!pending} onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
              <p className="text-xs text-slate-500">
                WAV, MP3 or FLAC{policy && ` · ${policy.min_duration_s}–${policy.max_duration_s} s · up to ${policy.max_upload_mb} MiB`}
              </p>
            </div>
            {file && url && (
              <div className="mt-4 space-y-2">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <p className="min-w-0 break-all text-sm"><strong>{file.name}</strong> · {(file.size / 1024).toFixed(0)} KiB{duration !== null && ` · ${duration.toFixed(2)} s (local estimate)`}</p>
                  <button type="button" disabled={busy || !!pending} className="inline-link text-sm disabled:opacity-40" onClick={() => {
                    chosen.current = true; setFile(null); setUrl(null); setDuration(null); setError(null);
                  }}>Remove</button>
                </div>
                <audio key={url} controls src={url} aria-label="Preview selected recording" className="w-full" onLoadedMetadata={(e) => {
                  const seconds = e.currentTarget.duration;
                  if (Number.isFinite(seconds)) setDuration(seconds);
                }} />
              </div>
            )}
          </Card>
          <Card title="Model configuration">
            {configurationError && <ErrorBox message={configurationError} />}
            {!configurationError && !info && <p role="status" className="text-sm text-slate-600">Loading available models…</p>}
            {info && !info.models.length && <ErrorBox message="No analysis models are currently available." />}
            {info && info.models.length > 0 && (
              <fieldset disabled={busy || !!pending} className="space-y-2 text-sm">
                <legend className="sr-only">Models to run</legend>
                {info.models.map((model) => (
                  <label key={model.name} className="flex items-center gap-2">
                    <input type="checkbox" checked={!excluded.includes(model.name)} onChange={(e) => {
                      const checked = e.target.checked;
                      setExcluded((previous) => checked ? previous.filter((name) => name !== model.name) : [...previous, model.name]);
                    }} />
                    {model.name}{model.primary && <span className="text-xs text-slate-500">default primary</span>}
                  </label>
                ))}
                <label className="flex items-center gap-2 border-t border-slate-200 pt-3">
                  <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
                  Compute optional occlusion sensitivity
                </label>
              </fieldset>
            )}
          </Card>
        </div>
        <Card title="Consent and retention">
          <div className="space-y-4">
            <label className="flex items-start gap-3 text-sm">
              <input type="checkbox" checked={consent} disabled={busy || !!pending} onChange={(e) => setConsent(e.target.checked)} className="mt-1" />
              <span>I have the right to submit this recording and permission from the people speaking in it.</span>
            </label>
            <label className="flex items-start gap-3 text-sm">
              <input type="checkbox" checked={acknowledged} disabled={busy || !!pending} onChange={(e) => setAcknowledged(e.target.checked)} className="mt-1" />
              <span>I understand that this is a research estimate and the bundled models were evaluated on procedural audio.</span>
            </label>
            <label className="flex flex-col gap-2 border-t border-slate-200 pt-4 text-sm">
              <span>Keep the audio for</span>
              <select value={retention} disabled={busy || !!pending || !policy} onChange={(e) => setRetentionChoice(Number(e.target.value))} className="rounded border border-slate-300 px-2 py-2">
                {retentionOptions.map((hours) => (
                  <option key={hours} value={hours}>
                    {hours === 0 ? "Delete after analysis" : `${hours} ${hours === 1 ? "hour" : "hours"}`}
                  </option>
                ))}
              </select>
            </label>
            <p className="text-xs text-slate-500">Robustness comparisons require retention. You can delete a retained recording early. <Link className="inline-link" href="/settings/privacy">Privacy settings</Link></p>
            {(error ?? durationError) && <ErrorBox message={error ?? durationError ?? ""} />}
            {stage === "upload" && (
              <div className="flex items-center gap-3">
                <progress aria-label="Upload progress" max={100} value={progress ?? undefined} className="w-full" />
                <button type="button" className="inline-link text-sm" onClick={() => uploadController.current?.abort()}>Cancel upload</button>
              </div>
            )}
            {pending && !busy && <p role="status" className="text-sm text-slate-500">The recording has uploaded. You can retry starting the same analysis or discard the upload.</p>}
            <div className="flex flex-wrap gap-3">
              <button type="button" disabled={!ready} onClick={submit} className="primary-action">
                {stage === "upload" ? "Uploading…" : stage === "queue" ? "Queuing…" : pending ? "Retry analysis" : "Run analysis"}
              </button>
              {pending && !busy && <button type="button" className="secondary-action" onClick={discard}>Discard upload</button>}
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
