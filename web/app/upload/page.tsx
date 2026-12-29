"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type DragEvent } from "react";
import { useAudioStore } from "@/components/AudioStore";
import { Icon } from "@/components/icons";
import { ErrorBox } from "@/components/ui";
import { Waveform } from "@/components/Waveform";
import { api, HOSTED, modelsWhenAwake } from "@/lib/api";
import { errorMessage, modelAbout, modelLabel } from "@/lib/presentation";
import { SAMPLE } from "@/lib/samples";
import type { ModelsOut } from "@/lib/types";

const EXTENSIONS = [".wav", ".mp3", ".flac"];

export default function Upload() {
  const router = useRouter();
  const store = useAudioStore();
  const chosen = useRef(false);
  const uploadController = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [consent, setConsent] = useState(false);
  const [acknowledged, setAcknowledged] = useState(false);
  const [explain, setExplain] = useState(false);
  const [retentionChoice, setRetentionChoice] = useState<number | null>(null);
  const [info, setInfo] = useState<ModelsOut | null>(null);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [waking, setWaking] = useState(false);
  const [configurationError, setConfigurationError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stage, setStage] = useState<"upload" | "queue" | "discard" | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [pending, setPending] = useState<{ audioId: string; key: string } | null>(null);
  const [over, setOver] = useState(false);
  const busy = stage !== null;
  const locked = busy || !!pending;

  useEffect(() => {
    const controller = new AbortController();
    modelsWhenAwake(controller.signal, () => setWaking(true)).then(setInfo).catch((e) => {
      if (!controller.signal.aborted) setConfigurationError(errorMessage(e));
    });
    if (new URLSearchParams(window.location.search).has("sample")) {
      fetch(`/${SAMPLE.file}`, { signal: controller.signal })
        .then((response) => {
          if (!response.ok) throw new Error("The sample is unavailable.");
          return response.blob();
        }).then((blob) => {
          if (controller.signal.aborted || chosen.current) return;
          setFile(new File([blob], SAMPLE.file, { type: "audio/flac" }));
        }).catch((e) => {
          if (!controller.signal.aborted && !chosen.current) setError(errorMessage(e));
        });
    }
    return () => {
      controller.abort();
      uploadController.current?.abort();
    };
  }, []);

  const policy = info?.upload_policy;
  const demo = info?.models.some((model) => model.scope === "demo") ?? false;
  const retention = retentionChoice ?? policy?.default_retention_h ?? 0;
  const retentionOptions = [...new Set([0, 1, 24, retention, policy?.max_retention_h ?? 0])]
    .filter((hours) => hours <= (policy?.max_retention_h ?? 0)).sort((a, b) => a - b);
  const selected = info?.models.filter((model) => !excluded.includes(model.name)).map((model) => model.name) ?? [];
  const durationError = policy && duration !== null && (duration < policy.min_duration_s || duration > policy.max_duration_s)
    ? `This recording is ${duration.toFixed(1)} seconds long. Choose one between ${policy.min_duration_s} and ${policy.max_duration_s} seconds.` : null;
  const steps: [string, boolean][] = [
    ["Choose a recording", !!file && !durationError],
    ["Tick both confirmations", consent && acknowledged],
    [selected.length ? `${selected.length} ${selected.length === 1 ? "model" : "models"} selected` : "Select at least one model", selected.length > 0],
  ];
  const ready = steps.every(([, done]) => done) && !busy;

  function choose(next: File | undefined) {
    if (!next || locked) return;
    chosen.current = true;
    const message = !EXTENSIONS.some((type) => next.name.toLowerCase().endsWith(type))
      ? `${next.name} isn’t supported. Choose a WAV, MP3 or FLAC file.`
      : policy && next.size > policy.max_upload_mb * 1024 * 1024
        ? `${next.name} is too big. Choose a file up to ${policy.max_upload_mb} MB.` : null;
    setError(message);
    setDuration(null);
    setFile(message ? null : next);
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
    <div className="intake">
      <div>
        <h1 className="page-title mb-8">Analyze a recording</h1>
        {file ? (
          <div>
            <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
              <p className="min-w-0 break-all"><strong>{file.name}</strong> <span className="text-ink-3">{(file.size / 1024).toFixed(0)} KB</span></p>
              <button type="button" disabled={locked} className="link small" onClick={() => {
                chosen.current = true; setFile(null); setDuration(null); setError(null);
              }}>Choose a different file</button>
            </div>
            <div className="display"><Waveform file={file} onDuration={setDuration} /></div>
          </div>
        ) : (
          <div className={over ? "drop over" : "drop"} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}>
            <Icon name="upload" />
            <label htmlFor="recording" className="text-lg font-semibold">Drop an audio file here, or click to browse</label>
            <p className="small text-ink-2">
              WAV, MP3 or FLAC{policy && `, ${policy.min_duration_s} to ${policy.max_duration_s} seconds, up to ${policy.max_upload_mb} MB`}
            </p>
            <input id="recording" type="file" accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac" disabled={locked}
              onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
          </div>
        )}
        {(error ?? durationError) && <div className="mt-4"><ErrorBox message={error ?? durationError ?? ""} /></div>}

        <section className="section">
          <h2 className="section-title mb-4">Before you start</h2>
          <div className="space-y-4">
            <label className="check">
              <input type="checkbox" checked={consent} disabled={locked} onChange={(e) => setConsent(e.target.checked)} />
              <span>I have the right to submit this recording and permission from the people speaking in it.</span>
            </label>
            <label className="check">
              <input type="checkbox" checked={acknowledged} disabled={locked} onChange={(e) => setAcknowledged(e.target.checked)} />
              <span>I understand that the result is a research estimate, not proof{demo && ", and that these demo models were tested on generated sounds, not human voices"}.</span>
            </label>
          </div>
        </section>

        <section className="section">
          <h2 className="section-title mb-4">Options</h2>
          <label className="field max-w-xs">
            <span>Keep the audio for</span>
            <select value={retention} disabled={locked || !policy} onChange={(e) => setRetentionChoice(Number(e.target.value))}>
              {retentionOptions.map((hours) => (
                <option key={hours} value={hours}>{hours === 0 ? "Delete after analysis" : `${hours} ${hours === 1 ? "hour" : "hours"}`}</option>
              ))}
            </select>
          </label>
          <p className="note mt-2">Keep it for an hour or more if you want to stress test the result afterwards. You can delete it early at any time.</p>
          {waking && !info && !configurationError && (
            <p className="note mt-4" role="status">The analysis server was asleep and is starting. This usually takes a minute or two.</p>
          )}
          {configurationError && <div className="mt-4"><ErrorBox message={configurationError} /></div>}
          {info && !info.models.length && <div className="mt-4"><ErrorBox message="No analysis models are currently available." /></div>}
          {info && info.models.length > 0 && (
            <details className="mt-6">
              <summary>Choose models</summary>
              <fieldset disabled={locked} className="mt-4 space-y-4">
                <legend className="sr-only">Models to run</legend>
                {info.models.map((model) => (
                  <label key={model.name} className="check">
                    <input type="checkbox" checked={!excluded.includes(model.name)} onChange={(e) => {
                      const checked = e.target.checked;
                      setExcluded((previous) => checked ? previous.filter((name) => name !== model.name) : [...previous, model.name]);
                    }} />
                    <span><strong>{modelLabel(model.name)}</strong>{model.primary && " (main model)"}<br /><span className="small text-ink-2">{modelAbout(model.name)}</span></span>
                  </label>
                ))}
                {!HOSTED && <label className="check border-t border-line pt-4">
                  <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
                  <span>Also show which parts affect the score most<br /><span className="small text-ink-2">Silences each part in turn (occlusion). Takes longer.</span></span>
                </label>}
              </fieldset>
            </details>
          )}
        </section>
      </div>

      <aside className="intake-side" aria-label="Run analysis">
        <ul className="todo mb-5">
          {steps.map(([label, done], index) => (
            <li key={index} className={done ? "done" : undefined}><Icon name={done ? "done" : "open"} />{label}<span className="sr-only">{done ? " (done)" : " (to do)"}</span></li>
          ))}
        </ul>
        <button type="button" disabled={!ready} onClick={submit} className="btn btn-primary w-full">
          {stage === "upload" ? "Uploading…" : stage === "queue" ? (HOSTED ? "Analyzing…" : "Starting…") : pending ? "Retry analysis" : "Run analysis"}
        </button>
        {stage === "upload" && (
          <div className="mt-4 space-y-2">
            <progress aria-label="Upload progress" max={100} value={progress ?? undefined} className="w-full" />
            <button type="button" className="link small" onClick={() => uploadController.current?.abort()}>Cancel upload</button>
          </div>
        )}
        {HOSTED && stage === "queue" && <p role="status" className="small mt-4 text-ink-2">This can take a minute. Keep this page open.</p>}
        {pending && !busy && (
          <div className="mt-4 space-y-3">
            <p role="status" className="small text-ink-2">Your recording has uploaded, but the analysis hasn’t started. Try again, or discard the upload.</p>
            <button type="button" className="btn btn-quiet w-full" onClick={discard}>Discard upload</button>
          </div>
        )}
        <p className="note mt-4">{retention === 0 ? "Your recording is deleted when the analysis finishes." : `Your recording is kept for ${retention} ${retention === 1 ? "hour" : "hours"}.`} <Link className="link" href="/settings/privacy">Privacy</Link></p>
      </aside>
    </div>
  );
}
