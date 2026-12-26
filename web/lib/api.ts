import type {
  AnalysisResult, HistoryItem, JobAccepted, JobSummary, ModelsOut, RobustnessOut, Segments, SessionInfo, UploadResponse,
} from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "/api/v1";

/** The public site runs each analysis inside one request and has no always-on worker. */
export const HOSTED = process.env.NEXT_PUBLIC_VF_HOSTED === "1";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store", ...init });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const message = body?.message ?? body?.detail;
    throw new ApiError(res.status, typeof message === "string" ? message : "The service could not process the request.");
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const json = (body: unknown, key: string): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json", "Idempotency-Key": key },
  body: JSON.stringify(body),
});

export const api = {
  models: (signal?: AbortSignal) => req<ModelsOut>("/models", { signal }),
  session: (signal?: AbortSignal) => req<SessionInfo>("/session", { signal }),
  startSession: () => req<SessionInfo>("/session", { method: "POST" }),
  revokeSession: () => req<void>("/session", { method: "DELETE" }),
  history: (offset: number, limit: number, signal?: AbortSignal) =>
    req<HistoryItem[]>(`/analyses?offset=${offset}&limit=${limit}`, { signal }),
  upload: (file: File, consent: boolean, retentionHours: number, signal: AbortSignal, progress: (percent: number) => void) => {
    const body = new FormData();
    body.append("file", file);
    body.append("consent", String(consent));
    body.append("retention_hours", String(retentionHours));
    return new Promise<UploadResponse>((resolve, reject) => {
      signal.throwIfAborted();
      const xhr = new XMLHttpRequest();
      const abort = () => xhr.abort();
      xhr.open("POST", `${API_BASE}/audio/upload`);
      xhr.timeout = 90_000;
      xhr.responseType = "json";
      xhr.withCredentials = true;
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) progress(Math.round(event.loaded / event.total * 100));
      };
      xhr.onloadend = () => signal.removeEventListener("abort", abort);
      xhr.onabort = () => reject(signal.reason);
      xhr.onerror = () => reject(new Error("The upload connection dropped. Try again."));
      xhr.ontimeout = () => reject(new Error("The server did not finish validating the upload in time."));
      xhr.onload = () => {
        if (xhr.status === 201 && xhr.response) resolve(xhr.response as UploadResponse);
        else reject(new ApiError(xhr.status, xhr.response?.message ?? "The server could not accept this upload."));
      };
      signal.addEventListener("abort", abort, { once: true });
      xhr.send(body);
    });
  },
  run: (audioId: string, models: string[], explain: boolean, key: string) =>
    req<JobAccepted>("/analysis/run", json({ audio_id: audioId, models, explain }, key)),
  analysis: (id: string, signal?: AbortSignal) => req<AnalysisResult>(`/analysis/${id}`, { signal }),
  segments: (id: string, model?: string, signal?: AbortSignal) =>
    req<Segments>(`/analysis/${id}/segments${model ? `?model=${encodeURIComponent(model)}` : ""}`, { signal }),
  robustness: (audioId: string, transform: string, param: string, model: string, key: string) =>
    req<JobAccepted>("/robustness/test", json({ audio_id: audioId, transform, param, model }, key)),
  robustnessResult: (id: string, signal?: AbortSignal) => req<RobustnessOut>(`/robustness/${id}`, { signal }),
  cancel: (id: string) => req<JobSummary>(`/jobs/${id}/cancel`, { method: "POST" }),
  retry: (id: string) => req<JobAccepted>(`/jobs/${id}/retry`, { method: "POST" }),
  report: (id: string) => req<Record<string, unknown>>(`/analyses/${id}/report`),
  deleteAnalysis: (id: string) => req<void>(`/analyses/${id}`, { method: "DELETE" }),
  deleteAudio: (id: string) => req<{ audio_deleted: boolean }>(`/audio/${id}`, { method: "DELETE" }),
};

/** A free server sleeps when nobody uses it. Keep asking for up to 4 minutes while it starts. */
export async function modelsWhenAwake(signal: AbortSignal, onWaiting: () => void): Promise<ModelsOut> {
  const until = Date.now() + 4 * 60_000;
  for (;;) {
    try {
      return await api.models(AbortSignal.any([signal, AbortSignal.timeout(20_000)]));
    } catch (error) {
      signal.throwIfAborted();
      const refused = error instanceof ApiError && error.status < 500 && error.status !== 404;
      if (refused || Date.now() > until) throw error;
      onWaiting();
    }
    await new Promise((resolve) => setTimeout(resolve, 4000));
    signal.throwIfAborted();
  }
}

export const terminal = (status: JobSummary["status"]) => status !== "queued" && status !== "running";

export async function poll<T extends { status: JobSummary["status"] }>(
  read: (signal: AbortSignal) => Promise<T>,
  signal: AbortSignal,
): Promise<T> {
  const until = Date.now() + 11 * 60_000;
  let pause = 650;
  while (Date.now() < until) {
    signal.throwIfAborted();
    try {
      const result = await read(AbortSignal.any([signal, AbortSignal.timeout(10_000)]));
      if (terminal(result.status)) return result;
    } catch (error) {
      signal.throwIfAborted();
      if (error instanceof ApiError && ![429, 502, 503, 504].includes(error.status)) throw error;
      if (!(error instanceof ApiError || error instanceof TypeError || error instanceof DOMException)) throw error;
    }
    await new Promise<void>((resolve, reject) => {
      const delay = document.hidden ? Math.max(5000, pause) : pause;
      const abort = () => {
        clearTimeout(timer);
        reject(signal.reason);
      };
      if (signal.aborted) { reject(signal.reason); return; }
      const timer = setTimeout(() => {
        signal.removeEventListener("abort", abort);
        resolve();
      }, delay);
      signal.addEventListener("abort", abort, { once: true });
    });
    pause = Math.min(4000, Math.round(pause * 1.5));
  }
  throw new Error("The analysis has not finished. Check its status in your workspace.");
}
