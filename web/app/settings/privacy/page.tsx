"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useAudioStore } from "@/components/AudioStore";
import { Card, ErrorBox } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { errorMessage } from "@/lib/presentation";
import type { SessionInfo } from "@/lib/types";

export default function Privacy() {
  const store = useAudioStore();
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [ended, setEnded] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    api.session(controller.signal).then(setSession).catch((e) => {
      if (!controller.signal.aborted && !(e instanceof ApiError && e.status === 401)) setError(errorMessage(e));
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });
    return () => controller.abort();
  }, []);

  async function endSession() {
    setBusy(true);
    setError(null);
    try {
      await api.revokeSession();
      store.clear();
      setSession(null);
      setConfirm(false);
      setEnded(true);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="screen-title">Privacy settings</h1>
        <p className="screen-intro">Manage your browser session and decide when to remove recordings and results.</p>
      </header>
      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Browser session">
          {loading ? <p role="status" className="text-sm text-slate-500">Checking session…</p> : (
            <div className="space-y-3 text-sm">
              {session ? (
                <>
                  <p>This session expires {new Date(session.expires_at).toLocaleString()}.</p>
                  {confirm ? (
                    <div className="space-y-3 border-t border-slate-200 pt-3">
                      <p>Ending this session immediately removes access and schedules its recordings and results for deletion. Export any reports you want to keep first.</p>
                      <div className="flex flex-wrap gap-2">
                        <button type="button" disabled={busy} className="secondary-action text-synthetic" onClick={endSession}>{busy ? "Ending…" : "Delete session data"}</button>
                        <button type="button" disabled={busy} className="secondary-action" onClick={() => setConfirm(false)}>Keep session</button>
                      </div>
                    </div>
                  ) : <button type="button" className="secondary-action" onClick={() => setConfirm(true)}>End session</button>}
                </>
              ) : <p role="status">{ended ? "Session ended. Its server data is scheduled for deletion." : "There is no active session in this browser."}</p>}
            </div>
          )}
          {error && <div className="mt-3"><ErrorBox message={error} /></div>}
        </Card>
        <Card title="Recordings and derived results">
          <dl className="space-y-3 text-sm">
            <div><dt className="font-semibold">Recording storage</dt><dd className="text-slate-600">Uploads are encrypted at rest. Temporary recordings are removed after processing, or after a short enqueue window if unused.</dd></div>
            <div><dt className="font-semibold">Retention and deletion</dt><dd className="text-slate-600">Retained recordings expire on the schedule shown in each analysis. Delete audio early or remove individual derived results from the analysis page.</dd></div>
            <div><dt className="font-semibold">Local playback</dt><dd className="text-slate-600">Playback uses your file in this tab’s memory. Reloading clears that copy. The server never streams your upload back.</dd></div>
          </dl>
          <Link href="/workspace" className="inline-link mt-4 inline-block text-sm">Open workspace</Link>
        </Card>
      </div>
    </div>
  );
}
