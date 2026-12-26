"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useAudioStore } from "@/components/AudioStore";
import { ErrorBox, Loading } from "@/components/ui";
import { api, ApiError, HOSTED } from "@/lib/api";
import { errorMessage, when } from "@/lib/presentation";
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
    <>
      <header className="page-head">
        <div>
          <h1 className="page-title">Privacy</h1>
          <p className="page-intro">There are no accounts. Your recordings and results belong to this browser session, and ending it deletes them.</p>
        </div>
      </header>
      <div className="two-col">
        <section>
          <h2 className="section-title mb-4">This session</h2>
          {loading && <Loading label="Checking your session" rows={1} />}
          {!loading && session && (
            <div className="space-y-4">
              <p className="text-ink-2">Active until {when(session.expires_at)}.</p>
              {confirm ? (
                <div className="space-y-4">
                  <p>You’ll lose access to all your recordings and results straight away, and they’ll be deleted from the server. Export any reports you want to keep first.</p>
                  <div className="flex flex-wrap gap-3">
                    <button type="button" disabled={busy} className="btn btn-danger" onClick={endSession}>{busy ? "Deleting…" : "Delete session data"}</button>
                    <button type="button" disabled={busy} className="btn btn-quiet" onClick={() => setConfirm(false)}>Keep session</button>
                  </div>
                </div>
              ) : <button type="button" className="btn btn-danger" onClick={() => setConfirm(true)}>End session</button>}
            </div>
          )}
          {!loading && !session && <p role="status" className="text-ink-2">{ended ? "Session ended. Its server data is scheduled for deletion." : "There’s no active session in this browser, so nothing of yours is stored under it. One starts when you upload a recording."}</p>}
          {error && <div className="mt-4"><ErrorBox message={error} /></div>}
        </section>
        <section>
          <h2 className="section-title mb-4">What happens to your audio</h2>
          <dl className="rows">
            <div><dt className="font-semibold">While it’s stored</dt><dd className="text-ink-2">It’s encrypted. Unless you choose to keep it, it’s deleted after the analysis, or {HOSTED ? "at the next cleanup" : "shortly after upload"} if you never start one.</dd></div>
            <div><dt className="font-semibold">If you keep it</dt><dd className="text-ink-2">It expires at the time shown on the result. You can delete the audio or the result earlier from the same page.{HOSTED && " After it expires nobody can use it, and the encrypted copy is erased the next time anyone uses the site."}</dd></div>
            <div><dt className="font-semibold">When you play it</dt><dd className="text-ink-2">You hear the copy in your browser tab, which is gone once you reload. The server never sends your audio back.</dd></div>
          </dl>
          <p className="mt-5"><Link href="/workspace" className="link">Go to my analyses</Link></p>
        </section>
      </div>
    </>
  );
}
