"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { AssessmentBadge, Card, ErrorBox } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { errorMessage, jobStatus } from "@/lib/presentation";
import type { HistoryItem, SessionInfo, Status } from "@/lib/types";

const pageSize = 20;

export default function Workspace() {
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [filter, setFilter] = useState<Status | "all">("all");
  const [page, setPage] = useState(0);
  const [refresh, setRefresh] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    api.session(controller.signal)
      .then(async (current) => {
        const rows = await api.history(page * pageSize, pageSize, controller.signal);
        if (!controller.signal.aborted) { setSession(current); setItems(rows); }
      }).catch((e) => {
        if (controller.signal.aborted) return;
        if (e instanceof ApiError && e.status === 401) { setSession(null); setItems([]); }
        else setError(errorMessage(e));
      }).finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [page, refresh]);

  function navigate(target: number) {
    setLoading(true);
    setError(null);
    setPage(target);
    setRefresh((value) => value + 1);
  }

  const visible = items.filter((item) => filter === "all" || item.status === filter);
  return (
    <div className="space-y-6">
      <header className="flex flex-wrap justify-between gap-4">
        <div>
          <h1 className="screen-title">Workspace</h1>
          <p className="screen-intro">Open an analysis from this browser session and check its recording retention.</p>
        </div>
        <Link href="/upload" className="primary-action self-start">New analysis <span aria-hidden="true">↗</span></Link>
      </header>
      <Card title="Recent analyses" aside={session && <button type="button" className="inline-link text-xs" onClick={() => navigate(page)}>Refresh</button>}>
        {error && <div className="space-y-3"><ErrorBox message={error} /><button type="button" className="secondary-action" onClick={() => navigate(page)}>Try again</button></div>}
        {!error && loading && <p role="status" className="text-sm text-slate-500">Loading workspace…</p>}
        {!error && !loading && !items.length && <p className="text-sm text-slate-500">No analyses on this page. <Link href="/upload" className="inline-link">Start an analysis</Link>.</p>}
        {!error && !loading && items.length > 0 && (
          <>
            <label className="mb-4 flex items-center gap-3 text-sm">
              Status on this page
              <select className="rounded border border-slate-300 px-2 py-1" value={filter} onChange={(e) => setFilter(e.target.value as Status | "all")}>
                <option value="all">All statuses</option>
                {Object.entries(jobStatus).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
            </label>
            {visible.length === 0 ? <p className="text-sm text-slate-500">No analyses match this filter.</p> : (
              <div className="overflow-x-auto">
                <table className="data-table w-full text-left text-sm">
                  <thead className="text-slate-500"><tr><th scope="col">Submitted</th><th scope="col">Status</th><th scope="col">Estimate</th><th scope="col">Audio</th></tr></thead>
                  <tbody>
                    {visible.map((item) => (
                      <tr key={item.id}>
                        <td><Link className="inline-link" href={`/analysis/${item.id}`}>{new Date(item.created_at).toLocaleString()}</Link></td>
                        <td>{jobStatus[item.status]}</td>
                        <td>{item.assessment ? <AssessmentBadge value={item.assessment} /> : "—"}</td>
                        <td>{item.recording.status === "retained" && item.recording.retain_until
                          ? `Until ${new Date(item.recording.retain_until).toLocaleString()}` :
                          { temporary: "Temporary", retained: "Retained", expired: "Expired", deleted: "Deleted" }[item.recording.status]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
        {session && !error && !loading && (page > 0 || items.length >= pageSize) && (
          <div className="mt-4 flex gap-4 text-sm">
            {page > 0 && <button type="button" className="inline-link" onClick={() => navigate(page - 1)}>Newer</button>}
            {items.length >= pageSize && <button type="button" className="inline-link" onClick={() => navigate(page + 1)}>Older</button>}
          </div>
        )}
      </Card>
      {session && <p className="text-sm text-slate-500">Browser session expires {new Date(session.expires_at).toLocaleString()}. <Link className="inline-link" href="/settings/privacy">Manage privacy</Link></p>}
    </div>
  );
}
