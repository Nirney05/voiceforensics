"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Icon } from "@/components/icons";
import { ErrorBox, Loading, Verdict } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { errorMessage, jobStatus, when } from "@/lib/presentation";
import type { HistoryItem, SessionInfo, Status } from "@/lib/types";

const pageSize = 20;

function audioStatus({ status, retain_until }: HistoryItem["recording"]) {
  if (status === "retained" && retain_until) return `Audio kept until ${when(retain_until)}`;
  return { temporary: "Audio kept during analysis", retained: "Audio kept", expired: "Audio expired", deleted: "Audio deleted" }[status];
}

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
  const loaded = !error && !loading;
  return (
    <>
      <header className="page-head">
        <div>
          <h1 className="page-title">My analyses</h1>
          <p className="page-intro">Only this browser can open them.{session && ` They’re removed when your session ends on ${when(session.expires_at)}.`}</p>
        </div>
        {loaded && items.length > 0 && (
          <div className="flex flex-wrap items-center gap-3">
            <select aria-label="Filter by status" value={filter} onChange={(e) => setFilter(e.target.value as Status | "all")}>
              <option value="all">All statuses</option>
              {Object.entries(jobStatus).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
            <button type="button" className="btn btn-quiet" onClick={() => navigate(page)}>Refresh</button>
          </div>
        )}
      </header>
      {error && <div className="space-y-4"><ErrorBox message={error} /><button type="button" className="btn btn-quiet" onClick={() => navigate(page)}>Try again</button></div>}
      {!error && loading && <Loading label="Loading your analyses" />}
      {loaded && !items.length && (
        <div className="border-y border-line py-14">
          <h2 className="section-title">{page > 0 ? "No more analyses" : "No analyses yet"}</h2>
          <p className="page-intro mb-6">{page > 0 ? "You’ve reached the end of the list." : "Analyze a recording and its result will be listed here. You can try it with the built-in sample first."}</p>
          {page === 0 && <div className="flex flex-wrap items-center gap-5">
            <Link href="/upload" className="btn btn-primary">Analyze a recording</Link>
            <Link href="/upload?sample=procedural" className="link">Try the sample</Link>
          </div>}
        </div>
      )}
      {loaded && items.length > 0 && visible.length === 0 && <p className="text-ink-2">No analyses on this page have that status.</p>}
      {loaded && visible.length > 0 && (
        <ul className="rows" aria-label="Analyses">
          {visible.map((item) => (
            <li key={item.id} style={{ padding: 0 }}>
              <Link className="history-row" href={`/analysis/${item.id}`}>
                {item.assessment ? <Verdict value={item.assessment} /> : <span className="font-semibold">{jobStatus[item.status]}</span>}
                <span className="wide">{when(item.created_at)}</span>
                <span className="wide small text-ink-2">{audioStatus(item.recording)}</span>
                <Icon name="arrow" className="go" />
              </Link>
            </li>
          ))}
        </ul>
      )}
      {session && loaded && (page > 0 || items.length >= pageSize) && (
        <div className="mt-6 flex gap-3">
          {page > 0 && <button type="button" className="btn btn-quiet" onClick={() => navigate(page - 1)}>Newer</button>}
          {items.length >= pageSize && <button type="button" className="btn btn-quiet" onClick={() => navigate(page + 1)}>Older</button>}
        </div>
      )}
      {session && <p className="note mt-8"><Link className="link" href="/settings/privacy">Manage privacy</Link></p>}
    </>
  );
}
