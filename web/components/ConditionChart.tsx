"use client";

import { useState } from "react";
import { paramLabel, transformLabel } from "@/lib/presentation";
import { IntervalChart } from "./IntervalChart";

type Row = { model: string; seed: string; transform: string; param: string; eer: string; ci_lo: string; ci_hi: string };

export function ConditionChart({ rows }: { rows: Row[] }) {
  const models = [...new Set(rows.map((row) => row.model))];
  const [model, setModel] = useState(models[0]);
  return (
    <>
      <label className="small mb-5 flex items-center gap-3">Model
        <select value={model} onChange={(event) => setModel(event.target.value)}>{models.map((name) => <option key={name}>{name}</option>)}</select>
      </label>
      <IntervalChart max={100} label={`Error rate of ${model} by condition`} rows={rows.filter((row) => row.model === model).map((row) => ({
        label: [transformLabel(row.transform), paramLabel(row.param)].filter(Boolean).join(", "),
        value: 100 * Number(row.eer), lo: 100 * Number(row.ci_lo), hi: 100 * Number(row.ci_hi),
      }))} />
    </>
  );
}
