import Link from "next/link";
import { Card } from "@/components/ui";
import benchmark from "@/data/toy-benchmark.json";

const metrics = [
  ["model", "Model"], ["seeds", "Seeds"], ["eer", "EER (%)"], ["auc", "AUROC"],
  ["f1", "F1"], ["ece", "ECE"], ["coverage", "Coverage (%)"], ["selective_risk", "Selective risk (%)"],
] as const;

function MetricTable({ rows, coverage }: { rows: Record<string, string>[]; coverage?: boolean }) {
  const columns = coverage ? metrics : metrics.slice(0, 6);
  return (
    <div className="overflow-x-auto">
      <table className="data-table w-full text-left text-sm">
        <thead className="text-slate-500"><tr>{columns.map(([key, label]) => <th key={key} scope="col">{label}</th>)}</tr></thead>
        <tbody>{rows.map((row) => (
          <tr key={row.model}>
            {columns.map(([key]) => <td key={key} className={key === "model" ? "font-medium" : "whitespace-nowrap font-mono text-xs"}>{row[key]}</td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export default function Research() {
  const compact = benchmark.robustness.filter((row) => row.seed === "1" && row.model === "SVM (LFCC)");
  return (
    <div className="space-y-6">
      <header>
        <p className="scope-label"><span /> Procedural benchmark</p>
        <h1 className="screen-title">Research results</h1>
        <p className="screen-intro">
          Measured on the toy corpus using a speaker-grouped split and seeds {benchmark.seeds.join(", ")}.
          These experiments exercise the research pipeline. Performance on human speech remains unverified.
        </p>
      </header>
      <Card title="Held-out procedural test" aside={<a href="/toy-benchmark.md" download className="inline-link text-sm">Download results</a>}>
        <p className="mb-3 text-sm text-slate-500">Mean ± standard deviation, with 95% intervals across seeds. Thresholds and calibration were fitted on validation.</p>
        <MetricTable rows={benchmark.baselines} coverage />
        <p className="mt-3 text-sm text-slate-600">
          Logistic regression with MFCCs had the lowest mean EER on this procedural split.
          The research report records six paired fusion comparisons whose confidence intervals included zero.
        </p>
      </Card>
      <Card title="Fusion ablations"><MetricTable rows={benchmark.ablation} /></Card>
      <Card title="Robustness across conditions">
        <p className="mb-3 text-sm text-slate-500">
          Seed 1 of the LFCC SVM. Each EER includes its recorded bootstrap confidence interval. The full benchmark includes {benchmark.robustness.length} conditions across models and seeds.
        </p>
        <div className="overflow-x-auto">
          <table className="data-table w-full text-left text-sm">
            <thead className="text-slate-500"><tr><th scope="col">Condition</th><th scope="col">Parameter</th><th scope="col">EER</th><th scope="col">95% interval</th></tr></thead>
            <tbody>{compact.map((row) => (
              <tr key={`${row.transform}/${row.param}`}>
                <td>{row.transform.replaceAll("_", " ")}</td><td>{row.param}</td>
                <td>{(100 * Number(row.eer)).toFixed(1)}%</td>
                <td>{(100 * Number(row.ci_lo)).toFixed(1)}–{(100 * Number(row.ci_hi)).toFixed(1)}%</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </Card>
      <p className="text-sm text-slate-500"><Link href="/models" className="inline-link">View the serving model cards</Link> for each deployed bundle’s training and validation scope.</p>
    </div>
  );
}
