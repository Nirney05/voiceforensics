import Link from "next/link";
import type { Metadata } from "next";
import { ConditionChart } from "@/components/ConditionChart";
import { Icon } from "@/components/icons";
import { IntervalChart, type IntervalRow } from "@/components/IntervalChart";
import { DemoNote, Section } from "@/components/ui";
import benchmark from "@/data/toy-benchmark.json";
import { HOSTED } from "@/lib/api";

export const metadata: Metadata = { title: "Research" };

const metrics = [
  ["model", "Model"], ["eer", "Error rate, EER (%)"], ["auc", "AUROC"],
  ["f1", "F1"], ["ece", "Calibration error"], ["coverage", "Answered (%)"], ["selective_risk", "Wrong when answered (%)"],
] as const;

/** "12.50 ± 0.00 [12.50, 12.50]" -> mean and 95% interval. */
function interval(row: { model: string; eer: string }): IntervalRow {
  const [value, , lo, hi] = row.eer.match(/[\d.]+/g)!.map(Number);
  return { label: row.model, value, lo, hi };
}

function MetricTable({ rows, coverage }: { rows: Record<string, string>[]; coverage?: boolean }) {
  const columns = coverage ? metrics : metrics.slice(0, 5);
  return (
    <details className="mt-6">
      <summary>All measurements</summary>
      <p className="note mt-2">Mean ± standard deviation, with the 95% interval in brackets.</p>
      <div className="mt-3 overflow-x-auto">
        <table className="data">
          <thead><tr>{columns.map(([key, label]) => <th key={key} scope="col">{label}</th>)}</tr></thead>
          <tbody>{rows.map((row) => (
            <tr key={row.model}>{columns.map(([key]) => <td key={key} className="whitespace-nowrap">{row[key]}</td>)}</tr>
          ))}</tbody>
        </table>
      </div>
    </details>
  );
}

export default function Research() {
  const ranked = benchmark.baselines.map(interval).sort((a, b) => a.value - b.value);
  return (
    <>
      <header className="page-head">
        <div>
          <h1 className="page-title">How well does it work?</h1>
          <p className="page-intro">On generated test sounds, the best model has a {ranked[0].value.toFixed(1)}% error rate and the worst {ranked.at(-1)!.value.toFixed(1)}%.
            The test set is tiny, so treat small differences as noise.{!HOSTED && " Performance on human speech hasn’t been established."}</p>
        </div>
        <a href="/toy-benchmark.md" download className="btn btn-quiet"><Icon name="download" />Download results</a>
      </header>
      {HOSTED ? (
        <p className="demo-note">
          <Icon name="info" />
          <span><strong>These are not the models this site runs.</strong> This page compares small demo models on generated test sounds.
            {" "}<Link href="/models" className="link">See the models this site runs</Link></span>
        </p>
      ) : <DemoNote />}

      <Section title="Error rate by model">
        <p className="mb-5 text-ink-2" style={{ maxWidth: "68ch" }}>Lower is better. This is the equal error rate: the setting where a model wrongly flags genuine audio as often as it misses synthetic audio.
          Each dot is the average of {benchmark.seeds.length} training runs and the line is the 95% interval. No line means every run scored the same.</p>
        <IntervalChart rows={ranked} max={60} label="Error rate by model" />
        <MetricTable rows={benchmark.baselines} coverage />
      </Section>

      <Section title="Does combining models help?">
        <p className="mb-5 text-ink-2" style={{ maxWidth: "68ch" }}>Not clearly. Some combinations average a lower error rate, but in all six direct comparisons the difference could be chance.</p>
        <IntervalChart rows={benchmark.ablation.map(interval)} max={60} label="Error rate by combination" />
        <MetricTable rows={benchmark.ablation} />
      </Section>

      <Section title="What happens when the audio gets worse?">
        <p className="mb-5 text-ink-2" style={{ maxWidth: "68ch" }}>The same test sounds after adding noise, echo, compression or phone-line processing. One training run per model. The lines are wide because there are so few clips.</p>
        <ConditionChart rows={benchmark.robustness.filter((row) => row.seed === "1")} />
      </Section>
      <p className="note mt-8"><Link href="/models" className="link">See the models this app runs</Link></p>
    </>
  );
}
