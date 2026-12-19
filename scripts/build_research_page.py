"""Copy measured procedural benchmark tables into the static research page."""

import csv
import json
import shutil

from vf.config import REPO_ROOT

source = REPO_ROOT / "reports/results/toy"
out = REPO_ROOT / "web/data/toy-benchmark.json"
results = json.loads((source / "results.json").read_text())
if results["profile"] != "toy" or not all(isinstance(seed, int) for seed in results["seeds"]):
    raise ValueError("The bundled frontend expects procedural benchmark results and integer seeds")


def rows(name: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with (source / f"{name}.csv").open(newline="") as stream:
        data = [{key: row[key] for key in columns} for row in csv.DictReader(stream)]
    if not data:
        raise ValueError(f"Missing measured rows in {name}")
    return data


metrics = ("model", "seeds", "eer", "auc", "f1", "ece")
out.write_text(json.dumps({
    "seeds": results["seeds"],
    "corpus_rows": results["audit"]["rows"],
    "baselines": rows("baselines", (*metrics, "coverage", "selective_risk")),
    "ablation": rows("ablation", metrics),
    "robustness": rows("robustness_long", ("model", "seed", "transform", "param", "eer", "ci_lo", "ci_hi")),
}, indent=2) + "\n")

shutil.copyfile(source / "headline.md", REPO_ROOT / "web/public/toy-benchmark.md")
