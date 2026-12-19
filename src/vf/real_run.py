"""Laptop-sized real-speech run: `vf real-run --stage pilot|train|evaluate|robustness|report|register`.

`vf reproduce --profile asvspoof2019` stays the full protocol. This run trains fewer models and seeds, and runs the
robustness suite on a fixed stratified test subset. Rules that do not change:

* training, calibration and model choice use train and dev only;
* `train` freezes the choice in selection.json, and every later stage refuses checkpoints that differ from it;
* each test access goes through TestGuard and is logged.

Every stage is resumable: finished runs and evaluations are reused only if checkpoint and split are unchanged.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from vf.config import Config, load_config, resolve
from vf.data.datasets import WaveStore
from vf.data.splits import SplitMeta, load_split, save_split, split_hash
from vf.eval.evaluate import evaluate_run, safe_filename, score_df, stratified_subset
from vf.eval.robustness import Transform, default_suite
from vf.inference import RunArtifacts, Scorer
from vf.models.wavlm import DEFAULT_REVISION
from vf.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    config: str
    overrides: tuple[str, ...] = ()
    ssl: bool = False
    neural: bool = True
    single_seed: bool = False  # ablations train one seed to keep the laptop run bounded


MODELS = (
    ModelSpec("lr_lfcc", "Logistic regression (LFCC)", "configs/experiments/EXP-010.yaml",
              ("model.params.kind=lr", "model.feature=lfcc"), neural=False),
    ModelSpec("lfcc_lcnn", "LFCC-LCNN", "configs/experiments/EXP-001.yaml"),
    # F-004 ablation: label-blind training augmentation. No mp3: it costs about 0.3 s per segment on this CPU.
    ModelSpec("lfcc_lcnn_aug", "LFCC-LCNN + augmentation", "configs/experiments/EXP-001.yaml",
              ("augment.enabled=true", "augment.p=0.3",
               "augment.ops=[noise,rawboost,gain,mild_filter,band_limit]"), single_seed=True),
    ModelSpec("wavlm_frozen_mlp", "WavLM frozen + MLP", "configs/experiments/EXP-002.yaml", ssl=True),
    ModelSpec("fusion_concat", "Fusion (concat)", "configs/experiments/EXP-003.yaml", ssl=True),
)
SINGLE_BRANCHES = ("lfcc_lcnn", "wavlm_frozen_mlp")
METRICS = ["eer", "auc", "f1", "ece", "coverage", "selective_risk"]


@dataclass(frozen=True)
class RealRun:
    base: tuple[str, ...] = ("configs/data/asvspoof2019_la.yaml",)
    split: str = "official/official"
    seeds: tuple[int, ...] = (1, 2, 3)
    subset: int = 2000
    n_boot: int = 300
    out: str = "reports/results/asvspoof2019-laptop"
    registry: str = "models/registry-asvspoof2019.yaml"
    dataset: str = "ASVspoof 2019 LA"
    ssl: tuple[str, ...] = (f"model.ssl_revision={DEFAULT_REVISION}",)
    overrides: tuple[str, ...] = ()
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    @property
    def out_dir(self) -> Path:
        p = resolve(self.out)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def config(self, m: ModelSpec, *extra: str) -> Config:
        ov = [*self.overrides, f"experiment.split={self.split}", f"experiment.name={m.name}", *m.overrides,
              *(self.ssl if m.ssl else ()), *extra]
        return load_config(*self.base, m.config, overrides=ov)

    def model_seeds(self, m: ModelSpec) -> tuple[int, ...]:
        return self.seeds if m.neural and not m.single_seed else self.seeds[:1]

    def run_dir(self, m: ModelSpec, seed: int) -> Path:
        cfg = self.config(m)
        return resolve(cfg.paths.runs_dir) / cfg.experiment.id / m.name / f"seed{seed}"


def _write_json(path: Path, obj: Any) -> None:
    """Write through a temporary file, so an interrupted stage never leaves a half-written result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- pilot (train and dev only)
def pilot(r: RealRun, n_clips: int = 3000, n_score: int = 200) -> Path:
    """Time every model on a small train/dev split. The pilot split contains no test rows."""
    from vf.train.run import run_experiment

    cfg = r.config(MODELS[0])
    splits_dir = resolve(cfg.paths.splits_dir)
    df, _ = load_split(splits_dir, r.split)
    pool = df[df["split"].isin(["train", "val"])]
    small = pd.concat([stratified_subset(g, round(n_clips * len(g) / len(pool))) for _, g in pool.groupby("split")])
    small = small.assign(fold="pilot").reset_index(drop=True)
    save_split(small, SplitMeta("pilot", "pilot", 0, split_hash(small), {"n_clips": n_clips}), splits_dir)

    rows = []
    clips = stratified_subset(small[small["split"] == "val"], n_score)
    runs_dir = f"paths.runs_dir={cfg.paths.runs_dir}-pilot"
    for m in MODELS:
        c = r.config(m, "experiment.split=pilot/pilot", runs_dir)
        if r.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        summary = run_experiment(c, list(r.seeds[:1]), r.device)
        total = time.perf_counter() - t0
        run = Path(summary["runs"][0]["run_dir"])
        art = RunArtifacts.load(run)
        store = WaveStore(small, resolve(c.paths.audio_root), c.audio)  # no disk cache: time decoding too
        t0 = time.perf_counter()
        scorer = Scorer(run, device=r.device)
        score_df(scorer, clips.iloc[:1], store)  # loads the encoder, which must not count as scoring time
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        score_df(scorer, clips, store)
        score_s = (time.perf_counter() - t0) / len(clips)
        rows.append({"model": m.name, "train_total_s": total, "epochs": len(art.extra.get("history", [])),
                     "val_eer": art.val_metrics["val_eer"], "load_s": load_s, "score_s_per_clip": score_s,
                     "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if r.device.startswith("cuda") else None})
        log.info("pilot %s", rows[-1])
    out = r.out_dir / "pilot.json"
    _write_json(out, {"n_clips": len(small), "full_clips": df["split"].value_counts().to_dict(), "device": r.device,
                      "models": rows})
    return out


# ---------------------------------------------------------------- train and freeze
def train(r: RealRun) -> Path:
    from vf.train.run import run_experiment

    path = r.out_dir / "selection.json"
    if any((r.out_dir / "evals").glob("*.json")):
        _selection(r)
        log.info("test results exist, so the trained models stay frozen; use a new output folder to retrain")
        return path
    entries: dict[str, Any] = {}
    for m in MODELS:
        seeds = r.model_seeds(m)
        run_experiment(r.config(m), list(seeds), r.device, resume=True)
        arts = {s: RunArtifacts.load(r.run_dir(m, s)) for s in seeds}
        entries[m.name] = {"mean_val_eer": float(np.mean([a.val_metrics["val_eer"] for a in arts.values()])),
                           "runs": {str(s): {"val_eer": a.val_metrics["val_eer"], "split_hash": a.split_hash,
                                             "checkpoint_sha256": a.checkpoint_sha256} for s, a in arts.items()}}
    primary = min(entries, key=lambda n: entries[n]["mean_val_eer"])
    _write_json(path, {"split": r.split, "selected_on": "val", "primary": primary, "models": entries})
    log.info("primary model (lowest mean dev EER): %s", primary)
    return path


def _selection(r: RealRun) -> dict[str, Any]:
    path = r.out_dir / "selection.json"
    if not path.exists():
        raise SystemExit("Run the train stage first: the test set stays closed until the selection is frozen.")
    sel = _read_json(path)
    for m in MODELS:
        for s in r.model_seeds(m):
            frozen = sel["models"][m.name]["runs"].get(str(s))
            if frozen is None or RunArtifacts.load(r.run_dir(m, s)).checkpoint_sha256 != frozen["checkpoint_sha256"]:
                raise SystemExit(f"{m.name} seed {s} differs from selection.json. Run the train stage again.")
    return sel


# ---------------------------------------------------------------- locked evaluation
@contextmanager
def _unlocked() -> Iterator[None]:
    before = os.environ.get("VF_LOCKED_EVAL")
    os.environ["VF_LOCKED_EVAL"] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("VF_LOCKED_EVAL", None)
        else:
            os.environ["VF_LOCKED_EVAL"] = before


def _scores_path(r: RealRun, m: ModelSpec, seed: int) -> Path:
    return r.out_dir / "scores" / f"{m.name}_s{seed}.parquet"


def _eval_path(r: RealRun, m: ModelSpec, seed: int, transform: Transform | None) -> Path:
    return r.out_dir / "evals" / f"{safe_filename(f'{m.name}_s{seed}_' + (transform.key if transform else 'full'))}.json"


def _eval_key(r: RealRun, m: ModelSpec, seed: int, subset: int | None) -> dict[str, Any]:
    art = RunArtifacts.load(r.run_dir(m, seed))
    return {"checkpoint_sha256": art.checkpoint_sha256, "split_hash": art.split_hash, "subset": subset, "n_boot": r.n_boot}


def _saved(r: RealRun, m: ModelSpec, seed: int, transform: Transform | None = None,
           subset: int | None = None) -> dict[str, Any] | None:
    """The finished result for exactly this checkpoint, split and setting, or None."""
    path = _eval_path(r, m, seed, transform)
    if not path.exists() or (transform is None and not _scores_path(r, m, seed).exists()):
        return None
    done = _read_json(path)
    return done["result"] if done["key"] == _eval_key(r, m, seed, subset) else None


def _evaluate(r: RealRun, m: ModelSpec, seed: int, transform: Transform | None = None,
              subset: int | None = None) -> None:
    if _saved(r, m, seed, transform, subset) is not None:
        return
    run, path, scores = r.run_dir(m, seed), _eval_path(r, m, seed, transform), _scores_path(r, m, seed)
    t0 = time.perf_counter()
    with _unlocked():
        res = evaluate_run(run, r.split, "test", transform, r.n_boot, allow_repeat=True, device=r.device, subset=subset,
                           reason="vf real-run: no completed result saved for this checkpoint and condition")
    clip_scores = res.pop("_scores")
    if transform is None:
        scores.parent.mkdir(parents=True, exist_ok=True)
        clip_scores.to_parquet(scores)
    res["run"] = run.name
    _write_json(path, {"key": _eval_key(r, m, seed, subset), "result": res})
    log.info("%s: EER %.4f in %.0f s", path.stem, res["slices"]["all_core"]["eer"], time.perf_counter() - t0)


def evaluate(r: RealRun) -> None:
    _selection(r)
    for m in MODELS:
        for s in r.model_seeds(m):
            _evaluate(r, m, s)


def robustness(r: RealRun) -> None:
    _selection(r)
    for m in MODELS:
        if m.neural:
            for t in default_suite():
                _evaluate(r, m, r.seeds[0], t, r.subset)


# ---------------------------------------------------------------- report
def _fusion_tests(r: RealRun, sel: dict[str, Any]) -> list[dict[str, Any]]:
    """Paired test of fusion against the single branch with the lower dev EER, per seed."""
    from vf.eval.metrics import eer
    from vf.eval.stats import paired_bootstrap

    by_name = {m.name: m for m in MODELS}
    rows = []
    for s in r.seeds:
        ref = min(SINGLE_BRANCHES, key=lambda n: sel["models"][n]["runs"][str(s)]["val_eer"])
        a = pd.read_parquet(_scores_path(r, by_name[ref], s)).set_index("audio_id")
        b = pd.read_parquet(_scores_path(r, by_name["fusion_concat"], s)).set_index("audio_id").loc[a.index]
        t = paired_bootstrap(lambda p, y: eer(p, y)[0], a["p"].to_numpy(), b["p"].to_numpy(), a["label"].to_numpy(),
                             r.n_boot, seed=s, groups=a["speaker_id"].to_numpy())
        rows.append({"seed": s, "fusion vs": by_name[ref].label, "delta_eer": round(t["delta"], 4),
                     "ci_lo": round(t["ci_lo"], 4), "ci_hi": round(t["ci_hi"], 4), "p_bootstrap": round(t["p_value"], 4)})
    return rows


def report(r: RealRun) -> Path:
    from vf.eval import report as tables
    from vf.reproduce import _row

    sel = _selection(r)
    rows, attacks = [], []
    n_test = 0
    for m in MODELS:
        for s in r.model_seeds(m):
            res = _saved(r, m, s)
            if res is None:
                raise SystemExit(f"Run the evaluate stage first: no matching result for {m.name} seed {s}.")
            n_test = res["n_clips"]
            rows.append(_row(m.label, s, res))
            attacks += [{"attack": g["generator_id"], "family": g["family"], "model": m.label, "eer": g["eer"]}
                        for g in res["per_generator"]]
    main = tables.seed_table(rows, METRICS, pct=("eer", "coverage", "selective_risk"))
    per_attack = pd.DataFrame(attacks).pivot_table(index=["attack", "family"], columns="model", values="eer", sort=False)
    per_attack = (100 * per_attack).round(2).reset_index()
    df, _ = load_split(resolve(r.config(MODELS[0]).paths.splits_dir), r.split)
    seen = set(df.loc[df["split"].isin(["train", "val"]) & (df["label"] == 1), "generator_id"])
    per_attack.insert(2, "in train/dev", ["yes" if a in seen else "no" for a in per_attack["attack"]])
    tests = _fusion_tests(r, sel)

    rob_rows = []
    conditions = [(m, t) for m in MODELS if m.neural for t in default_suite()]
    if any(_eval_path(r, m, r.seeds[0], t).exists() for m, t in conditions):
        for m, t in conditions:
            res = _saved(r, m, r.seeds[0], t, r.subset)
            if res is None:
                raise SystemExit(f"Finish the robustness stage with --subset {r.subset}: no matching result for "
                                 f"{m.name}, {t.key}.")
            s_ = res["slices"]["all_core"]
            rob_rows.append({"model": m.label, "category": t.category, "transform": t.name, "param": t.param,
                             "n": res["n_clips"], "eer": s_["eer"], "ci_lo": s_["eer_ci"]["ci_lo"],
                             "ci_hi": s_["eer_ci"]["ci_hi"]})
    labels = {m.name: m.label for m in MODELS}
    md = [f"# VoiceForensics results: {r.dataset}", "",
          f"Split `{r.split}`, {n_test:,} test clips. Seeds: {list(r.seeds)} for neural models, {r.seeds[0]} for logistic "
          "regression and the augmented LCNN. Thresholds, calibration and abstention bands were fixed on dev.",
          f"Primary model, chosen by mean dev EER before any test access: **{labels[sel['primary']]}**.", "",
          "## Test results", "", tables.markdown_table(main), "",
          "EER, coverage and selective risk in %. Mean ± std [95% t-CI] over seeds.", "",
          "## EER by attack (%)", "", tables.markdown_table(per_attack), "",
          "Each attack against all genuine test clips, averaged over seeds.", "",
          "## Fusion against the better single branch", "", tables.markdown_table(pd.DataFrame(tests)), "",
          "A negative delta favours fusion.", ""]
    if rob_rows:
        rob = pd.DataFrame(rob_rows)
        rob.to_csv(r.out_dir / "robustness.csv", index=False)
        wide = rob.assign(condition=rob["transform"] + " " + rob["param"]).pivot_table(
            index="condition", columns="model", values="eer", sort=False)
        md += ["## Robustness (EER %)", "", tables.markdown_table((100 * wide).round(2).reset_index()), "",
               f"Seed {r.seeds[0]}, fixed stratified subset of {rob['n'].iloc[0]:,} test clips. Compare conditions with "
               "`clean` in this table, not with the full test results. Intervals are in `robustness.csv`.", ""]
    _write_json(r.out_dir / "results.json", {"dataset": r.dataset, "split": r.split, "n_test": n_test, "primary": sel["primary"],
                                             "rows": rows, "per_attack": per_attack.to_dict("records"),
                                             "fusion_tests": tests, "robustness": rob_rows})
    path = r.out_dir / "headline.md"
    path.write_text("\n".join(md), encoding="utf-8")
    log.info("report -> %s", path)
    return path


# ---------------------------------------------------------------- serving registry
def register(r: RealRun) -> Path:
    """Register the first seed of every model for the `research` serving profile."""
    import yaml

    from vf.utils.repro import sha256_file

    sel = _selection(r)
    entries = []
    for m in MODELS:
        run = r.run_dir(m, r.seeds[0])
        Scorer(run)  # verifies the checkpoint hash and that the model loads
        where = run.relative_to(resolve(".")).as_posix() if run.is_relative_to(resolve(".")) else run.as_posix()
        entries.append({"name": m.name, "version": f"{Path(r.out).name}-seed{r.seeds[0]}", "run_dir": where,
                        "primary": m.name == sel["primary"], "scope": "research",
                        "checkpoint_sha256": sel["models"][m.name]["runs"][str(r.seeds[0])]["checkpoint_sha256"],
                        "run_sha256": sha256_file(run / "run.json"), "trained_on": f"{r.dataset} ({r.split})",
                        "note": "Research model. Not validated on recordings outside this dataset."})
    path = resolve(r.registry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"models": entries}, sort_keys=False), encoding="utf-8")
    return path


STAGES = {"pilot": pilot, "train": train, "evaluate": evaluate, "robustness": robustness, "report": report,
          "register": register}
