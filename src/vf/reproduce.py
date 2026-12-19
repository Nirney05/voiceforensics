"""One command from manifest to headline tables: `vf reproduce --profile toy|asvspoof2019`.

Order follows rule 6: data & splits -> leakage + audit -> classical -> CNN / LCNN -> frozen WavLM ->
fusion -> locked test evaluation (once per final model, logged) -> robustness -> calibration /
abstention / OOD -> explainability -> statistics -> report. Selection never touches test.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from vf.config import Config, load_config, resolve
from vf.models.wavlm import DEFAULT_REVISION
from vf.utils.logging import get_logger

log = get_logger(__name__)

PROFILES: dict[str, dict[str, Any]] = {
    "toy": {"base": ["configs/toy_smoke.yaml"], "builder": "toy", "root": "data/raw/toy",
            "manifest": "data/manifests/toy.parquet", "split": "speaker/default",
            "ssl": ["model.ssl_checkpoint=tiny-random:0"], "seeds": [1, 2, 3], "fold_seeds": [1, 2],
            "banner": "TOY SMOKE DATA - procedurally generated, no human speech. These numbers test the "
                      "pipeline; they are NOT detection results and must not be quoted as such."},
    "asvspoof2019": {"base": ["configs/data/asvspoof2019_la.yaml"], "builder": "asvspoof2019_la",
                     "root": "data/raw/LA", "manifest": "data/manifests/asvspoof2019_la.parquet",
                     "split": "official/official", "ssl": [f"model.ssl_revision={DEFAULT_REVISION}"],
                     "seeds": [1, 2, 3, 4, 5], "fold_seeds": [1, 2, 3],
                     "banner": "ASVspoof 2019 LA, official partitions; thresholds and calibration from dev."},
}

ABLATION = [("A", "LFCC-LCNN only", "EXP-001"), ("B", "WavLM (frozen) only", "EXP-002"),
            ("C", "Concatenation", "EXP-003"), ("D", "Late fusion", "EXP-004"), ("E", "Gated fusion", "EXP-020")]
CLASSICAL = [(k, f) for f in ("mfcc", "lfcc", "cqcc") for k in ("lr", "rf", "svm")]


def _cfg(P: dict[str, Any], *extra: str, overrides: list[str] | None = None, split: str | None = None) -> Config:
    ov = list(overrides or [])
    if split:
        ov.append(f"experiment.split={split}")
    return load_config(*P["base"], *extra, overrides=ov)


def _run_dir(cfg: Config, exp: str, name: str, seed: int) -> Path:
    return resolve(cfg.paths.runs_dir) / exp / name / f"seed{seed}"


def _reference_branch(cfg: Config, seed: int) -> str:
    from vf.inference import RunArtifacts

    branches = {"lfcc_lcnn": "EXP-001", "wavlm_frozen_mlp": "EXP-002"}
    return min(branches, key=lambda name: RunArtifacts.load(_run_dir(cfg, branches[name], name, seed)).val_metrics["val_eer"])


def data_stage(P: dict[str, Any], cfg: Config) -> dict[str, Any]:
    from vf.cli import main as vf

    base = sum((["-c", b] for b in P["base"]), [])
    if P["builder"] == "toy" and not resolve(P["root"]).exists():
        vf([*base, "toy-data", "--out", P["root"]])
    clusters = P["manifest"].replace(".parquet", ".clusters.parquet")
    steps = [["build-manifest", P["builder"], "--root", P["root"], "--out", P["manifest"]],
             ["validate-manifest", P["manifest"]], ["dedup", P["manifest"], "--out", clusters],
             ["make-splits", P["manifest"], "--scheme", "all", "--clusters", clusters],
             ["check-leakage", "--clusters", clusters], ["audit", P["manifest"], "--name", Path(P["manifest"]).stem]]
    for s in steps:
        if vf([*base, *s]) != 0:
            raise SystemExit(f"step failed: vf {' '.join(s)}")
    return json.loads((resolve("reports/audit") / f"{Path(P['manifest']).stem}.json").read_text())


def train_stage(P: dict[str, Any], seeds: list[int], resume: bool = False) -> None:
    from functools import partial

    from vf.train.run import run_experiment as _run

    run_experiment = partial(_run, resume=resume)

    split = P["split"]
    for kind, feat in CLASSICAL:
        run_experiment(_cfg(P, "configs/experiments/EXP-010.yaml", split=split, overrides=[
            f"model.params.kind={kind}", f"model.feature={feat}", f"experiment.name={kind}_{feat}"]), seeds)
    for exp in ("EXP-011", "EXP-001"):
        run_experiment(_cfg(P, f"configs/experiments/{exp}.yaml", split=split), seeds)
    for exp in ("EXP-002", "EXP-003", "EXP-020"):
        run_experiment(_cfg(P, f"configs/experiments/{exp}.yaml", split=split, overrides=P["ssl"]), seeds)


def locked_eval(run_dir: Path, split: str, target: str = "test", transform: Any = None, n_boot: int = 300) -> dict[str, Any]:
    from vf.eval.evaluate import evaluate_run

    return evaluate_run(run_dir, split, target, transform, n_boot, allow_repeat=True,
                        reason="vf reproduce: regenerate headline tables from frozen configs and checkpoints",
                        out_dir=resolve("reports/locked/outputs"))


def late_fusion_stage(cfg: Config, seeds: list[int], results: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    from vf.eval import metrics
    from vf.models.fusion import choose_late_weight, late_fusion

    rows = []
    for i, seed in enumerate(seeds):
        a_dir = _run_dir(cfg, "EXP-001", "lfcc_lcnn", seed)
        b_dir = _run_dir(cfg, "EXP-002", "wavlm_frozen_mlp", seed)
        va = pd.read_parquet(a_dir / "val_clips.parquet").merge(pd.read_parquet(b_dir / "val_clips.parquet"),
                                                                on=["audio_id", "label"], suffixes=("_a", "_b"))
        w, _ = choose_late_weight(va["p_a"], va["p_b"], va["label"], "val")
        ea = results["lfcc_lcnn"][i]["_scores"]
        eb = results["wavlm_frozen_mlp"][i]["_scores"]
        m = ea.merge(eb[["audio_id", "p"]], on="audio_id", suffixes=("_a", "_b"))
        p = np.asarray(late_fusion(m["p_a"], m["p_b"], w), dtype=float)
        y = m["label"].to_numpy()
        thr = metrics.eer(np.asarray(late_fusion(va["p_a"], va["p_b"], w)), va["label"].to_numpy())[1]
        rows.append({"model": "D", "seed": seed, "a": w, "eer": metrics.eer(p, y)[0], "auc": metrics.auc(p, y),
                     "f1": metrics.prf(p, y, thr)["f1"], "ece": metrics.ece(p, y), "_p": p, "_y": y,
                     "_ids": m["audio_id"].to_numpy()})
    return rows


def _row(model: str, seed: int, res: dict[str, Any], slice_name: str = "all_core") -> dict[str, Any]:
    s = res["slices"][slice_name]
    return {"model": model, "seed": seed, "eer": s["eer"], "auc": s["auc"], "f1": s.get("f1_at_val_threshold"),
            "ece": s.get("ece"), "coverage": s["abstention"]["coverage"],
            "selective_risk": s["abstention"]["selective_risk"], "eer_ci_lo": s["eer_ci"]["ci_lo"],
            "eer_ci_hi": s["eer_ci"]["ci_hi"]}


LABELS = {"cnn_logmel": "CNN (log-mel)", "lfcc_lcnn": "LFCC-LCNN", "wavlm_frozen_mlp": "WavLM frozen + MLP",
          "fusion_concat": "Fusion concat", "fusion_gated": "Fusion gated"}
ALL_MODELS = [("EXP-010", f"{k}_{f}", f"{k.upper()} ({f.upper()})") for k, f in CLASSICAL] + [
    ("EXP-011", "cnn_logmel", LABELS["cnn_logmel"]), ("EXP-001", "lfcc_lcnn", LABELS["lfcc_lcnn"]),
    ("EXP-002", "wavlm_frozen_mlp", LABELS["wavlm_frozen_mlp"]), ("EXP-003", "fusion_concat", LABELS["fusion_concat"]),
    ("EXP-020", "fusion_gated", LABELS["fusion_gated"])]


def _classical_params(model: Any) -> int:
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return int(clf.coef_.size + clf.intercept_.size)
    if hasattr(clf, "support_vectors_"):
        return int(clf.support_vectors_.size + clf.dual_coef_.size)
    return int(sum(t.tree_.node_count for t in clf.estimators_))  # random forest: total tree nodes


def cost_stage(cfg: Config, seed: int) -> pd.DataFrame:
    """Parameters, FLOPs and latency for one 4 s segment (batch 1). End-to-end = front end + model."""
    from vf.inference import Scorer
    from vf.models.cost import latency_ms, profile

    rows = []
    seg = cfg.audio.segment_samples
    wave = np.random.default_rng(0).standard_normal(seg).astype(np.float32) * 0.05
    for exp, name, label in ALL_MODELS:
        sc = Scorer(_run_dir(cfg, exp, name, seed))

        def end_to_end(sc: Any = sc) -> Any:
            return sc.logits_for_segments(wave[None])

        e2e = latency_ms(end_to_end, runs=10)
        row: dict[str, Any] = {"model": label, "params": None, "flops": None, "cpu_ms_backend": None,
                               "cpu_ms_end_to_end": round(e2e["median_ms"], 2), "gpu_ms": "n/a (no GPU)"}
        if sc.art.kind == "classical":
            row["params"] = _classical_params(sc.model)
        else:
            def make(device: str, sc: Any = sc) -> tuple[torch.Tensor, ...]:
                return tuple(t.to(device) for t in sc._inputs(wave[None]))

            prof = profile(sc.model, make, runs=10)
            row.update(params=prof["params"], flops=prof["flops"], cpu_ms_backend=round(prof["cpu"]["median_ms"], 2),
                       gpu_ms=round(prof["gpu"]["median_ms"], 2) if prof["gpu"] else "n/a (no GPU)")
            if sc.art.kind in {"ssl", "features+ssl"}:
                enc = sum(p.numel() for p in sc.encoder.parameters())
                row["note"] = f"+{enc:,} frozen encoder params ({sc.art.ssl_checkpoint}); end-to-end includes encoder"
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def reproduce(profile: str = "toy", seeds: list[int] | None = None, resume: bool = False) -> Path:
    P = PROFILES[profile]
    if profile == "asvspoof2019":
        from vf.data.builders import LA19_PROTOCOLS

        root = resolve(P["root"])
        missing = [part for part, filename in LA19_PROTOCOLS.items()
                   if not (root / "ASVspoof2019_LA_cm_protocols" / filename).is_file()
                   or not (root / f"ASVspoof2019_LA_{part}" / "flac").is_dir()]
        if missing:
            raise SystemExit(f"Official ASVspoof 2019 LA audio and protocol files are required for {', '.join(missing)}. "
                             "See data/README.md for acquisition and licence references.")

    from vf.eval import metrics, report, robustness
    from vf.eval.calibration import sigmoid
    from vf.eval.ood import MahalanobisOOD, ensemble_disagreement, ood_auroc
    from vf.eval.stats import paired_bootstrap, permutation_test
    from vf.inference import Scorer

    seeds = seeds or P["seeds"]
    first_seed = seeds[0]
    cfg = _cfg(P)
    out = resolve(f"reports/results/{profile}")
    fig = out / "figures"
    if out.exists():
        shutil.rmtree(out)
    fig.mkdir(parents=True)
    R: dict[str, Any] = {"profile": profile, "banner": P["banner"], "seeds": seeds}

    log.info("== data, splits, leakage, audit")
    R["audit"] = data_stage(P, cfg)
    log.info("== training (selection on validation only)")
    train_stage(P, seeds, resume)
    reference_branches = {seed: _reference_branch(cfg, seed) for seed in seeds}

    log.info("== locked test evaluation (each access logged in reports/locked/access_log.jsonl)")
    os.environ["VF_LOCKED_EVAL"] = "1"
    try:
        results: dict[str, list[dict[str, Any]]] = {}
        rows_base, rows_abl = [], []
        names = {"EXP-011": "cnn_logmel", "EXP-001": "lfcc_lcnn", "EXP-002": "wavlm_frozen_mlp",
                 "EXP-003": "fusion_concat", "EXP-020": "fusion_gated"}
        for kind, feat in CLASSICAL:
            for seed in seeds:
                r = locked_eval(_run_dir(cfg, "EXP-010", f"{kind}_{feat}", seed), P["split"])
                results.setdefault(f"{kind}_{feat}", []).append(r)
                rows_base.append(_row(f"{kind.upper()} ({feat.upper()})", seed, r))
        for exp, name in names.items():
            for seed in seeds:
                r = locked_eval(_run_dir(cfg, exp, name, seed), P["split"])
                results.setdefault(name, []).append(r)
                rows_base.append(_row(LABELS[name], seed, r))
        late = late_fusion_stage(cfg, seeds, results)
        abl_map = {"EXP-001": "lfcc_lcnn", "EXP-002": "wavlm_frozen_mlp", "EXP-003": "fusion_concat",
                   "EXP-020": "fusion_gated"}
        for letter, desc, exp in ABLATION:
            if exp == "EXP-004":
                rows_abl += [{"model": f"{letter}: {desc}", **{k: v for k, v in r.items() if not k.startswith("_")
                                                                and k != "model"}} for r in late]
                continue
            for i, r in enumerate(results[abl_map[exp]]):
                rows_abl.append({**_row(f"{letter}: {desc}", seeds[i], r)})

        cost = cost_stage(cfg, first_seed)
        base_tab = report.seed_table(rows_base, ["eer", "auc", "f1", "ece", "coverage", "selective_risk"],
                                     pct=("eer", "coverage", "selective_risk"),
                                     extra=cost[["params", "cpu_ms_end_to_end"]])
        abl_cost = pd.DataFrame({
            "params": [cost.loc[LABELS["lfcc_lcnn"], "params"], cost.loc[LABELS["wavlm_frozen_mlp"], "params"],
                       cost.loc[LABELS["fusion_concat"], "params"],
                       cost.loc[LABELS["lfcc_lcnn"], "params"] + cost.loc[LABELS["wavlm_frozen_mlp"], "params"] + 1,
                       cost.loc[LABELS["fusion_gated"], "params"]],
            "cpu_ms_end_to_end": [cost.loc[LABELS["lfcc_lcnn"], "cpu_ms_end_to_end"],
                                  cost.loc[LABELS["wavlm_frozen_mlp"], "cpu_ms_end_to_end"],
                                  cost.loc[LABELS["fusion_concat"], "cpu_ms_end_to_end"],
                                  cost.loc[LABELS["lfcc_lcnn"], "cpu_ms_end_to_end"]
                                  + cost.loc[LABELS["wavlm_frozen_mlp"], "cpu_ms_end_to_end"],
                                  cost.loc[LABELS["fusion_gated"], "cpu_ms_end_to_end"]]},
            index=[f"{letter}: {desc}" for letter, desc, _ in ABLATION])
        abl_tab = report.seed_table(rows_abl, ["eer", "auc", "f1", "ece"], pct=("eer",), extra=abl_cost)
        R["baseline_rows"], R["ablation_rows"] = rows_base, [{k: v for k, v in r.items() if not k.startswith("_")}
                                                           for r in rows_abl]

        log.info("== statistical tests: fusion vs validation-selected single branch (paired, test)")
        tests = []
        for i, seed in enumerate(seeds):
            reference = reference_branches[seed]
            best = results[reference][i]["_scores"]
            for fname in ("fusion_concat", "fusion_gated"):
                sf = results[fname][i]["_scores"].set_index("audio_id").loc[best["audio_id"]].reset_index()
                f_eer = lambda s, y: metrics.eer(s, y)[0]  # noqa: E731
                pb = paired_bootstrap(f_eer, best["p"].to_numpy(), sf["p"].to_numpy(), best["label"].to_numpy(), 500, seed=seed)
                logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))  # noqa: E731
                pt = permutation_test(f_eer, logit(best["p"].to_numpy()), logit(sf["p"].to_numpy()),
                                      best["label"].to_numpy(), 500, seed=seed)
                tests.append({"seed": seed, "fusion": fname, "vs": LABELS[reference],
                              "delta_eer": pb["delta"], "ci_lo": pb["ci_lo"], "ci_hi": pb["ci_hi"],
                              "p_bootstrap": pb["p_value"], "p_permutation": pt["p_value"]})
        R["fusion_tests"] = tests
        lcnn = Scorer(_run_dir(cfg, "EXP-001", "lfcc_lcnn", first_seed))
        wavlm = Scorer(_run_dir(cfg, "EXP-002", "wavlm_frozen_mlp", first_seed))
        comp = report.complementarity(results["lfcc_lcnn"][0]["_scores"], results["wavlm_frozen_mlp"][0]["_scores"],
                                      lcnn.art.val_threshold_p, wavlm.art.val_threshold_p)
        R[f"complementarity_seed{first_seed}"] = comp

        log.info("== robustness matrix (every model x every transform, test)")
        suite = robustness.default_suite()
        rob_rows = []
        rob_models = {"SVM (LFCC)": ("EXP-010", "svm_lfcc"), "CNN (log-mel)": ("EXP-011", "cnn_logmel"),
                      "LFCC-LCNN": ("EXP-001", "lfcc_lcnn"), "WavLM frozen + MLP": ("EXP-002", "wavlm_frozen_mlp"),
                      "Fusion concat": ("EXP-003", "fusion_concat")}
        for label, (exp, name) in rob_models.items():
            for seed in seeds:
                d = _run_dir(cfg, exp, name, seed)
                for t in suite:
                    r = locked_eval(d, P["split"], transform=t, n_boot=200)
                    s = r["slices"]["all_core"]
                    rob_rows.append({"model": label, "seed": seed, "transform": t.name, "param": t.param,
                                     "category": t.category, "eer": s["eer"], "ci_lo": s["eer_ci"]["ci_lo"],
                                     "ci_hi": s["eer_ci"]["ci_hi"], "ece": s.get("ece")})
        rob = pd.DataFrame(rob_rows)
        rob.to_csv(out / "robustness_long.csv", index=False)
        rob_tab = (rob.groupby(["model", "category"])["eer"].agg(["mean", "std"]).reset_index())
        rob_tab["cell"] = rob_tab.apply(lambda r: f"{100 * r['mean']:.1f} ± {100 * (r['std'] if r['std'] == r['std'] else 0):.1f}", axis=1)
        rob_matrix = rob_tab.pivot(index="model", columns="category", values="cell").reset_index()

        log.info("== unseen-generator rotations (train/select on seen families only)")
        from vf.train.run import run_experiment

        folds = sorted(p.stem for p in resolve(cfg.paths.splits_dir, ).joinpath("unseen_gen").glob("*.json"))
        unseen_rows = []
        for fold in folds:
            for exp, nm in (("EXP-001", "lfcc_lcnn"), ("EXP-010", "svm_lfcc")):
                ov = [f"experiment.name={nm}__{fold}"] + (["model.params.kind=svm", "model.feature=lfcc"] if exp == "EXP-010" else [])
                c = _cfg(P, f"configs/experiments/{exp}.yaml", split=f"unseen_gen/{fold}", overrides=ov)
                run_experiment(c, P["fold_seeds"], resume=resume)
                for seed in P["fold_seeds"]:
                    r = locked_eval(_run_dir(c, exp, f"{nm}__{fold}", seed), f"unseen_gen/{fold}")
                    unseen_rows.append({"fold": fold, "model": nm, "seed": seed,
                                        "eer_seen": r["slices"]["seen_families"]["eer"],
                                        "eer_unseen": r["slices"]["unseen_families"]["eer"],
                                        "per_generator": r["per_generator"]})
        unseen = pd.DataFrame(unseen_rows)
        un_tab = unseen.groupby(["fold", "model"]).agg(seen=("eer_seen", "mean"), seen_sd=("eer_seen", "std"),
                                                       unseen=("eer_unseen", "mean"), unseen_sd=("eer_unseen", "std"),
                                                       seeds=("seed", "count")).reset_index()
        for c_ in ("seen", "unseen"):
            un_tab[c_] = un_tab.apply(lambda r, c_=c_: f"{100 * r[c_]:.1f} ± {100 * (r[c_ + '_sd'] if r[c_ + '_sd'] == r[c_ + '_sd'] else 0):.1f}", axis=1)
        un_tab = un_tab[["fold", "model", "seeds", "seen", "unseen"]]
        unseen.drop(columns=["per_generator"]).to_csv(out / "unseen_generators.csv", index=False)
        un_by_model = unseen.groupby("model")["eer_unseen"].agg(["mean", "std"])
        rob_matrix["unseen gen. (all folds)"] = rob_matrix["model"].map({
            "LFCC-LCNN": "lfcc_lcnn", "SVM (LFCC)": "svm_lfcc"}).map(
            lambda m: f"{100 * un_by_model.loc[m, 'mean']:.1f} ± {100 * un_by_model.loc[m, 'std']:.1f}"
            if isinstance(m, str) and m in un_by_model.index else "not run")

        # EER vs SNR and vs duration
        snr_series = {}
        for label in rob_models:
            part = rob[(rob["model"] == label) & ((rob["transform"] == "noise_white") | (rob["transform"] == "clean"))]
            g = part.groupby("param")["eer"].mean()
            snr_series[label] = [g.get("-", np.nan), g.get("20dB", np.nan), g.get("10dB", np.nan), g.get("0dB", np.nan)]
        report.plot_eer_vs([40, 20, 10, 0], snr_series, "SNR (dB, white noise; 40 = clean)", fig / "eer_vs_snr.png", True)
        dur = report.eer_by_duration(results["lfcc_lcnn"][0]["_scores"])

        log.info("== calibration, abstention, ensembles, OOD")
        cal_rows = []
        for name, rs in results.items():
            for r in rs:
                s = r["_scores"]
                cal_rows.append({"model": name, "ece_raw": metrics.ece(sigmoid(s["logit"].to_numpy()), s["label"]),
                                 "ece_temperature": metrics.ece(s["p"].to_numpy(), s["label"])})
        cal = pd.DataFrame(cal_rows).groupby("model").mean().reset_index()
        lc = results["lfcc_lcnn"][0]["_scores"]
        report.plot_reliability(sigmoid(lc["logit"].to_numpy()), lc["label"].to_numpy(), fig / "reliability_lcnn_raw.png",
                                "LFCC-LCNN, uncalibrated")
        report.plot_reliability(lc["p"].to_numpy(), lc["label"].to_numpy(), fig / "reliability_lcnn_temp.png",
                                "LFCC-LCNN, temperature-scaled")
        thr = lcnn.art.val_threshold_p
        report.plot_coverage_risk({n: (rs[0]["_scores"]["p"].to_numpy(), rs[0]["_scores"]["label"].to_numpy())
                                   for n, rs in results.items() if n in names.values()}, thr, fig / "coverage_risk.png")
        ens_p = np.stack([r["_scores"].set_index("audio_id").loc[lc["audio_id"], "p"].to_numpy() for r in results["lfcc_lcnn"]])
        ens = ensemble_disagreement(ens_p)
        err = ((ens["mean"] >= thr).astype(int) != lc["label"].to_numpy())
        R["ensemble"] = {"members": len(ens_p), "eer_ensemble_mean": metrics.eer(ens["mean"], lc["label"])[0],
                         "auroc_std_predicts_error": float(ood_auroc(ens["std"][~err], ens["std"][err])) if err.any() and (~err).any() else None}
        # OOD: fold model trained without one family; Mahalanobis on its embeddings (fit train, threshold val)
        ood: dict[str, Any] = {}
        if folds:
            fold = folds[0]
            c = _cfg(P, "configs/experiments/EXP-001.yaml", split=f"unseen_gen/{fold}", overrides=[f"experiment.name=lfcc_lcnn__{fold}"])
            sc = Scorer(_run_dir(c, "EXP-001", f"lfcc_lcnn__{fold}", P["fold_seeds"][0]))
            from vf.data.datasets import WaveStore
            from vf.data.splits import load_split

            fdf, fmeta = load_split(resolve(c.paths.splits_dir), f"unseen_gen/{fold}")
            store = WaveStore(fdf, resolve(c.paths.audio_root), c.audio, resolve("cache/waves"))
            emb = lambda d_: np.stack([sc.embed_wave(store.get(a)) for a in d_["audio_id"]])  # noqa: E731
            tr, va, te = (fdf[fdf["split"] == s] for s in ("train", "val", "test"))
            m = MahalanobisOOD().fit(emb(tr), tr["label"].to_numpy()).calibrate_threshold(emb(va), "val")
            is_out = (te["label"] == 1) & te["generator_family"].isin(fmeta.held_out_families)
            sc_te = m.score(emb(te))
            ood = {"fold": fold, "auroc_unseen_family_vs_in_dist": ood_auroc(sc_te[~is_out.to_numpy()], sc_te[is_out.to_numpy()]),
                   "flag_rate_in_dist": float(np.mean(sc_te[~is_out.to_numpy()] > m.threshold)),
                   "flag_rate_unseen_family": float(np.mean(sc_te[is_out.to_numpy()] > m.threshold))}
        R["ood"] = ood

        log.info("== explainability (LFCC-LCNN, seed %d) with sanity checks", first_seed)
        R["xai"] = xai_stage(cfg, lcnn, results["lfcc_lcnn"][0]["_scores"], fig)
        ea = report.error_analysis(lc, thr)
    finally:
        os.environ.pop("VF_LOCKED_EVAL", None)

    log.info("== writing report")
    md = [f"# VoiceForensics headline results ({profile})", "", f"> **{P['banner']}**", "",
          report.MEASURED_NOTE + f" Seeds: {seeds}. Split: `{P['split']}` (hash `{results['lfcc_lcnn'][0]['split_hash'][:12]}`).",
          "Class convention: synthetic = positive; thresholds, temperature and abstention bands fixed on validation.", "",
          "## 1. Baselines (test, core TTS/VC attacks)", "", report.markdown_table(base_tab), "",
          "EER/coverage/selective risk in %, others raw. Coverage and risk use the validation-fixed three-state bands.", "",
          "## 2. Cost (one 4 s segment, batch 1; CPU, median of 10 runs)", "",
          report.markdown_table(cost.reset_index()), "",
          "## 3. Fusion ablation A-E (test)", "", report.markdown_table(abl_tab), "",
          "Paired test-set comparisons against the single branch with the lowest validation EER. A negative delta favors fusion.", "",
          report.markdown_table(pd.DataFrame(tests).round(4)), "",
          f"Complementarity (seed {first_seed}): {json.dumps({k: v for k, v in comp.items() if k != 'per_generator'}, default=float)}", "",
          "## 4. Robustness matrix (test EER %, mean ± std over seeds and parameters within category)", "",
          report.markdown_table(rob_matrix), "", "Full long table: `robustness_long.csv`. ![](figures/eer_vs_snr.png)", "",
          "## 5. Unseen-generator rotations (EER %, test speakers; held-out family never seen in train/val)", "",
          report.markdown_table(un_tab), "",
          "## 6. Calibration, abstention, uncertainty", "", report.markdown_table(cal.round(4)), "",
          f"Ensemble over seeds: {json.dumps(R['ensemble'], default=float)}", "",
          f"OOD (Mahalanobis on LCNN embeddings, fold model): {json.dumps(ood, default=float)}", "",
          "![](figures/reliability_lcnn_raw.png) ![](figures/reliability_lcnn_temp.png) ![](figures/coverage_risk.png)", "",
          f"EER by duration (LFCC-LCNN seed {first_seed}):", "", report.markdown_table(dur.round(4)) if len(dur) else "n/a", "",
          "## 7. Explainability sanity checks", "", "```json", json.dumps(R["xai"]["summary"], indent=2, default=float), "```",
          "", "![](figures/xai_example.png)", "",
          f"## 8. Error analysis (LFCC-LCNN seed {first_seed})", "", "Worst false accepts:", "",
          report.markdown_table(ea["false_accepts"].round(4)) if len(ea["false_accepts"]) else "none", "",
          "Worst false rejects:", "", report.markdown_table(ea["false_rejects"].round(4)) if len(ea["false_rejects"]) else "none",
          "", "## 9. Data audit", "", f"Shortcut probe EER: {R['audit']['shortcut_probe']['eer']:.3f}. "
          f"Flags: {[f['message'] for f in R['audit']['findings']]}", ""]
    (out / "headline.md").write_text("\n".join(md), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(R, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    base_tab.to_csv(out / "baselines.csv", index=False)
    abl_tab.to_csv(out / "ablation.csv", index=False)
    cost.to_csv(out / "cost.csv")
    register_demo_models(cfg, profile, first_seed)
    log.info("headline table -> %s", out / "headline.md")
    return out / "headline.md"


def xai_stage(cfg: Config, sc: Any, scores: pd.DataFrame, fig_dir: Path) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vf.data.datasets import WaveStore
    from vf.data.splits import load_split
    from vf.xai import attribution as A
    from vf.xai.segments import timeline

    df, _ = load_split(resolve(cfg.paths.splits_dir), cfg.experiment.split)
    store = WaveStore(df, resolve(cfg.paths.audio_root), cfg.audio, resolve("cache/waves"))
    tr = df[df["split"] == "train"].head(40)
    mean_map = torch.from_numpy(np.mean([sc.feature_map(store.get(a)).mean(0) for a in tr["audio_id"]], 0)).float()[None]
    s = scores.sort_values("p")
    picks = {"clear_genuine": s.iloc[0]["audio_id"], "clear_synthetic": s.iloc[-1]["audio_id"],
             "ambiguous": s.iloc[(s["p"] - sc.art.val_threshold_p).abs().argsort().iloc[0]]["audio_id"]}
    summary: dict[str, Any] = {"picks": picks}
    for tag, aid in picks.items():
        x = torch.from_numpy(sc.feature_map(store.get(aid))[:1]).float()
        ig0 = A.integrated_gradients(sc.model, x, A.baseline_for(x, "zeros"), 32)
        igm = A.integrated_gradients(sc.model, x, A.baseline_for(x, "mean", mean_map), 32)
        cam = A.grad_cam(sc.model, x)
        occ_t = A.occlusion_feature(sc.model, x, "time", 20)
        occ_f = A.occlusion_feature(sc.model, x, "freq", 6)
        rnd = A.randomized_weights_test(sc.model, x, lambda m, xx: A.integrated_gradients(m, xx, A.baseline_for(xx, "mean", mean_map), 16)["attr"])
        dele = A.deletion_curve(sc.model, x, np.abs(igm["attr"]), 10)
        rho_b = float(np.corrcoef(np.abs(ig0["attr"]).ravel(), np.abs(igm["attr"]).ravel())[0, 1])
        summary[tag] = {"audio_id": aid, "p": float(scores.set_index("audio_id").loc[aid, "p"]),
                        "ig_completeness_delta_zeros": ig0["delta"], "ig_completeness_delta_mean": igm["delta"],
                        "corr_abs_ig_zero_vs_mean_baseline": rho_b, **rnd,
                        "deletion_auc_attributed": dele["auc_attributed"], "deletion_auc_random": dele["auc_random"],
                        "occlusion_time_max_drop": float(occ_t.max()), "occlusion_freq_max_drop": float(occ_f.max())}
        if tag == "clear_synthetic":
            fig, ax = plt.subplots(5, 1, figsize=(7, 9), sharex=False)
            ax[0].imshow(x[0].numpy(), aspect="auto", origin="lower")
            ax[0].set_title(f"LFCC (+deltas), {aid}")
            ax[1].imshow(np.abs(igm["attr"]), aspect="auto", origin="lower", cmap="magma")
            ax[1].set_title("|IG| (mean-feature baseline)")
            ax[2].imshow(cam, aspect="auto", origin="lower", cmap="magma")
            ax[2].set_title("Grad-CAM")
            ax[3].plot(occ_t)
            ax[3].set_title("time occlusion: drop in synthetic logit")
            res = sc.score_wave(store.get(aid), aid)
            tl = timeline(res["segment_p"], res["segments"], len(store.get(aid)) / cfg.audio.sample_rate,
                          sc.art.val_threshold_p)
            ax[4].plot(tl["t"], tl["max_p"], label="max over windows")
            ax[4].plot(tl["t"], tl["smooth_p"], label="smoothed mean")
            ax[4].axhline(sc.art.val_threshold_p, ls="--", c="k", lw=0.8)
            ax[4].set_title("segment timeline P(synthetic)")
            ax[4].legend(fontsize=7)
            fig.suptitle("Attribution shows model sensitivity, not proof of manipulation", fontsize=9)
            fig.tight_layout()
            fig.savefig(fig_dir / "xai_example.png", dpi=110)
            plt.close(fig)
    return {"summary": summary}


def register_demo_models(cfg: Config, profile: str, seed: int) -> None:
    """Write scope-specific serving entries after measured evaluation."""
    import yaml

    from vf.inference import RunArtifacts
    from vf.utils.repro import sha256_file

    scope = "demo" if profile == "toy" else "research"
    entries = []
    for exp, name, primary in [("EXP-001", "lfcc_lcnn", True), ("EXP-011", "cnn_logmel", False), ("EXP-010", "svm_lfcc", False)]:
        run = _run_dir(cfg, exp, name, seed)
        artifact = RunArtifacts.load(run)
        entries.append({"name": name, "version": f"{profile}-{exp}-seed{seed}",
                        "run_dir": run.relative_to(resolve(".")).as_posix(), "primary": primary,
                        "scope": scope, "checkpoint_sha256": artifact.checkpoint_sha256,
                        "run_sha256": sha256_file(run / "run.json"),
                        "trained_on": f"{profile} ({cfg.experiment.split})",
                        "note": "toy demo model: trained on procedurally generated audio" if profile == "toy" else ""})
    p = resolve("models/registry.yaml" if scope == "demo" else f"models/registry-{profile}.yaml")
    p.parent.mkdir(exist_ok=True)
    p.write_text(yaml.safe_dump({"models": entries}, sort_keys=False))
