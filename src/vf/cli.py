"""`vf` command line. Each sub-command is one reproducible step; `vf reproduce` chains them."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from vf.config import Config, load_config, resolve
from vf.utils.logging import get_logger

log = get_logger("vf")


def _cfg(a: argparse.Namespace) -> Config:
    return load_config(*a.config, overrides=a.set)


def cmd_toy(a: argparse.Namespace) -> int:
    from vf.toy import make_toy_corpus

    p = make_toy_corpus(a.out, a.speakers, a.genuine, a.per_gen, a.seed, a.inject_silence_shortcut)
    log.info("toy corpus written to %s (contains no human speech)", p)
    return 0


def cmd_build_manifest(a: argparse.Namespace) -> int:
    from vf.audio.pipeline import preprocessing_version
    from vf.data import builders, integrity
    from vf.data.manifest import load_license_ids, write_manifest

    cfg = _cfg(a)
    kwargs = json.loads(a.builder_args) if a.builder_args else {}
    raw = builders.BUILDERS[a.dataset](a.root, **kwargs)
    log.info("%d protocol rows", len(raw))
    scan = integrity.scan(raw, a.root, a.workers)
    good, bad = integrity.apply_scan(raw, scan)
    good["preprocessing_version"] = preprocessing_version(cfg.audio)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bad.to_csv(out.with_suffix(".corrupt.csv"), index=False)
    write_manifest(good, out, load_license_ids(resolve(cfg.paths.license_log)))
    log.info("manifest: %d rows -> %s ; %d corrupt files listed in %s", len(good), out, len(bad),
             out.with_suffix(".corrupt.csv"))
    return 0


def cmd_validate(a: argparse.Namespace) -> int:
    from vf.data.manifest import load_license_ids, read_manifest, validate_manifest

    cfg = _cfg(a)
    rep = validate_manifest(read_manifest(a.manifest), load_license_ids(resolve(cfg.paths.license_log)),
                            require_assigned=a.require_assigned)
    for w in rep.warnings:
        log.warning(w)
    for e in rep.errors:
        log.error(e)
    log.info("manifest %s: %s", a.manifest, "OK" if rep.ok else "FAILED")
    return 0 if rep.ok else 1


def cmd_dedup(a: argparse.Namespace) -> int:
    from vf.audio.pipeline import Preprocessor
    from vf.data.dedup import (
        descriptor,
        duplicate_clusters,
        exact_duplicate_groups,
        fingerprint,
        near_duplicate_pairs,
    )
    from vf.data.manifest import read_manifest

    cfg = _cfg(a)
    df = read_manifest(a.manifest)
    pre = Preprocessor(cfg.audio)
    root = resolve(cfg.paths.audio_root)
    prints, descs = {}, {}
    for r in df.itertuples():
        w = pre(str(root / r.file_path)).wave
        prints[r.audio_id], descs[r.audio_id] = fingerprint(w), descriptor(w)
    near = near_duplicate_pairs(prints, descriptors=descs)
    exact = exact_duplicate_groups(df)
    clusters = duplicate_clusters(df, near)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clusters.rename_axis("audio_id").reset_index().to_parquet(out)
    near.to_csv(out.with_suffix(".near_pairs.csv"), index=False)
    log.info("%d exact-duplicate groups, %d near-duplicate pairs (BER<0.35), %d clusters -> %s",
             len(exact), len(near), clusters.nunique(), out)
    return 0


def _clusters(path: str | None) -> pd.Series | None:
    if not path:
        return None
    c = pd.read_parquet(path)
    return pd.Series(c["dup_cluster"].values, index=c["audio_id"].values)


def cmd_make_splits(a: argparse.Namespace) -> int:
    from vf.data import splits
    from vf.data.manifest import load_license_ids, read_manifest

    cfg = _cfg(a)
    df = read_manifest(a.manifest)
    protocol = df  # official results must score every protocol clip, including the short ones
    df = df[df["duration"] >= cfg.audio.min_duration_s].copy()  # too-short clips are excluded for BOTH classes
    lic = load_license_ids(resolve(cfg.paths.license_log))
    cl = _clusters(a.clusters)
    sd = resolve(cfg.paths.splits_dir)
    made = []
    if a.scheme in {"official", "all"} and not (df["split"] == "unassigned").all():
        made.append(splits.official(protocol))
    if a.scheme in {"speaker", "all"}:
        made.append(splits.speaker_grouped(df, a.seed, tuple(a.ratios), cl))
    if a.scheme in {"unseen_gen", "all"}:
        fams = sorted(df.loc[df["label"] == 1, "generator_family"].unique())
        for f in (a.hold_out or [[x] for x in fams]):
            made.append(splits.unseen_generator(df, f if isinstance(f, list) else [f], a.seed, tuple(a.ratios), cl))
    if a.scheme == "external":
        made.append(splits.external(df))
    for d, m in made:
        p = splits.save_split(d, m, sd, lic)
        log.info("%s/%s -> %s  hash=%s  counts=%s", m.scheme, m.fold, p, m.split_hash[:12], m.counts)
    return 0


def cmd_check_leakage(a: argparse.Namespace) -> int:
    from vf.data import leakage
    from vf.data.splits import load_split

    cfg = _cfg(a)
    failed = False
    names = a.split or [f"{p.parent.name}/{p.stem}" for p in sorted(resolve(cfg.paths.splits_dir).glob("*/*.json"))]
    cl = _clusters(a.clusters)
    for name in names:
        df, meta = load_split(resolve(cfg.paths.splits_dir), name)
        f = leakage.run_all(df, meta.held_out_families, cl)
        for x in f:
            (log.error if x.severity == "error" else log.warning)("%s: [%s] %s", name, x.check, x.message)
        errs = leakage.errors(f)
        failed |= bool(errs)
        log.info("%s: %s (hash %s)", name, "PASS" if not errs else "FAIL", meta.split_hash[:12])
    return 1 if failed else 0


def cmd_audit(a: argparse.Namespace) -> int:
    from vf.data.audit import clip_stats, run_audit
    from vf.data.manifest import read_manifest

    cfg = _cfg(a)
    df = read_manifest(a.manifest)
    if a.split_value:
        df = df[df["split"] == a.split_value]
    stats = clip_stats(df, resolve(cfg.paths.audio_root), cfg.audio)
    rep, findings = run_audit(stats, resolve("reports/audit"), a.name)
    for f in findings:
        log.warning("[%s] %s", f.check, f.message)
    log.info("audit written to reports/audit/%s.{md,json}; shortcut-probe EER %.3f", a.name, rep["shortcut_probe"]["eer"])
    return 0


def cmd_features(a: argparse.Namespace) -> int:
    from vf.data.datasets import WaveStore, build_feature_cache
    from vf.data.manifest import read_manifest

    cfg = _cfg(a)
    df = read_manifest(a.manifest)
    store = WaveStore(df, resolve(cfg.paths.audio_root), cfg.audio, resolve("cache/waves"))
    for name in a.features:
        c = build_feature_cache(df, store, cfg.audio, cfg.features, name, resolve(cfg.paths.feature_cache))
        log.info("%s cached under %s", name, c.dir)
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    from vf.train.run import run_experiment

    cfg = _cfg(a)
    s = run_experiment(cfg, a.seeds)
    v = s["val_eer"]
    log.info("%s %s: validation EER %.4f ± %.4f over %d seeds (measured)", s["exp_id"], s["name"], v["mean"],
             v["std"], v["n"])
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    from vf.eval import robustness
    from vf.eval.evaluate import evaluate_run

    tr = robustness.get(robustness.default_suite(), *a.transform.split(":", 1)) if a.transform else None
    res = evaluate_run(a.run, a.split, a.target, tr, a.n_boot, a.allow_repeat, a.reason, a.out)
    res.pop("_scores")
    print(json.dumps({k: v for k, v in res.items() if k != "per_generator"}, indent=2, default=float))
    return 0


def cmd_reproduce(a: argparse.Namespace) -> int:
    from vf.reproduce import reproduce

    reproduce(a.profile, a.seeds, a.resume)
    return 0


def cmd_real_run(a: argparse.Namespace) -> int:
    from vf.real_run import STAGES, RealRun

    run = RealRun(seeds=tuple(a.seeds), subset=a.subset)
    for stage in a.stage:
        log.info("== real-run stage: %s (%s)", stage, run.device)
        STAGES[stage](run)
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("vf.serve.app:create_app", factory=True, host=a.host, port=a.port, access_log=False)
    return 0


def cmd_migrate(a: argparse.Namespace) -> int:
    from vf.serve.db import make_session_factory
    from vf.serve.settings import Settings

    make_session_factory(a.database_url or Settings().database_url)
    return 0


def cmd_worker(a: argparse.Namespace) -> int:
    from vf.serve.worker import run_forever

    run_forever(a.poll)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("vf", description="VoiceForensics research pipeline")
    p.add_argument("--config", "-c", action="append", default=[], help="YAML merged over configs/base.yaml")
    p.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=3")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("toy-data")
    s.add_argument("--out", default="data/raw/toy")
    s.add_argument("--speakers", type=int, default=12)
    s.add_argument("--genuine", type=int, default=8)
    s.add_argument("--per-gen", type=int, default=2)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--inject-silence-shortcut", action="store_true")
    s.set_defaults(fn=cmd_toy)

    s = sub.add_parser("build-manifest")
    s.add_argument("dataset")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--builder-args", default="", help='JSON kwargs, e.g. {"keys_file": "...", "track": "DF"}')
    s.set_defaults(fn=cmd_build_manifest)

    s = sub.add_parser("validate-manifest")
    s.add_argument("manifest")
    s.add_argument("--require-assigned", action="store_true")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("dedup")
    s.add_argument("manifest")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_dedup)

    s = sub.add_parser("make-splits")
    s.add_argument("manifest")
    s.add_argument("--scheme", choices=["official", "speaker", "unseen_gen", "external", "all"], default="all")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    s.add_argument("--clusters", default=None, help="parquet from `vf dedup`")
    s.add_argument("--hold-out", nargs="+", action="append", default=None, help="families per fold")
    s.set_defaults(fn=cmd_make_splits)

    s = sub.add_parser("check-leakage")
    s.add_argument("--split", action="append", default=None, help="<scheme>/<fold>; default: all")
    s.add_argument("--clusters", default=None)
    s.set_defaults(fn=cmd_check_leakage)

    s = sub.add_parser("audit")
    s.add_argument("manifest")
    s.add_argument("--name", default="audit")
    s.add_argument("--split-value", default=None)
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("features")
    s.add_argument("manifest")
    s.add_argument("--features", nargs="+", default=["mfcc", "lfcc", "cqcc", "logmel"])
    s.set_defaults(fn=cmd_features)

    s = sub.add_parser("train")
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("evaluate")
    s.add_argument("--run", required=True)
    s.add_argument("--split", required=True)
    s.add_argument("--target", default="val")
    s.add_argument("--transform", default=None, help="name:param, e.g. noise_white:10dB")
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--allow-repeat", action="store_true")
    s.add_argument("--reason", default="")
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("reproduce")
    s.add_argument("--profile", default="toy", choices=["toy", "asvspoof2019"])
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--resume", action="store_true", help="reuse runs whose config and split hash are unchanged")
    s.set_defaults(fn=cmd_reproduce)

    s = sub.add_parser("real-run", help="laptop-sized ASVspoof 2019 LA run (see vf/real_run.py)")
    s.add_argument("--stage", nargs="+", required=True,
                   choices=["pilot", "train", "evaluate", "robustness", "report", "register"])
    s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    s.add_argument("--subset", type=int, default=2000, help="test clips used by the robustness stage")
    s.set_defaults(fn=cmd_real_run)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("migrate", help="apply the application's database migrations")
    s.add_argument("--database-url", default=None)
    s.set_defaults(fn=cmd_migrate)

    s = sub.add_parser("worker")
    s.add_argument("--poll", type=float, default=1.0)
    s.set_defaults(fn=cmd_worker)

    a = p.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
