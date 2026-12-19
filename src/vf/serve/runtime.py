"""Model registry loader + analysis logic used by the worker. Every model shares one preprocessing path."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from vf.audio.pipeline import Preprocessor
from vf.audio.quality import quality_warnings
from vf.config import config_hash, resolve
from vf.eval import robustness
from vf.eval.ood import MahalanobisOOD
from vf.inference import Scorer
from vf.serve.domain import load_domain
from vf.serve.policy import POLICY_VERSION, Domain, decide
from vf.utils.repro import sha256_file
from vf.xai.attribution import occlusion_wave
from vf.xai.segments import timeline


class ModelRuntime:
    def __init__(self, registry_path: str | Path, *, profile: str = "demo"):
        path = resolve(registry_path)
        entries = yaml.safe_load(path.read_text())["models"] if path.exists() else []
        self.profile = profile
        self.entries: dict[str, dict[str, Any]] = {}
        self.scorers: dict[str, Scorer] = {}
        self.domains: dict[str, MahalanobisOOD] = {}
        for e in entries:
            name, scope = e["name"], e.get("scope", "demo")
            if name in self.entries or scope not in {"demo", "research", "approved"}:
                raise ValueError("Model registry entries must have unique names and a supported scope")
            if scope != profile or (profile != "demo" and not all(e.get(k) for k in ("checkpoint_sha256", "run_sha256"))):
                raise ValueError("Registry scope and model checksums must match the serving profile")
            if profile == "approved" and not all(e.get(k) for k in ("approval", "ood_path", "ood_sha256")):
                raise ValueError("Approved serving requires documented approval and a verified OOD artifact")
            run_dir = resolve(e["run_dir"])
            metadata_hash = sha256_file(run_dir / "run.json")
            if e.get("run_sha256", metadata_hash) != metadata_hash:
                raise ValueError("Model bundle metadata is inconsistent with the registry")
            sc = Scorer(run_dir, expected_sha256=e.get("checkpoint_sha256"))
            if profile != "demo" and (
                sc.art.config.get("data", {}).get("builder") == "toy"
                or "toy" in str(e.get("trained_on", "")).lower()
                or (sc.art.ssl_checkpoint or "").startswith("tiny-random")
            ):
                raise ValueError("Procedural models require the demo serving profile")
            low, high = sc.three_state.t_low, sc.three_state.t_high
            if not (0 <= low <= high <= 1 and 0 <= sc.art.val_threshold_p <= 1
                    and np.isfinite(sc.temp.temperature) and sc.temp.temperature > 0
                    and sc.art.calibration.get("fitted_on") == "val" and sc.art.three_state.get("fitted_on") == "val"):
                raise ValueError("Model validation thresholds or calibration are invalid")
            if e.get("ood_path"):
                artifact = load_domain(resolve(e["ood_path"]), e["ood_sha256"], sc.art)
                embedding = sc.embed_wave(np.zeros(sc.cfg.audio.segment_samples, dtype=np.float32))
                if artifact.means is None or embedding.shape != artifact.means.shape[1:] or not np.isfinite(embedding).all():
                    raise ValueError("OOD artifact does not fit the model's embedding")
                self.domains[name] = artifact
            self.scorers[name] = sc
            self.entries[name] = {**e, "scope": scope,
                                  "bundle_hash": config_hash([metadata_hash, e.get("ood_sha256"), e["version"]], 64)}
        if profile != "demo" and not self.entries:
            raise ValueError("This profile requires an explicit model registry")
        versions = {sc.art.preprocessing_version for sc in self.scorers.values()}
        if len(versions) > 1:
            raise ValueError(f"registered models disagree on preprocessing: {versions}")
        self.primary = next((n for n, e in self.entries.items() if e.get("primary")), next(iter(self.entries), None))
        self.pre = Preprocessor(next(iter(self.scorers.values())).cfg.audio) if self.scorers else None
        self.suite = robustness.default_suite()

    def model_refs(self, names: list[str]) -> dict[str, str]:
        return {name: self.entries[name]["bundle_hash"] for name in names}

    def matches(self, models: dict[str, str], policy: str) -> bool:
        return policy == POLICY_VERSION and all(self.entries.get(name, {}).get("bundle_hash") == ref
                                                for name, ref in models.items())

    def info(self) -> list[dict[str, Any]]:
        out = []
        for n, sc in self.scorers.items():
            e = self.entries[n]
            out.append({"name": n, "version": e["version"], "architecture": sc.art.model_cfg["name"]
                        if sc.art.kind != "classical" else f"classical-{sc.art.model_cfg['params']['kind']}",
                        "primary": n == self.primary, "calibration": sc.art.calibration,
                        "thresholds": {**sc.art.three_state, "eer_threshold": sc.art.val_threshold_p},
                        "val_metrics": {k: v for k, v in sc.art.val_metrics.items() if isinstance(v, (int, float))
                                        and np.isfinite(v)},
                        "trained_on": e.get("trained_on", ""), "note": e.get("note", ""), "scope": e["scope"],
                        "bundle_hash": e["bundle_hash"], "domain_check": n in self.domains})
        return out

    def transforms(self) -> list[dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for t in self.suite:
            if t.name == "clean":
                continue
            out.setdefault(t.name, {"name": t.name, "category": t.category, "params": []})["params"].append(t.param)
        return list(out.values())

    def _assess(self, name: str, wave: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        sc = self.scorers[name]
        t0 = time.perf_counter()
        r = sc.score_wave(wave)
        if not np.isfinite(r["p"]) or not np.isfinite(r["segment_p"]).all():
            raise ValueError("Model produced non-finite scores")
        ms = (time.perf_counter() - t0) * 1000
        a = {"model_name": name, "model_version": self.entries[name]["version"], "score": r["p"],
             "assessment": r["decision"], "calibration_method": sc.art.calibration["method"],
             "temperature": sc.art.calibration["temperature"],
             "thresholds": {"t_low": sc.three_state.t_low, "t_high": sc.three_state.t_high,
                            "eer_threshold": sc.art.val_threshold_p},
             "latency_ms": ms, "n_windows": len(r["segments"])}
        return a, r

    def preprocess(self, raw: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
        assert self.pre is not None, "no models registered"
        p = self.pre((raw, sr))
        return p.wave, p.meta

    def analyze(self, raw: np.ndarray, sr: int, models: list[str] | None, explain: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        wave, meta = self.preprocess(raw, sr)
        names = [m for m in (models or list(self.scorers)) if m in self.scorers]
        if not names:
            raise ValueError("none of the requested models are registered")
        primary = self.primary if self.primary in names else names[0]
        assessments, raw_res = [], {}
        for n in names:
            a, r = self._assess(n, wave)
            assessments.append(a)
            raw_res[n] = r
        prim = next(a for a in assessments if a["model_name"] == primary)
        decisions = [a["assessment"] for a in assessments]
        domain: Domain = "not_available"
        bucket = meta["quality"]["bucket"]
        if primary in self.domains:
            domain = "not_evaluated"
            if bucket not in {"too_short", "silent"}:
                flag = self.domains[primary].flag(self.scorers[primary].embed_wave(wave)[None, :])[0]
                domain = "out_of_distribution" if flag else "in_distribution"
        overall, reasons = decide(prim["assessment"], decisions, bucket, domain, self.profile)
        scores = np.array([a["score"] for a in assessments])
        dur = len(wave) / self.pre.cfg.sample_rate  # type: ignore[union-attr]
        segs = {}
        for n in names:
            r = raw_res[n]
            sc = self.scorers[n]
            tl = timeline(r["segment_p"], r["segments"], dur, sc.art.val_threshold_p,
                          segment_s=self.pre.cfg.segment_s)  # type: ignore[union-attr]
            segs[n] = tl
        occ = None
        if explain:
            sc = self.scorers[primary]
            stride = max(0.25, dur / 40)
            occ = occlusion_wave(lambda w: sc.score_wave(w)["p"], wave, self.pre.cfg.sample_rate,  # type: ignore[union-attr]
                                 width_s=max(0.5, stride * 2), stride_s=stride)
        return {"assessment": overall, "calibrated_score": prim["score"], "primary_model": primary,
                "model_assessments": assessments,
                "uncertainty": {"model_spread": float(scores.std()) if len(scores) > 1 else 0.0,
                                "agreement": float(np.mean([d == prim["assessment"] for d in decisions])),
                                "ood_flag": {"out_of_distribution": True, "in_distribution": False}.get(domain),
                                "domain_status": domain},
                "policy": POLICY_VERSION, "scope": self.profile, "reasons": reasons,
                "input_quality_warnings": quality_warnings(meta["quality"]), "quality": meta["quality"],
                "segments": segs, "occlusion": occ, "processing_ms": (time.perf_counter() - t0) * 1000}

    def robustness_test(self, raw: np.ndarray, sr: int, model: str | None, transform: str, param: str,
                        audio_key: str) -> dict[str, Any]:
        wave, _ = self.preprocess(raw, sr)
        name = model or self.primary
        if name not in self.scorers:
            raise ValueError(f"unknown model {name!r}")
        t = robustness.get(self.suite, transform, param)
        before, _ = self._assess(name, wave)  # type: ignore[arg-type]
        after, _ = self._assess(name, t(wave, self.pre.cfg.sample_rate, audio_key))  # type: ignore[arg-type,union-attr]
        return {"model_name": name, "before": before, "after": after}
