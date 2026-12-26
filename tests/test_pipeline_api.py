"""End-to-end on a tiny toy corpus: train -> registry -> locked evaluation -> API contract tests."""

from __future__ import annotations

import io
import json
import logging
import re
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from vf.config import REPO_ROOT, load_config
from vf.data import splits
from vf.data.manifest import load_license_ids
from vf.serve.db import AudioFile, now
from vf.serve.worker import process_one, sweep_expired

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory, toy_manifest: pd.DataFrame, toy_dir: Path) -> dict:
    ws = tmp_path_factory.mktemp("ws")
    df = toy_manifest[toy_manifest["duration"] >= 1.0]
    d, meta = splits.speaker_grouped(df, seed=0, ratios=(0.5, 0.25, 0.25))
    splits.save_split(d, meta, ws / "splits", load_license_ids(REPO_ROOT / "data/license_log.yaml"))
    ov = [f"paths.audio_root={toy_dir}", f"paths.splits_dir={ws / 'splits'}", f"paths.runs_dir={ws / 'runs'}",
          f"paths.registry={ws / 'registry.jsonl'}", f"paths.feature_cache={ws / 'cache'}",
          f"paths.locked_dir={ws / 'locked'}", "train.epochs=2", "train.batch_size=8", "abstention.min_support=2",
          "experiment.split=speaker/default"]
    from vf.train.run import run_experiment

    s1 = run_experiment(load_config(REPO_ROOT / "configs/experiments/EXP-001.yaml", overrides=ov), [1])
    s2 = run_experiment(load_config(REPO_ROOT / "configs/experiments/EXP-010.yaml",
                                    overrides=ov + ["model.params.kind=lr"]), [1])
    reg = {"models": [{"name": "lfcc_lcnn", "version": "test-1", "run_dir": s1["runs"][0]["run_dir"], "primary": True,
                       "trained_on": "pytest toy"},
                      {"name": "lr_lfcc", "version": "test-1", "run_dir": s2["runs"][0]["run_dir"], "primary": False,
                       "trained_on": "pytest toy"}]}
    (ws / "registry.yaml").write_text(yaml.safe_dump(reg))
    return {"ws": ws, "ov": ov, "s1": s1, "s2": s2, "toy_dir": toy_dir, "df": d}


def test_registry_records_everything(workspace: dict) -> None:
    rec = [json.loads(line) for line in (workspace["ws"] / "registry.jsonl").read_text().splitlines()]
    assert {r["exp_id"] for r in rec} == {"EXP-001", "EXP-010"}
    for r in rec:
        for k in ("architecture", "dataset_version", "split_manifest_hash", "preprocessing_version", "hyperparameters",
                  "seed", "duration_s", "val_metrics", "checkpoint_path", "checkpoint_sha256", "code_commit", "hardware"):
            assert r[k] not in (None, ""), k


def test_run_artifacts_fixed_on_validation(workspace: dict) -> None:
    from vf.inference import RunArtifacts

    art = RunArtifacts.load(workspace["s1"]["runs"][0]["run_dir"])
    assert art.calibration["fitted_on"] == "val" and art.three_state["fitted_on"] == "val"
    assert 0 <= art.val_threshold_p <= 1


def test_locked_evaluation_flow(workspace: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from vf.data.guard import LockedSplitError
    from vf.eval.evaluate import evaluate_run

    run = workspace["s1"]["runs"][0]["run_dir"]
    res = evaluate_run(run, "speaker/default", "val", n_boot=50)  # unprotected: always allowed
    assert "eer" in res["slices"]["all_core"]
    with pytest.raises(LockedSplitError):
        evaluate_run(run, "speaker/default", "test", n_boot=50)
    monkeypatch.setenv("VF_LOCKED_EVAL", "1")
    res = evaluate_run(run, "speaker/default", "test", n_boot=50)
    assert res["threshold_source"] == "validation"
    with pytest.raises(LockedSplitError, match="already evaluated"):
        evaluate_run(run, "speaker/default", "test", n_boot=50)


def test_robustness_suite_deterministic(workspace: dict) -> None:
    from vf.eval.robustness import default_suite

    x = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    for t in default_suite():
        a, b = t(x, 16000, "clip"), t(x, 16000, "clip")
        assert np.array_equal(a, b) and len(a) == len(x), t.key


# ------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client(workspace: dict) -> TestClient:
    from vf.serve.app import create_app
    from vf.serve.settings import Settings

    st = Settings(database_url=f"sqlite:///{workspace['ws'] / 'api.db'}", storage_dir=str(workspace["ws"] / "store"),
                  encryption_key=None, model_registry=str(workspace["ws"] / "registry.yaml"), embedded_worker=True,
                  max_upload_mb=2, max_duration_s=30)
    with TestClient(create_app(st)) as c:
        yield c


def _wav_bytes(workspace: dict, idx: int = 0) -> bytes:
    row = workspace["df"][workspace["df"]["duration"] > 2].iloc[idx]
    x, sr = sf.read(workspace["toy_dir"] / row["file_path"])
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV")
    return buf.getvalue()


def _wait(client: TestClient, url: str, timeout: float = 60) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(url).json()
        if r["status"] in {"done", "failed", "expired", "cancelled"}:
            return r
        time.sleep(0.2)
    raise TimeoutError(url)


def test_health_and_models(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "models_loaded": 2, "version": "0.1.0"}
    m = client.get("/models").json()
    assert {x["name"] for x in m["models"]} == {"lfcc_lcnn", "lr_lfcc"}
    assert any(t["name"] == "mp3" for t in m["transforms"])
    assert m["upload_policy"]["default_retention_h"] == 0
    assert m["upload_policy"]["max_upload_mb"] == 2


def test_upload_validation(client: TestClient, workspace: dict) -> None:
    ok = _wav_bytes(workspace)
    assert client.post("/audio/upload", files={"file": ("a.wav", ok)}, data={"consent": "false"}).status_code == 400
    assert client.post("/audio/upload", files={"file": ("a.wav", b"not audio at all" * 10)},
                       data={"consent": "true"}).status_code == 415
    assert client.post("/audio/upload", files={"file": ("a.wav", b"RIFF" + b"\0" * 4 + b"WAVE" + b"\0" * 64)},
                       data={"consent": "true"}).status_code == 422
    assert client.post("/audio/upload", files={"file": ("a.wav", b"RIFF" + b"\0" * (3 * 1024 * 1024))},
                       data={"consent": "true"}).status_code == 413


def test_full_flow_neutral_language_and_privacy(client: TestClient, workspace: dict,
                                                caplog: pytest.LogCaptureFixture) -> None:
    data = _wav_bytes(workspace, 1)
    with caplog.at_level(logging.INFO):
        up = client.post("/audio/upload", files={"file": ("clip.wav", data)}, data={"consent": "true", "retention_hours": "1"})
        assert up.status_code == 201, up.text
        aid = up.json()["audio_id"]
        job = client.post("/analysis/run", json={"audio_id": aid}).json()
        res = _wait(client, f"/analysis/{job['id']}")
    assert res["status"] == "done", res
    assert res["assessment"] in {"likely_genuine", "likely_synthetic", "inconclusive"}
    assert 0 <= res["calibrated_score"] <= 1 and len(res["model_assessments"]) == 2
    assert res["recording"] == {"status": "retained", "retain_until": up.json()["retain_until"]}
    for a in res["model_assessments"]:
        assert a["thresholds"]["source"] == "validation" and a["calibration_method"] == "temperature"
    text = json.dumps(res).lower()
    for banned in ("authenticity verified", "verified authentic", "is authentic", "proven", "proves",
                   "confirmed genuine", "confirmed fake", '"fake"', '"real"'):
        assert re.search(rf"\b{re.escape(banned)}\b" if banned.isalpha() else re.escape(banned), text) is None, banned
    assert "not proof" in res["disclaimer"]
    seg = client.get(f"/analysis/{job['id']}/segments").json()
    assert seg["n_effective_windows"] >= 1 and seg["occlusion"] is not None and "not proof" in seg["attribution_caveat"]
    rob = client.post("/robustness/test", json={"audio_id": aid, "transform": "mp3", "param": "32kbps"}).json()
    rr = _wait(client, f"/robustness/{rob['id']}")
    assert rr["status"] == "done" and rr["before"] and rr["after"]
    # privacy: raw audio never reaches the logs, and stored audio is encrypted
    blob = (data[:16]).hex()
    assert all(blob not in r.getMessage() for r in caplog.records)
    stored = list((workspace["ws"] / "store").iterdir())
    assert stored and all(data[44:200] not in p.read_bytes() for p in stored)
    d = client.delete(f"/audio/{aid}").json()
    assert d["audio_deleted"]
    assert client.get(f"/analysis/{job['id']}").json()["recording"]["status"] == "deleted"
    assert client.post("/analysis/run", json={"audio_id": aid}).status_code == 410


def test_ephemeral_retention_deletes_after_analysis(client: TestClient, workspace: dict) -> None:
    up = client.post("/audio/upload", files={"file": ("c.wav", _wav_bytes(workspace, 2))},
                     data={"consent": "true"}).json()
    aid = up["audio_id"]
    state = client.app.state
    sweep_expired(state.sf, state.storage)
    with state.sf() as s:
        key = s.get(AudioFile, aid).storage_key
    assert key is not None and (state.storage.root / key).is_file()
    assert client.post("/robustness/test", json={"audio_id": aid, "transform": "mp3",
                                                 "param": "32kbps"}).status_code == 410
    job = client.post("/analysis/run", json={"audio_id": aid, "models": ["lr_lfcc"], "explain": False}).json()
    result = _wait(client, f"/analysis/{job['id']}")
    assert result["status"] == "done"
    assert result["recording"]["status"] == "deleted"
    assert [m["model_name"] for m in result["model_assessments"]] == ["lr_lfcc"]
    assert not (state.storage.root / key).exists()
    assert client.post("/analysis/run", json={"audio_id": aid}).status_code == 410


def test_expired_recording_is_deleted_with_jobs_still_queued(workspace: dict) -> None:
    from vf.serve.app import create_app
    from vf.serve.settings import Settings

    root = workspace["ws"]
    app = create_app(Settings(database_url=f"sqlite:///{root / 'expiry.db'}", storage_dir=str(root / "expiry"),
                              model_registry=str(root / "registry.yaml"), embedded_worker=False,
                              encryption_key=Fernet.generate_key().decode()))
    with TestClient(app) as c:
        up = c.post("/audio/upload", files={"file": ("clip.wav", _wav_bytes(workspace))},
                    data={"consent": "true", "retention_hours": "1"}).raise_for_status().json()
        aid = up["audio_id"]
        analysis = c.post("/analysis/run", json={"audio_id": aid}).raise_for_status().json()["id"]
        robustness = c.post("/robustness/test", json={"audio_id": aid, "transform": "mp3", "param": "32kbps"})
        robustness_id = robustness.raise_for_status().json()["id"]
        with app.state.sf() as s:
            audio = s.get(AudioFile, aid)
            key = audio.storage_key
            audio.retain_until = now() - timedelta(seconds=1)
            audio.created_at = audio.retain_until - timedelta(hours=1)
            s.commit()
        assert c.get(f"/analysis/{analysis}").json()["recording"]["status"] == "expired"
        assert sweep_expired(app.state.sf, app.state.storage) == 1
        assert not (app.state.storage.root / key).exists()
        for path in (f"/analysis/{analysis}", f"/robustness/{robustness_id}"):
            assert c.get(path).raise_for_status().json()["status"] == "expired"
        assert not process_one(app.state.sf, app.state.runtime, app.state.storage)


def test_openapi_contract(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    paths = set(spec["paths"])
    assert {f"/v1{path}" for path in ("/audio/upload", "/analysis/run", "/analysis/{analysis_id}",
            "/analysis/{analysis_id}/segments", "/robustness/test", "/models", "/health", "/audio/{audio_id}")} <= paths
    enum = spec["components"]["schemas"]["AnalysisResultOut"]["properties"]["assessment"]["anyOf"][0]["enum"]
    assert set(enum) == {"likely_genuine", "likely_synthetic", "inconclusive"}


def test_session_isolation_versioned_api_and_security_headers(client: TestClient, workspace: dict) -> None:
    owner = client.post("/v1/audio/upload", files={"file": ("recording.wav", _wav_bytes(workspace))},
                        data={"consent": "true", "retention_hours": "1"}).raise_for_status()
    audio_id = owner.json()["audio_id"]
    header = {"Idempotency-Key": "isolation-test"}
    request = {"audio_id": audio_id, "models": ["lr_lfcc"], "explain": False}
    started = client.post("/v1/analysis/run", json=request, headers=header).raise_for_status()
    analysis_id = started.json()["id"]
    assert started.headers["cache-control"] == "no-store" and started.headers["x-request-id"]
    assert client.post("/v1/analysis/run", json=request, headers=header).json()["id"] == analysis_id
    assert client.post("/v1/analysis/run", json={**request, "explain": True}, headers=header).status_code == 409
    other = TestClient(client.app)
    try:
        assert other.get(f"/v1/analysis/{analysis_id}").status_code == 401
        forbidden = other.post("/v1/session", headers={"Origin": "https://unrelated.invalid"})
        assert forbidden.status_code == 403 and forbidden.json()["code"] == "origin_forbidden"
        response = other.post("/v1/session").raise_for_status()
        cookie = response.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert other.get("/v1/analyses").json() == []
        assert other.post("/v1/analysis/run", json=request).status_code == 404
        assert other.get(f"/v1/analysis/{analysis_id}/segments").status_code == 404
        assert other.get(f"/v1/analyses/{analysis_id}/report").status_code == 404
        assert other.post(f"/v1/jobs/{analysis_id}/cancel").status_code == 404
        assert other.delete(f"/v1/audio/{audio_id}").status_code == 404
    finally:
        other.close()
    result = _wait(client, f"/v1/analysis/{analysis_id}")
    assert result["status"] == "done" and result["scope"] == "demo"
    assert result["uncertainty"]["domain_status"] == "not_available"
    assert result["uncertainty"]["ood_flag"] is None
    report = client.get(f"/v1/analyses/{analysis_id}/report").raise_for_status().json()
    assert report["report_version"] == "1" and report["provenance"]["models"]
    assert "audio_id" not in report and "recording" not in report
    assert client.delete(f"/v1/audio/{audio_id}?purge_results=true").status_code == 200


def test_recovered_lease_and_revoked_session_cleanup(workspace: dict) -> None:
    from vf.serve.app import create_app
    from vf.serve.db import AnalysisResult, SegmentResult
    from vf.serve.jobs import claim, fenced_update, terminal_values
    from vf.serve.settings import Settings

    root = workspace["ws"]
    app = create_app(Settings(database_url=f"sqlite:///{root / 'lease.db'}", storage_dir=str(root / "lease"),
                              model_registry=str(root / "registry.yaml"), embedded_worker=False, secure_cookies=True,
                              encryption_key=Fernet.generate_key().decode()))
    with TestClient(app, base_url="https://testserver") as browser:
        upload = browser.post("/v1/audio/upload", files={"file": ("clip.wav", _wav_bytes(workspace))},
                              data={"consent": "true", "retention_hours": "1"}).raise_for_status()
        assert "secure" in upload.headers["set-cookie"].lower()
        audio_id = upload.json()["audio_id"]
        payload = {"audio_id": audio_id, "models": ["lr_lfcc"], "explain": False}
        job_id = browser.post("/v1/analysis/run", json=payload).raise_for_status().json()["id"]
        with app.state.sf() as db:
            abandoned = claim(db, lease_seconds=-1)
            assert abandoned and abandoned.id == job_id
        assert process_one(app.state.sf, app.state.runtime, app.state.storage, app.state.settings)
        job = browser.get(f"/v1/analysis/{job_id}").raise_for_status().json()
        assert job["status"] == "done" and job["attempts"] == 2
        with app.state.sf.begin() as db:
            assert not fenced_update(db, abandoned, terminal_values("done"))
            assert db.query(SegmentResult).filter_by(analysis_id=job_id).count() == 1
        assert browser.delete("/v1/session").status_code == 204
        assert browser.get(f"/v1/analysis/{job_id}").status_code == 401
        assert sweep_expired(app.state.sf, app.state.storage) == 1
        with app.state.sf() as db:
            assert db.get(AudioFile, audio_id) is None and db.get(AnalysisResult, job_id) is None


def test_model_domain_artifact_is_pinned_and_forces_abstention(workspace: dict) -> None:
    from vf.inference import Scorer
    from vf.serve.runtime import ModelRuntime
    from vf.utils.repro import sha256_file

    root = workspace["ws"]
    registry = yaml.safe_load((root / "registry.yaml").read_text())
    model = registry["models"][0]
    scorer = Scorer(model["run_dir"])
    dimension = scorer.embed_wave(np.zeros(scorer.cfg.audio.segment_samples, dtype=np.float32)).size
    domain = root / "domain.json"
    artifact = {"method": "mahalanobis", "checkpoint_sha256": scorer.art.checkpoint_sha256,
                "preprocessing_version": scorer.art.preprocessing_version, "fitted_on": "val",
                "means": np.full((2, dimension), 500.0).tolist(),
                "precision": np.eye(dimension).tolist(), "threshold": 1.0}
    domain.write_text(json.dumps(artifact))
    model.update(ood_path=str(domain), ood_sha256=sha256_file(domain))
    path = root / "domain-registry.yaml"
    path.write_text(yaml.safe_dump(registry))
    waveform, rate = sf.read(io.BytesIO(_wav_bytes(workspace)))
    result = ModelRuntime(path).analyze(waveform, rate, [model["name"]], False)
    assert result["uncertainty"]["domain_status"] == "out_of_distribution"
    assert result["assessment"] == "inconclusive"
    assert "out_of_distribution" in result["reasons"]
    domain.write_text(json.dumps({**artifact, "threshold": 2.0}))
    with pytest.raises(ValueError, match="artifact size or hash"):
        ModelRuntime(path)


def test_resume_retrains_over_an_orphan_checkpoint(workspace: dict) -> None:
    """F-003: a run stopped before run.json was written leaves a checkpoint that must never be reused."""
    from vf.inference import RunArtifacts
    from vf.train.run import run_experiment

    cfg = load_config(REPO_ROOT / "configs/experiments/EXP-010.yaml",
                      overrides=workspace["ov"] + ["model.params.kind=lr", "experiment.name=orphan_check"])
    run_dir = workspace["ws"] / "runs" / "EXP-010" / "orphan_check" / "seed3"
    run_dir.mkdir(parents=True)
    (run_dir / "model.joblib").write_bytes(b"interrupted")
    run_experiment(cfg, [3], resume=True)
    art = RunArtifacts.load(run_dir)
    assert (run_dir / "model.joblib").read_bytes() != b"interrupted"
    assert art.checkpoint_sha256


def test_inline_worker_finishes_jobs_in_the_request(workspace: dict) -> None:
    from cryptography.fernet import Fernet

    from vf.serve.app import create_app
    from vf.serve.settings import Settings

    store = workspace["ws"] / "inline-store"
    st = Settings(database_url=f"sqlite:///{workspace['ws'] / 'inline.db'}", storage_dir=str(store),
                  encryption_key=Fernet.generate_key().decode(),
                  model_registry=str(workspace["ws"] / "registry.yaml"), embedded_worker=False, inline_worker=True)
    with TestClient(create_app(st)) as c:
        def upload(hours: str) -> str:
            return c.post("/v1/audio/upload", files={"file": ("a.wav", _wav_bytes(workspace))},
                          data={"consent": "true", "retention_hours": hours}).json()["audio_id"]

        once = upload("0")
        assert c.post("/v1/analysis/run", json={"audio_id": once, "explain": True}).status_code == 422
        job = c.post("/v1/analysis/run", json={"audio_id": once, "explain": False}).json()
        assert job["status"] == "done"
        assert c.get(f"/v1/analysis/{job['id']}").json()["assessment"] and not list(store.iterdir())
        kept = upload("1")
        change = c.get("/v1/models").json()["transforms"][0]
        test = c.post("/v1/robustness/test", json={"audio_id": kept, "transform": change["name"],
                                                    "param": change["params"][0]}).json()
        assert test["status"] == "done" and len(list(store.iterdir())) == 1
        assert c.delete("/v1/session").status_code == 204 and not list(store.iterdir())


def test_database_audio_needs_postgresql() -> None:
    from vf.serve.settings import Settings

    with pytest.raises(ValueError, match="PostgreSQL"):
        Settings(audio_storage="database", database_url="sqlite:///x.db", encryption_key="x")
