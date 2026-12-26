"""Versioned, session-owned API for uploads, inference, and derived results."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Annotated, Any, cast

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from vf import __version__
from vf.audio.quality import quality_warnings
from vf.serve import schemas as S
from vf.serve.auth import COOKIE_NAME, current_session, require_session, start_session
from vf.serve.db import (
    AnalysisResult,
    AnonymousSession,
    AudioFile,
    RobustnessResult,
    make_session_factory,
    now,
)
from vf.serve.http import ERROR_CODES, setup_http
from vf.serve.jobs import (
    PENDING,
    TERMINAL,
    Job,
    enforce_queue_limits,
    enqueue,
    existing_request,
    find_audio,
    find_job,
    lock_user,
    reserve_write,
    terminal_values,
    terminate_for_audio,
    utc,
)
from vf.serve.policy import POLICY_VERSION
from vf.serve.runtime import ModelRuntime
from vf.serve.settings import Settings
from vf.serve.storage import make_storage
from vf.serve.validation import UploadError, decode_upload
from vf.serve.worker import EmbeddedWorker, InlineWorker, clean_temporary, delete_audio

Idempotency = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


def _summary(job: Job) -> S.JobSummary:
    return S.JobSummary(id=job.id, audio_id=job.audio_id, status=cast(S.Status, job.status),
                        created_at=utc(job.created_at), started_at=utc(job.started_at) if job.started_at else None,
                        finished_at=utc(job.finished_at) if job.finished_at else None, attempts=job.attempts,
                        error_code=job.error_code, error=job.error if job.error_code else None)


def _retention(audio: AudioFile) -> S.RecordingRetention:
    if audio.storage_key is None:
        return S.RecordingRetention(status="deleted")
    if audio.ephemeral:
        return S.RecordingRetention(status="temporary")
    return S.RecordingRetention(status="expired" if audio.expired else "retained",
                                retain_until=audio.retention_timestamp)


def create_app(settings: Settings | None = None, runtime: ModelRuntime | None = None) -> FastAPI:
    st = settings or Settings()
    rt = runtime or ModelRuntime(st.model_registry, profile=st.profile)
    sf = make_session_factory(st.database_url, auto_migrate=st.auto_migrate)
    storage = make_storage(st, sf)
    inline = InlineWorker(sf, rt, storage, st) if st.inline_worker else None
    policy = S.UploadPolicy(max_upload_mb=st.max_upload_mb, min_duration_s=st.min_duration_s,
                            max_duration_s=st.max_duration_s, default_retention_h=st.default_retention_h,
                            max_retention_h=st.max_retention_h)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker = EmbeddedWorker(sf, rt, storage, settings=st) if st.embedded_worker else None
        app.state.worker = worker
        if worker:
            worker.start()
        try:
            yield
        finally:
            if worker:
                worker.stop.set()
                await run_in_threadpool(worker.join)

    app = FastAPI(title="VoiceForensics API", version=__version__, lifespan=lifespan)
    setup_http(app, st)
    app.add_middleware(CORSMiddleware, allow_origins=list(st.allowed_origins), allow_credentials=True,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "Idempotency-Key"])
    app.state.settings, app.state.runtime, app.state.sf, app.state.storage = st, rt, sf, storage
    api = APIRouter(responses={code: {"model": S.ErrorResponse} for code in ERROR_CODES})

    def db() -> Iterator[Session]:
        with sf() as session:
            yield session

    def session(request: Request, s: Session = Depends(db)) -> AnonymousSession:
        return require_session(request, s)

    def accept(s: Session, job: Job) -> S.JobAccepted:
        job_id, status = job.id, job.status
        if inline and status in PENDING:
            s.rollback()  # hand the connection back while the models run
            status = inline.finish(type(job), job_id)
        return S.JobAccepted(id=job_id, status=cast(S.Status, status))

    def require_models() -> None:
        if not rt.scorers:
            raise HTTPException(503, "No analysis models are available.")

    def deadline(auth: AnonymousSession, audio: AudioFile):
        hard_limit = min(now() + timedelta(seconds=st.max_job_seconds), utc(auth.expires_at))
        return hard_limit if audio.ephemeral else min(hard_limit, audio.retention_timestamp)

    def spec(names: list[str], audio: AudioFile) -> dict:
        return {"models": rt.model_refs(names), "policy": POLICY_VERSION, "scope": rt.profile,
                "duration_s": audio.duration_s, "preprocessing": rt.scorers[names[0]].art.preprocessing_version}

    def ensure_recording(audio: AudioFile, *, retained: bool = False) -> None:
        if audio.storage_key is None or audio.expired or (retained and audio.ephemeral):
            raise HTTPException(410, "This recording is no longer available for the requested analysis.")

    def find_any_job(s: Session, owner: str, job_id: str) -> Job:
        try:
            return find_job(s, AnalysisResult, owner, job_id)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        return find_job(s, RobustnessResult, owner, job_id)

    def analysis_response(job: AnalysisResult) -> S.AnalysisResultOut:
        out = S.AnalysisResultOut(**_summary(job).model_dump(),
                                 recording=_retention(job.audio) if job.audio else None)
        if job.status == "done":
            r = job.result
            out.assessment, out.calibrated_score = r["assessment"], r["calibrated_score"]
            out.primary_model = r["primary_model"]
            out.model_assessments = [S.ModelAssessment(**a) for a in r["model_assessments"]]
            out.uncertainty = S.Uncertainty(**r["uncertainty"])
            out.input_quality_warnings = r["input_quality_warnings"]
            out.processing_ms = r["processing_ms"]
            out.policy, out.scope, out.reasons = r.get("policy"), r.get("scope"), r.get("reasons", [])
            out.provenance, out.quality = r.get("provenance"), r.get("quality")
        return out

    @api.get("/health", response_model=S.Health)
    def health() -> S.Health:
        return S.Health(status="ok", models_loaded=len(rt.scorers), version=__version__)

    @api.get("/ready")
    def ready(s: Session = Depends(db)) -> dict[str, str]:
        try:
            s.execute(text("SELECT 1"))
            dependencies = (rt.scorers, shutil.which("ffmpeg"), shutil.which("ffprobe"),
                            storage.root.is_dir(), shutil.disk_usage(storage.root).free >= 1024**2)
            if not all(dependencies):
                raise HTTPException(503, "A required service is unavailable.")
        except (SQLAlchemyError, OSError):
            raise HTTPException(503, "A required service is unavailable.") from None
        return {"status": "ready", "profile": rt.profile}

    @api.get("/models", response_model=S.ModelsOut)
    def models() -> S.ModelsOut:
        if inline:
            inline.sweep()
        return S.ModelsOut(models=[S.ModelInfo(**m) for m in rt.info()],
                           transforms=[S.TransformInfo(**t) for t in rt.transforms()], upload_policy=policy)

    @api.get("/capabilities")
    def capabilities() -> dict[str, Any]:
        return {"profile": rt.profile, "formats": ["wav", "mp3", "flac"], "upload": policy.model_dump(),
                "policy": POLICY_VERSION, "history": True, "reports": True, "cancel": True}

    @api.get("/session", response_model=S.SessionInfo)
    def session_status(auth: AnonymousSession = Depends(session)) -> S.SessionInfo:
        return S.SessionInfo(expires_at=utc(auth.expires_at))

    @api.post("/session", response_model=S.SessionInfo)
    def create_session(request: Request, response: Response, s: Session = Depends(db)) -> S.SessionInfo:
        if inline:
            inline.sweep()
        auth = current_session(request, s)
        if auth is None:
            auth = start_session(response, s, st)
            s.commit()
        return S.SessionInfo(expires_at=utc(auth.expires_at))

    @api.delete("/session", status_code=204)
    def revoke_session(response: Response, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> None:
        reserve_write(s)
        lock_user(s, auth.user_id)
        auth.expires_at = now()
        s.commit()
        if inline:
            inline.next_sweep = 0  # delete this session's data now
            inline.sweep()
        response.delete_cookie(COOKIE_NAME, secure=st.secure_cookies, httponly=True, samesite="strict")

    @api.post("/audio/upload", response_model=S.UploadResponse, status_code=201)
    def upload(request: Request, response: Response, file: UploadFile = File(...), consent: bool = Form(False),
               retention_hours: float = Form(-1.0, allow_inf_nan=False), s: Session = Depends(db)) -> S.UploadResponse:
        if not consent:
            raise HTTPException(400, "Confirm that you have the right to submit this recording.")
        if inline:
            inline.sweep()
        data = file.file.read(int(st.max_upload_mb * 1024 * 1024) + 1)
        try:
            meta, wave = decode_upload(data, st)
        except UploadError as exc:
            raise HTTPException(exc.status, exc.message) from None
        hours = st.default_retention_h if retention_hours < 0 else min(retention_hours, st.max_retention_h)
        q = rt.pre((wave, meta.sample_rate)).meta["quality"] if rt.pre else {}
        reserve_write(s)
        auth = current_session(request, s) or start_session(response, s, st)
        lock_user(s, auth.user_id)
        stored = s.scalar(select(func.sum(AudioFile.size_bytes)).where(
            AudioFile.user_id == auth.user_id, AudioFile.storage_key.is_not(None),
        )) or 0
        if stored + meta.size_bytes > st.max_stored_mb * 1024**2:
            raise HTTPException(429, "Your storage quota is full. Delete a recording and try again.")
        created = now()
        try:
            storage_key = storage.put(data)
        except OSError:
            raise HTTPException(503, "Audio storage is temporarily unavailable.") from None
        audio = AudioFile(sha256=hashlib.sha256(data).hexdigest(), user_id=auth.user_id, format=meta.format,
                          duration_s=meta.duration_s, sample_rate=meta.sample_rate, channels=meta.channels,
                          size_bytes=meta.size_bytes, consent=True, storage_key=storage_key, quality=q,
                          created_at=created, retain_until=min(created + timedelta(hours=hours), utc(auth.expires_at)))
        try:
            s.add(audio)
            s.commit()
        except SQLAlchemyError:
            try:
                storage.delete(storage_key)
            except OSError:
                pass  # The worker reconciles old unreferenced storage objects.
            raise HTTPException(503, "The recording could not be saved. Try again.") from None
        return S.UploadResponse(audio_id=audio.id, format=audio.format, duration_s=audio.duration_s,
                                sample_rate=audio.sample_rate, channels=audio.channels,
                                quality_warnings=quality_warnings(q) if q else [],
                                retain_until=audio.retain_until, consent=True)

    @api.post("/analysis/run", response_model=S.JobAccepted, status_code=202)
    def run(req: S.AnalysisRequest, idempotency_key: Idempotency = None, auth: AnonymousSession = Depends(session),
            s: Session = Depends(db)) -> S.JobAccepted:
        reserve_write(s)
        lock_user(s, auth.user_id)
        audio = find_audio(s, auth.user_id, req.audio_id, lock=True)
        match = existing_request(s, AnalysisResult, auth.user_id, idempotency_key, req.model_dump())
        if match is not None:
            return S.JobAccepted(id=match.id, status=cast(S.Status, match.status))
        ensure_recording(audio)
        require_models()
        if inline and req.explain:
            raise HTTPException(422, "The view of which parts matter most is not available on this server.")
        names = list(dict.fromkeys(req.models or rt.scorers))
        if set(names) - rt.scorers.keys():
            raise HTTPException(422, "One or more selected models are unavailable.")
        if audio.ephemeral and s.scalar(select(AnalysisResult.id).where(AnalysisResult.audio_id == audio.id).limit(1)):
            raise HTTPException(409, "A temporary recording supports one analysis.")
        job = AnalysisResult(audio_id=audio.id, requested_models=names, explain=req.explain,
                             deadline=deadline(auth, audio), spec=spec(names, audio))
        return accept(s, enqueue(s, auth.user_id, job, idempotency_key, req.model_dump(), st))

    @api.get("/analysis/{analysis_id}", response_model=S.AnalysisResultOut)
    def get_analysis(analysis_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> S.AnalysisResultOut:
        return analysis_response(cast(AnalysisResult, find_job(s, AnalysisResult, auth.user_id, analysis_id)))

    @api.get("/analyses", response_model=list[S.HistoryItem])
    def history(limit: int = Query(20, ge=1, le=50), offset: int = Query(0, ge=0),
                auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> list[S.HistoryItem]:
        query = select(AnalysisResult).join(AudioFile).where(AudioFile.user_id == auth.user_id)
        return [S.HistoryItem(**_summary(job).model_dump(), assessment=cast(S.Assessment | None, job.assessment),
                              recording=_retention(job.audio))
                for job in s.scalars(query.order_by(AnalysisResult.created_at.desc(), AnalysisResult.id)
                                     .offset(offset).limit(limit))]

    @api.get("/analyses/{analysis_id}/report")
    def report(analysis_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> dict:
        job = cast(AnalysisResult, find_job(s, AnalysisResult, auth.user_id, analysis_id))
        if job.status != "done":
            raise HTTPException(409, "The analysis must finish before a report can be exported.")
        result = analysis_response(job).model_dump(mode="json", exclude={"audio_id", "recording"})
        return {"report_version": "1", **result}

    @api.delete("/analyses/{analysis_id}", status_code=204)
    def delete_analysis(analysis_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> None:
        reserve_write(s)
        job = find_job(s, AnalysisResult, auth.user_id, analysis_id, lock=True)
        if job.status not in TERMINAL:
            raise HTTPException(409, "Cancel the job before deleting its result.")
        s.delete(job)
        s.commit()

    @api.get("/analysis/{analysis_id}/segments", response_model=S.SegmentsOut)
    def get_segments(analysis_id: str, model: str | None = None, auth: AnonymousSession = Depends(session),
                     s: Session = Depends(db)) -> S.SegmentsOut:
        job = cast(AnalysisResult, find_job(s, AnalysisResult, auth.user_id, analysis_id))
        if job.status != "done":
            raise HTTPException(409, "The analysis must finish before opening its timeline.")
        r = job.result
        name = model or r["primary_model"]
        if name not in r["segments"]:
            raise HTTPException(404, "Timeline not found.")
        tl = r["segments"][name]
        occ = r.get("occlusion") if name == r["primary_model"] else None
        return S.SegmentsOut(analysis_id=job.id, model_name=name, frame_s=tl["frame_s"], t=tl["t"],
                             max_p=[None if v != v else v for v in tl["max_p"]], smooth_p=tl["smooth_p"],
                             consistent=tl["consistent"], regions=[S.Region(**g) for g in tl["regions"]],
                             windows=[S.Window(**w) for w in tl["windows"]], n_windows=tl["n_windows"],
                             n_effective_windows=tl["n_effective_windows"], threshold=tl["threshold"],
                             occlusion=S.Occlusion(**occ) if occ else None)

    @api.post("/robustness/test", response_model=S.JobAccepted, status_code=202)
    def robustness_test(req: S.RobustnessRequest, idempotency_key: Idempotency = None,
                        auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> S.JobAccepted:
        reserve_write(s)
        lock_user(s, auth.user_id)
        audio = find_audio(s, auth.user_id, req.audio_id, lock=True)
        match = existing_request(s, RobustnessResult, auth.user_id, idempotency_key, req.model_dump())
        if match is not None:
            return S.JobAccepted(id=match.id, status=cast(S.Status, match.status))
        ensure_recording(audio, retained=True)
        require_models()
        valid = {(t["name"], p) for t in rt.transforms() for p in t["params"]}
        name = req.model or rt.primary
        if (req.transform, req.param) not in valid or not name or name not in rt.scorers:
            raise HTTPException(422, "Select a supported transform, parameter and model.")
        job = RobustnessResult(audio_id=audio.id, model_name=name, transform=req.transform, param=req.param,
                               deadline=deadline(auth, audio), spec=spec([name], audio))
        return accept(s, enqueue(s, auth.user_id, job, idempotency_key, req.model_dump(), st))

    @api.get("/robustness/{job_id}", response_model=S.RobustnessOut)
    def get_robustness(job_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> S.RobustnessOut:
        job = cast(RobustnessResult, find_job(s, RobustnessResult, auth.user_id, job_id))
        r = job.result or {}
        return S.RobustnessOut(**_summary(job).model_dump(), model_name=r.get("model_name", job.model_name),
                               transform=job.transform, param=job.param,
                               before=S.ModelAssessment(**r["before"]) if "before" in r else None,
                               after=S.ModelAssessment(**r["after"]) if "after" in r else None)

    @api.get("/jobs/{job_id}", response_model=S.JobSummary)
    def get_job(job_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> S.JobSummary:
        return _summary(find_any_job(s, auth.user_id, job_id))

    @api.post("/jobs/{job_id}/cancel", response_model=S.JobSummary)
    def cancel(job_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> S.JobSummary:
        reserve_write(s)
        job = find_any_job(s, auth.user_id, job_id)
        audio = find_audio(s, auth.user_id, job.audio_id, lock=True)
        s.refresh(job, with_for_update=True)
        if job.status in PENDING:
            for field, value in terminal_values("cancelled", "cancelled", "The job was cancelled.").items():
                setattr(job, field, value)
            clean_temporary(s, storage, audio)
            s.commit()
        return _summary(job)

    @api.post("/jobs/{job_id}/retry", response_model=S.JobAccepted, status_code=202)
    def retry(job_id: str, auth: AnonymousSession = Depends(session), s: Session = Depends(db)) -> S.JobAccepted:
        reserve_write(s)
        lock_user(s, auth.user_id)
        job = find_any_job(s, auth.user_id, job_id)
        audio = find_audio(s, auth.user_id, job.audio_id, lock=True)
        s.refresh(job, with_for_update=True)
        ensure_recording(audio, retained=isinstance(job, RobustnessResult))
        if audio.ephemeral or job.status != "failed" or job.error_code not in {"storage_unavailable", "retry_exhausted"}:
            raise HTTPException(409, "This job cannot be retried.")
        if not job.spec or not rt.matches(job.spec["models"], job.spec["policy"]):
            raise HTTPException(409, "The original model bundle is no longer available.")
        enforce_queue_limits(s, auth.user_id, st)
        job.status, job.error, job.error_code = "queued", None, None
        job.started_at, job.finished_at, job.attempts = None, None, 0
        job.available_at, job.deadline = now(), deadline(auth, audio)
        s.commit()
        return accept(s, job)

    @api.delete("/audio/{audio_id}", response_model=S.DeleteOut)
    def delete(audio_id: str, purge_results: bool = False, auth: AnonymousSession = Depends(session),
               s: Session = Depends(db)) -> S.DeleteOut:
        reserve_write(s)
        audio = find_audio(s, auth.user_id, audio_id, lock=True)
        terminate_for_audio(s, audio.id, "cancelled", "The recording was deleted.")
        try:
            delete_audio(storage, audio)
        except OSError:
            raise HTTPException(503, "The recording could not be removed. Try again.") from None
        if purge_results:
            for result in s.query(RobustnessResult).filter_by(audio_id=audio_id):
                s.delete(result)
            s.delete(audio)
        s.commit()
        return S.DeleteOut(audio_id=audio_id, audio_deleted=True, results_deleted=purge_results)

    app.include_router(api, prefix="/v1")
    app.include_router(api, include_in_schema=False)
    return app
