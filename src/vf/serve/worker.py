"""Leased inference with safe terminal results and bounded temporary storage."""

from __future__ import annotations

import json
import random
import re
import signal
import threading
import time
from datetime import timedelta

from cryptography.fernet import InvalidToken
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from vf.serve.db import (
    AnalysisResult,
    AnonymousSession,
    AudioFile,
    RobustnessResult,
    SegmentResult,
    User,
    now,
)
from vf.serve.jobs import (
    JOB_MODELS,
    LEASE_SECONDS,
    MAX_ATTEMPTS,
    PENDING,
    Job,
    claim,
    fenced_update,
    lock_user,
    reserve_write,
    terminal_values,
    terminate_for_audio,
)
from vf.serve.runtime import ModelRuntime
from vf.serve.settings import Settings
from vf.serve.storage import DatabaseStorage, EncryptedStorage, make_storage
from vf.serve.validation import UploadError, decode_upload
from vf.utils.logging import get_logger

log = get_logger(__name__)


def delete_audio(storage: EncryptedStorage, audio: AudioFile) -> bool:
    if audio.storage_key is None:
        return False
    storage.delete(audio.storage_key)
    audio.storage_key = None
    audio.deleted_at = now()
    return True


def clean_temporary(db: Session, storage: EncryptedStorage, audio: AudioFile | None) -> None:
    if audio is None or not audio.ephemeral or audio.storage_key is None:
        return
    pending = db.scalar(select(AnalysisResult.id).where(
        AnalysisResult.audio_id == audio.id, AnalysisResult.status.in_(PENDING),
    ).limit(1))
    if pending is None:
        try:
            delete_audio(storage, audio)
        except OSError:
            log.warning("Temporary audio cleanup will be retried.")


def _heartbeat(sf: sessionmaker, job: Job, stop: threading.Event, lease_seconds: int) -> None:
    while not stop.wait(lease_seconds / 3):
        try:
            with sf.begin() as db:
                if not fenced_update(db, job, {"lease_until": now() + timedelta(seconds=lease_seconds)}):
                    return
        except SQLAlchemyError:
            log.warning("Job lease renewal failed and will be retried.")


def process_one(sf: sessionmaker, runtime: ModelRuntime, storage: EncryptedStorage,
                settings: Settings | None = None, *, lease_seconds: int = LEASE_SECONDS) -> bool:
    st = settings or Settings()
    with sf() as db:
        job = claim(db, lease_seconds=lease_seconds)
        if job is None:
            return False
        audio = db.get(AudioFile, job.audio_id)
        key = audio.storage_key if audio and (audio.ephemeral or not audio.expired) else None

    heartbeat_stop = threading.Event()
    heartbeat = threading.Thread(target=_heartbeat, args=(sf, job, heartbeat_stop, lease_seconds), daemon=True)
    heartbeat.start()
    segments: list[SegmentResult] = []
    try:
        if key is None:
            raise FileNotFoundError()
        if not job.spec or not runtime.matches(job.spec["models"], job.spec["policy"]):
            values = terminal_values("failed", "model_bundle_changed", "The selected model bundle is no longer available.")
        else:
            meta, wave = decode_upload(storage.get(key), st)
            if isinstance(job, AnalysisResult):
                result = runtime.analyze(wave, meta.sample_rate, job.requested_models, job.explain)
                result["provenance"] = job.spec
                values = {**terminal_values("done"), "result": result, "assessment": result["assessment"],
                          "calibrated_score": result["calibrated_score"], "processing_ms": result["processing_ms"]}
                for name, timeline in result["segments"].items():
                    for window in timeline["windows"]:
                        segments.append(SegmentResult(analysis_id=job.id, model_name=name, index=window["index"],
                                                      start_s=window["start_s"], end_s=window["end_s"],
                                                      p_synthetic=window["p"]))
            else:
                result = runtime.robustness_test(wave, meta.sample_rate, job.model_name, job.transform, job.param, job.audio_id)
                values = {**terminal_values("done"), "result": result}
            json.dumps(result, allow_nan=False)
    except (FileNotFoundError, InvalidToken):
        values = terminal_values("failed", "audio_unavailable", "The recording was removed or could not be decrypted.")
    except UploadError as exc:
        values = terminal_values("failed", "decode_failed", exc.message)
    except OSError:
        if job.attempts < MAX_ATTEMPTS:
            backoff = 2 ** job.attempts + random.random()
            values = {"status": "queued", "lease_token": None, "lease_until": None,
                      "available_at": now() + timedelta(seconds=backoff)}
        else:
            values = terminal_values("failed", "storage_unavailable", "Audio storage is temporarily unavailable.")
    except Exception as exc:
        values = terminal_values("failed", "inference_failed", "The selected models could not process this recording.")
        log.warning("Inference failed (%s).", type(exc).__name__)
    finally:
        heartbeat_stop.set()
        heartbeat.join()

    with sf.begin() as db:
        reserve_write(db)
        audio = db.get(AudioFile, job.audio_id, with_for_update=True)
        if fenced_update(db, job, values):
            if values["status"] == "done":
                db.add_all(segments)
            if values["status"] != "queued":
                clean_temporary(db, storage, audio)
    return True


def sweep_expired(sf: sessionmaker, storage: EncryptedStorage) -> int:
    t = now()
    with sf.begin() as db:
        reserve_write(db)
        for model in JOB_MODELS:
            db.execute(update(model).where(model.status.in_(PENDING), model.deadline <= t)
                       .values(**terminal_values("expired", "deadline_expired", "The job deadline passed.")))
            db.execute(update(model).where(model.status == "running", model.attempts >= MAX_ATTEMPTS,
                                           model.lease_until <= t)
                       .values(**terminal_values("failed", "retry_exhausted", "The worker could not complete this job.")))
    removed = 0
    with sf.begin() as db:
        reserve_write(db)
        expired = select(AudioFile).where(AudioFile.storage_key.is_not(None), AudioFile.retain_until <= t)
        expired = expired.order_by(AudioFile.retain_until).limit(128).with_for_update(skip_locked=True)
        for audio in db.scalars(expired):
            if audio.ephemeral:
                if audio.expired:
                    before = audio.storage_key
                    clean_temporary(db, storage, audio)
                    removed += before is not None and audio.storage_key is None
            elif audio.expired:
                terminate_for_audio(db, audio.id, "expired", "The recording retention window ended.")
                removed += delete_audio(storage, audio)
    with sf() as db:
        sessions = db.scalars(select(AnonymousSession.token_hash).where(AnonymousSession.expires_at <= t)
                              .order_by(AnonymousSession.expires_at).limit(32)).all()
    for token_hash in sessions:
        with sf.begin() as db:
            reserve_write(db)
            session = db.get(AnonymousSession, token_hash)
            if session is None:
                continue
            owner = session.user_id
            lock_user(db, owner)
            if db.get(AnonymousSession, token_hash, populate_existing=True) is None:
                continue
            recordings = db.scalars(select(AudioFile).where(AudioFile.user_id == owner).with_for_update()).all()
            for recording in recordings:
                removed += delete_audio(storage, recording)
                db.query(RobustnessResult).filter_by(audio_id=recording.id).delete()
                db.delete(recording)
            db.delete(session)
            db.flush()
            user = db.get(User, owner)
            if user is not None:
                db.delete(user)
    return removed


def reconcile_storage(sf: sessionmaker, storage: EncryptedStorage) -> None:
    if isinstance(storage, DatabaseStorage):
        storage.delete_orphans(now() - timedelta(minutes=15))
        return
    cutoff = time.time() - 15 * 60
    with sf() as db:
        for path in storage.root.iterdir():
            if not re.fullmatch(r"[0-9a-f]{32}(\.part)?", path.name):
                continue
            try:
                if path.stat(follow_symlinks=False).st_mtime > cutoff:
                    continue
                referenced = db.scalar(select(AudioFile.id).where(AudioFile.storage_key == path.name).limit(1))
                if referenced is None:
                    path.unlink(missing_ok=True)
            except OSError:
                log.warning("An orphaned storage object could not be removed.")


class EmbeddedWorker(threading.Thread):
    def __init__(self, sf: sessionmaker, runtime: ModelRuntime, storage: EncryptedStorage,
                 poll: float = 0.2, settings: Settings | None = None):
        super().__init__(daemon=True, name="vf-worker")
        self.sf, self.runtime, self.storage, self.poll = sf, runtime, storage, poll
        self.settings = settings or Settings()
        self.stop = threading.Event()

    def run(self) -> None:
        last_sweep = last_reconcile = float("-inf")
        while not self.stop.is_set():
            try:
                if time.monotonic() - last_sweep >= 5:
                    sweep_expired(self.sf, self.storage)
                    last_sweep = time.monotonic()
                if time.monotonic() - last_reconcile >= 300:
                    reconcile_storage(self.sf, self.storage)
                    last_reconcile = time.monotonic()
                busy = process_one(self.sf, self.runtime, self.storage, self.settings)
            except (SQLAlchemyError, OSError) as exc:
                log.warning("Worker dependency unavailable (%s).", type(exc).__name__)
                self.stop.wait(1)
                busy = False
            if not busy:
                self.stop.wait(self.poll)


class InlineWorker:
    """Finish jobs inside the request that starts them, for hosts that only run during requests.

    One analysis at a time per process keeps memory bounded. A job left behind by a stopped server is picked
    up by the next request, because jobs are claimed oldest first.
    """

    def __init__(self, sf: sessionmaker, runtime: ModelRuntime, storage: EncryptedStorage, settings: Settings,
                 wait_seconds: float = 240):
        self.sf, self.runtime, self.storage, self.settings = sf, runtime, storage, settings
        self.wait_seconds = wait_seconds
        self.busy = threading.Lock()
        self.next_sweep = 0.0

    def sweep(self) -> None:
        """Delete expired audio and sessions, at most every 30 seconds."""
        if time.monotonic() < self.next_sweep:
            return
        self.next_sweep = time.monotonic() + 30
        try:
            sweep_expired(self.sf, self.storage)
            reconcile_storage(self.sf, self.storage)
        except (SQLAlchemyError, OSError) as exc:
            log.warning("Cleanup will be retried (%s).", type(exc).__name__)

    def finish(self, model: type[Job], job_id: str) -> str:
        """Work through the queue until this job ends, and return its status."""
        until = time.monotonic() + self.wait_seconds
        while True:
            with self.sf() as db:
                status = db.scalar(select(model.status).where(model.id == job_id))
            if status not in PENDING or time.monotonic() > until:
                return status or "cancelled"
            worked = False
            if self.busy.acquire(timeout=1):
                try:
                    worked = process_one(self.sf, self.runtime, self.storage, self.settings)
                finally:
                    self.busy.release()
            if not worked:
                time.sleep(0.3)  # another server has it, or a retry is waiting


def run_forever(poll: float = 1.0) -> None:
    from vf.serve.db import make_session_factory

    st = Settings()
    if not st.encryption_key:
        raise ValueError("Set the same VF_ENCRYPTION_KEY for the API and the separate worker.")
    sf = make_session_factory(st.database_url, auto_migrate=st.auto_migrate)
    worker = EmbeddedWorker(sf, ModelRuntime(st.model_registry, profile=st.profile), make_storage(st, sf), poll, st)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: worker.stop.set())
    log.info("Inference worker ready.")
    worker.run()
