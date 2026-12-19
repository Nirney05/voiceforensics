"""Job admission, state transitions, and lease fencing for both queues."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta
from typing import Any, cast

from fastapi import HTTPException
from sqlalchemy import and_, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from vf.config import canonical_json
from vf.serve.db import AnalysisResult, AudioFile, RobustnessResult, User, now
from vf.serve.settings import Settings

JOB_MODELS = (AnalysisResult, RobustnessResult)
PENDING = ("queued", "running")
TERMINAL = ("done", "failed", "cancelled", "expired")
MAX_ATTEMPTS = 3
LEASE_SECONDS = 30
Job = AnalysisResult | RobustnessResult


def reserve_write(db: Session) -> None:
    """Serialize read/modify/write transactions on SQLite before reading."""
    if db.get_bind().dialect.name == "sqlite":
        db.connection().exec_driver_sql("BEGIN IMMEDIATE")


def lock_user(db: Session, user_id: str) -> None:
    db.execute(select(User.id).where(User.id == user_id).with_for_update())


def find_audio(db: Session, user_id: str, audio_id: str, *, lock: bool = False) -> AudioFile:
    query = select(AudioFile).where(AudioFile.id == audio_id, AudioFile.user_id == user_id)
    audio = db.scalar(query.with_for_update() if lock else query)
    if audio is None:
        raise HTTPException(404, "Recording not found.")
    return audio


def find_job(db: Session, model: Any, user_id: str, job_id: str, *, lock: bool = False) -> Job:
    query = select(model).join(AudioFile, model.audio_id == AudioFile.id).where(
        model.id == job_id, AudioFile.user_id == user_id,
    )
    job = db.scalar(query.with_for_update(of=model) if lock else query)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return job


def enforce_queue_limits(db: Session, user_id: str, settings: Settings) -> None:
    if db.get_bind().dialect.name == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": int.from_bytes(b"vfqueues", "big")})
    pending = owner = 0
    for model in JOB_MODELS:
        query = select(func.count()).select_from(model).where(model.status.in_(PENDING))
        pending += db.scalar(query) or 0
        owner += db.scalar(query.join(AudioFile).where(AudioFile.user_id == user_id)) or 0
    if owner >= settings.max_pending_jobs or pending >= settings.queue_capacity:
        raise HTTPException(429, "The job queue is full. Wait for an existing job to finish.",
                            headers={"Retry-After": "3"})


def replay(db: Session, model: Any, key: str | None, digest: str) -> Job | None:
    if key is None:
        return None
    job = db.scalar(select(model).where(model.request_key == key))
    if job is not None and job.request_hash != digest:
        raise HTTPException(409, "This idempotency key was already used for a different job.")
    return job


def enqueue(db: Session, owner: str, job: Job, raw_key: str | None, payload: dict, settings: Settings) -> Job:
    key, digest = request_identity(owner, raw_key, payload)
    if match := replay(db, type(job), key, digest):
        return match
    enforce_queue_limits(db, owner, settings)
    job.request_key, job.request_hash = key, digest
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if match := replay(db, type(job), key, digest):
            return match
        raise
    return job


def request_identity(owner: str, key: str | None, payload: dict) -> tuple[str | None, str]:
    scope = hashlib.sha256(f"{owner}/{key}".encode()).hexdigest() if key else None
    return scope, hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def existing_request(db: Session, model: Any, owner: str, key: str | None, payload: dict) -> Job | None:
    return replay(db, model, *request_identity(owner, key, payload))


def claim(db: Session, *, lease_seconds: int = LEASE_SECONDS) -> Job | None:
    reserve_write(db)
    t = now()
    candidates: list[Job] = []
    for model in JOB_MODELS:
        eligible = or_(
            and_(model.status == "queued", or_(model.available_at.is_(None), model.available_at <= t)),
            and_(model.status == "running", model.lease_until <= t),
        )
        stmt = select(model).where(eligible, model.attempts < MAX_ATTEMPTS,
                                  or_(model.deadline.is_(None), model.deadline > t))
        stmt = stmt.order_by(model.created_at, model.id).limit(1)
        if db.get_bind().dialect.name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)
        if job := db.scalar(stmt):
            candidates.append(cast(Job, job))
    if not candidates:
        return None
    job = min(candidates, key=lambda item: item.created_at)
    job.status = "running"
    job.attempts += 1
    job.started_at = job.started_at or t
    job.lease_token = uuid.uuid4().hex
    job.lease_until = t + timedelta(seconds=lease_seconds)
    db.commit()
    return job


def fenced_update(db: Session, job: Job, values: dict[str, Any]) -> bool:
    model = type(job)
    t = now()
    stmt = update(model).where(
        model.id == job.id, model.status == "running", model.lease_token == job.lease_token,
        model.lease_until > t, or_(model.deadline.is_(None), model.deadline > t),
    ).values(**values).returning(model.id)
    return db.scalar(stmt.execution_options(synchronize_session=False)) is not None


def terminal_values(status: str, code: str | None = None, message: str | None = None) -> dict[str, Any]:
    return {"status": status, "finished_at": now(), "lease_token": None, "lease_until": None,
            "error_code": code, "error": message}


def terminate_for_audio(db: Session, audio_id: str, status: str, message: str) -> None:
    for model in JOB_MODELS:
        db.execute(update(model).where(model.audio_id == audio_id, model.status.in_(PENDING))
                   .values(**terminal_values(status, status, message)))


def utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=now().tzinfo)
