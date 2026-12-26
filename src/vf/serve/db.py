"""PostgreSQL entities (SQLite works for tests): Users, AudioFiles, AnalysisResults, SegmentResults,
RobustnessResults, ModelRegistry. AnalysisResults / RobustnessResults rows double as the job queue
(status queued -> running -> done | failed); workers claim rows with SKIP LOCKED on PostgreSQL."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

# Upload and enqueue are separate requests. Give one-time uploads time to reach the queue.
EPHEMERAL_QUEUE_WINDOW = timedelta(minutes=1)


def _id() -> str:
    return uuid.uuid4().hex


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AnonymousSession(Base):
    __tablename__ = "anonymous_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class AudioFile(Base):
    __tablename__ = "audio_files"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    sha256: Mapped[str] = mapped_column(String(64))           # of the uploaded bytes (dedup / audit), not reversible
    format: Mapped[str] = mapped_column(String(8))
    duration_s: Mapped[float] = mapped_column(Float)
    sample_rate: Mapped[int] = mapped_column(Integer)
    channels: Mapped[int] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(Integer)
    consent: Mapped[bool] = mapped_column(Boolean)
    storage_key: Mapped[str | None] = mapped_column(String(128), nullable=True)  # None once deleted
    quality: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    retain_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    analyses: Mapped[list[AnalysisResult]] = relationship(back_populates="audio", cascade="all, delete-orphan")

    @property
    def ephemeral(self) -> bool:
        return self.retain_until <= self.created_at

    @property
    def retention_timestamp(self) -> datetime:
        value = self.retain_until
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)

    @property
    def expired(self) -> bool:
        deadline = self.retention_timestamp
        if self.ephemeral:
            deadline += EPHEMERAL_QUEUE_WINDOW
        return now() >= deadline


class AudioBlob(Base):
    """Encrypted audio, used only with VF_AUDIO_STORAGE=database."""
    __tablename__ = "audio_blobs"
    key: Mapped[str] = mapped_column(String(32), primary_key=True)
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class JobControl:
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    available_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    spec: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    request_key: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    request_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(48), nullable=True)


class AnalysisResult(JobControl, Base):
    __tablename__ = "analysis_results"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_files.id"))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    requested_models: Mapped[list[str]] = mapped_column(JSON, default=list)
    explain: Mapped[bool] = mapped_column(Boolean, default=True)
    assessment: Mapped[str | None] = mapped_column(String(32), nullable=True)
    calibrated_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    audio: Mapped[AudioFile] = relationship(back_populates="analyses")
    segments: Mapped[list[SegmentResult]] = relationship(cascade="all, delete-orphan")


class SegmentResult(Base):
    __tablename__ = "segment_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analysis_results.id"))
    model_name: Mapped[str] = mapped_column(String(64))
    index: Mapped[int] = mapped_column(Integer)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    p_synthetic: Mapped[float] = mapped_column(Float)


class RobustnessResult(JobControl, Base):
    __tablename__ = "robustness_results"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_files.id"))
    model_name: Mapped[str] = mapped_column(String(64))
    transform: Mapped[str] = mapped_column(String(32))
    param: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelRegistryEntry(Base):
    __tablename__ = "model_registry"
    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[str] = mapped_column(String(64))
    architecture: Mapped[str] = mapped_column(String(32))
    checkpoint_sha256: Mapped[str] = mapped_column(String(64))
    calibration: Mapped[dict[str, Any]] = mapped_column(JSON)
    thresholds: Mapped[dict[str, Any]] = mapped_column(JSON)
    val_metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    primary: Mapped[bool] = mapped_column(Boolean, default=False)
    trained_on: Mapped[str] = mapped_column(String(128))
    note: Mapped[str] = mapped_column(Text, default="")
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


def make_session_factory(url: str, *, auto_migrate: bool = True) -> sessionmaker:
    from vf.serve.migrate import ensure_schema

    kw: dict[str, Any] = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    if url.startswith("postgres"):
        # Hosted databases hand out postgres:// addresses, close idle connections, and often sit behind a pooler
        # that cannot keep prepared statements.
        url = "postgresql+psycopg://" + url.split("://", 1)[1]
        kw = {"pool_pre_ping": True, "connect_args": {"prepare_threshold": None}}
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, future=True, **kw)
    ensure_schema(engine, upgrade=auto_migrate)
    return sessionmaker(engine, expire_on_commit=False)
