"""API settings from environment variables (12-factor). Defaults are safe for local development."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import isfinite


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    profile: str = field(default_factory=lambda: _env("VF_PROFILE", "demo"))
    database_url: str = field(default_factory=lambda: _env("VF_DATABASE_URL", "sqlite:///./vf_dev.db"))
    storage_dir: str = field(default_factory=lambda: _env("VF_STORAGE_DIR", "./var/audio"))
    # Fernet key for encryption at rest. Required in production; dev generates an ephemeral key per process.
    encryption_key: str | None = field(default_factory=lambda: os.environ.get("VF_ENCRYPTION_KEY"))
    previous_keys: tuple[str, ...] = field(default_factory=lambda: tuple(filter(None, _env("VF_PREVIOUS_ENCRYPTION_KEYS", "").split(","))))
    model_registry: str = field(default_factory=lambda: _env("VF_MODEL_REGISTRY", "models/registry.yaml"))
    max_upload_mb: float = field(default_factory=lambda: float(_env("VF_MAX_UPLOAD_MB", "20")))
    max_duration_s: float = field(default_factory=lambda: float(_env("VF_MAX_DURATION_S", "120")))
    min_duration_s: float = field(default_factory=lambda: float(_env("VF_MIN_DURATION_S", "1.0")))
    default_retention_h: float = field(default_factory=lambda: float(_env("VF_DEFAULT_RETENTION_H", "0")))
    max_retention_h: float = field(default_factory=lambda: float(_env("VF_MAX_RETENTION_H", "24")))
    embedded_worker: bool = field(default_factory=lambda: _env("VF_EMBEDDED_WORKER", "1") == "1")
    # Hosts without an always-on worker (Vercel): finish each job inside the request that starts it.
    inline_worker: bool = field(default_factory=lambda: _env("VF_INLINE_WORKER", "0") == "1")
    # "files" uses storage_dir. "database" suits hosts whose disk is not shared or kept (PostgreSQL only).
    audio_storage: str = field(default_factory=lambda: _env("VF_AUDIO_STORAGE", "files"))
    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(x.strip() for x in _env("VF_ALLOWED_ORIGINS",
                              "http://localhost:3000,http://127.0.0.1:3000").split(",") if x.strip()))
    session_hours: int = field(default_factory=lambda: int(_env("VF_SESSION_HOURS", "24")))
    secure_cookies: bool = field(default_factory=lambda: _env("VF_SECURE_COOKIES", "0") == "1")
    max_stored_mb: float = field(default_factory=lambda: float(_env("VF_SESSION_STORAGE_MB", "64")))
    max_pending_jobs: int = field(default_factory=lambda: int(_env("VF_SESSION_PENDING_JOBS", "8")))
    queue_capacity: int = field(default_factory=lambda: int(_env("VF_QUEUE_CAPACITY", "64")))
    max_job_seconds: int = field(default_factory=lambda: int(_env("VF_JOB_DEADLINE_S", "600")))
    max_decoded_samples: int = field(default_factory=lambda: int(_env("VF_MAX_DECODED_SAMPLES", "24000000")))
    demo_auto_migrate: bool = field(default_factory=lambda: _env("VF_AUTO_MIGRATE", "1") == "1")

    @property
    def auto_migrate(self) -> bool:
        return self.profile == "demo" and self.demo_auto_migrate

    def __post_init__(self) -> None:
        if self.profile not in {"demo", "research", "approved"}:
            raise ValueError("VF_PROFILE must be demo, research, or approved")
        if (self.profile != "demo" or not self.embedded_worker) and not self.encryption_key:
            raise ValueError("Set VF_ENCRYPTION_KEY for shared storage across processes")
        if self.profile != "demo" and (not self.secure_cookies or self.embedded_worker):
            raise ValueError("Non-demo profiles need secure cookies and a separate worker")
        if self.inline_worker and self.embedded_worker:
            raise ValueError("Choose either the inline worker or the embedded worker")
        if self.audio_storage not in {"files", "database"}:
            raise ValueError("VF_AUDIO_STORAGE must be files or database")
        if self.audio_storage == "database" and not self.database_url.startswith("postgres"):
            raise ValueError("Database audio storage needs PostgreSQL")
        if any(origin == "*" or not origin.startswith(("http://", "https://")) for origin in self.allowed_origins):
            raise ValueError("Configure explicit HTTP origins in VF_ALLOWED_ORIGINS")
        limits = (self.max_upload_mb, self.min_duration_s, self.max_duration_s, self.default_retention_h,
                  self.max_retention_h, self.max_stored_mb, self.max_pending_jobs, self.queue_capacity,
                  self.max_job_seconds, self.max_decoded_samples, self.session_hours)
        if not all(isfinite(value) for value in limits) or not (
            self.max_upload_mb > 0 and 0 < self.min_duration_s <= self.max_duration_s
            and 0 <= self.default_retention_h <= self.max_retention_h <= self.session_hours
            and min(limits[5:]) > 0
        ):
            raise ValueError("Upload, retention, session, and queue limits must be finite and consistent")
