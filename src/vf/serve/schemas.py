"""Typed, neutral API schemas. No field claims authenticity; every result carries the disclaimer."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from vf.xai import caveats

Assessment = Literal["likely_genuine", "likely_synthetic", "inconclusive"]
Status = Literal["queued", "running", "done", "failed", "cancelled", "expired"]


class ErrorField(BaseModel):
    field: str
    type: str


class ErrorResponse(BaseModel):
    detail: str
    message: str
    code: str
    request_id: str
    retryable: bool
    fields: list[ErrorField] | None = None


class UploadResponse(BaseModel):
    audio_id: str
    format: str
    duration_s: float
    sample_rate: int
    channels: int
    quality_warnings: list[str]
    retain_until: datetime
    consent: bool


class AnalysisRequest(BaseModel):
    audio_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    models: list[str] | None = Field(default=None, max_length=16, description="Optional subset from the registry")
    explain: bool = True


class JobAccepted(BaseModel):
    id: str
    status: Status


class Thresholds(BaseModel):
    t_low: float
    t_high: float
    eer_threshold: float
    source: Literal["validation"] = "validation"


class ModelAssessment(BaseModel):
    model_name: str
    model_version: str
    score: float = Field(description="calibrated P(synthetic) for the clip")
    assessment: Assessment
    calibration_method: str
    temperature: float
    thresholds: Thresholds
    latency_ms: float
    n_windows: int


class Uncertainty(BaseModel):
    model_spread: float = Field(description="std of calibrated scores across models")
    agreement: float = Field(description="fraction of models giving the same assessment as the primary model")
    ood_flag: bool | None = None
    domain_status: Literal["not_available", "not_evaluated", "in_distribution", "out_of_distribution"] = "not_available"
    note: str = caveats.CALIBRATION


class RecordingRetention(BaseModel):
    status: Literal["temporary", "retained", "expired", "deleted"]
    retain_until: datetime | None = None


class JobSummary(BaseModel):
    id: str
    audio_id: str
    status: Status
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    attempts: int = 0
    error_code: str | None = None
    error: str | None = None


class SessionInfo(BaseModel):
    expires_at: datetime


class HistoryItem(JobSummary):
    assessment: Assessment | None = None
    recording: RecordingRetention


class AnalysisResultOut(JobSummary):
    assessment: Assessment | None = None
    calibrated_score: float | None = None
    primary_model: str | None = None
    model_assessments: list[ModelAssessment] = []
    uncertainty: Uncertainty | None = None
    input_quality_warnings: list[str] = []
    processing_ms: float | None = None
    policy: str | None = None
    scope: str | None = None
    reasons: list[str] = Field(default_factory=list)
    provenance: dict | None = None
    quality: dict | None = None
    recording: RecordingRetention | None = None
    disclaimer: str = caveats.GLOBAL


class Window(BaseModel):
    index: int
    start_s: float
    end_s: float
    p: float


class Region(BaseModel):
    start_s: float
    end_s: float
    consistent: Literal["synthetic", "genuine"]


class Occlusion(BaseModel):
    base_p: float
    starts_s: list[float]
    width_s: float
    drop: list[float]


class SegmentsOut(BaseModel):
    analysis_id: str
    model_name: str
    frame_s: float
    t: list[float]
    max_p: list[float | None]
    smooth_p: list[float]
    consistent: list[str]
    regions: list[Region]
    windows: list[Window]
    n_windows: int
    n_effective_windows: int
    threshold: float
    occlusion: Occlusion | None = None
    timeline_caveat: str = caveats.TIMELINE
    attribution_caveat: str = caveats.ATTRIBUTION


class RobustnessRequest(BaseModel):
    audio_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    model: str | None = Field(default=None, max_length=64)
    transform: str = Field(min_length=1, max_length=32)
    param: str = Field(min_length=1, max_length=32)


class RobustnessOut(JobSummary):
    model_name: str
    transform: str
    param: str
    before: ModelAssessment | None = None
    after: ModelAssessment | None = None
    disclaimer: str = caveats.GLOBAL


class TransformInfo(BaseModel):
    name: str
    category: str
    params: list[str]


class ModelInfo(BaseModel):
    name: str
    version: str
    architecture: str
    primary: bool
    calibration: dict
    thresholds: dict
    val_metrics: dict
    trained_on: str
    note: str
    scope: str
    bundle_hash: str
    domain_check: bool


class UploadPolicy(BaseModel):
    max_upload_mb: float
    min_duration_s: float
    max_duration_s: float
    default_retention_h: float
    max_retention_h: float


class ModelsOut(BaseModel):
    models: list[ModelInfo]
    transforms: list[TransformInfo]
    upload_policy: UploadPolicy


class Health(BaseModel):
    status: Literal["ok"]
    models_loaded: int
    version: str


class DeleteOut(BaseModel):
    audio_id: str
    audio_deleted: bool
    results_deleted: bool
