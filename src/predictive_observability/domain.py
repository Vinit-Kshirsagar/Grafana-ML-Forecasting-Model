import hashlib
import math
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

Severity = Literal["informational", "low", "medium", "high", "critical"]
IncidentStatus = Literal["open", "investigating", "resolved", "closed"]


def utc_now() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class LogRecord(BaseModel):
    timestamp: datetime
    service: str
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    message: str
    event: str | None = None
    trace_id: str | None = None
    request_id: str | None = None
    route: str | None = None
    session_key: str | None = None
    raw_message: str
    labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class ParsedLog(LogRecord):
    template_id: str
    template: str
    is_new_template: bool = False
    is_rare_template: bool = False


class MetricPoint(BaseModel):
    timestamp: datetime
    service: str
    metric: str
    value: float
    unit: str = ""
    labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("value")
    @classmethod
    def value_is_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("metric value must be finite")
        return value


class ForecastPoint(BaseModel):
    timestamp: datetime
    service: str
    metric: str
    predicted: float
    lower_bound: float
    upper_bound: float
    horizon_minutes: int = Field(ge=1)
    generated_at: datetime = Field(default_factory=utc_now)
    model_name: str
    model_version: str

    @field_validator("timestamp", "generated_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class ResidualPoint(BaseModel):
    timestamp: datetime
    service: str
    metric: str
    actual: float
    predicted: float
    lower_bound: float
    upper_bound: float
    residual: float
    score: float = Field(ge=0, le=1)
    is_anomaly: bool
    direction: Literal["high", "low", "within"]
    model_version: str


class AnomalyEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    dedup_key: str = ""
    source: Literal["logs", "metrics"]
    detector: str
    service: str
    anomaly_type: str
    timestamp: datetime
    window_start: datetime
    window_end: datetime
    severity: Severity
    score: float = Field(ge=0, le=1)
    model_version: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    incident_id: str | None = None

    @field_validator("timestamp", "window_start", "window_end")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    def model_post_init(self, __context: Any) -> None:
        if not self.dedup_key:
            identity = (
                f"{self.source}|{self.detector}|{self.service}|{self.anomaly_type}|"
                f"{self.window_end.isoformat()}"
            )
            self.dedup_key = hashlib.sha256(identity.encode()).hexdigest()


class Incident(BaseModel):
    incident_id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    severity: Severity
    status: IncidentStatus = "open"
    first_seen: datetime
    last_seen: datetime
    affected_services: list[str]
    anomaly_ids: list[str]
    probable_cause: str | None = None
    confidence: float = Field(default=0, ge=0, le=1)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("first_seen", "last_seen", "created_at", "updated_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class SimulationRequest(BaseModel):
    scenario_id: str = Field(pattern=r"^SIM-(0[1-9]|10)$")
    service: str
    duration_seconds: int = Field(default=300, ge=30, le=3600)


class ModelInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_key: str
    name: str
    algorithm: str
    version: str
    service: str | None = None
    metric: str | None = None
    training_timestamp: datetime
    training_dataset: str
    configuration: dict[str, Any]
    evaluation: dict[str, Any]
    artifact_path: str
    active: bool


def severity_for_score(
    score: float, criticality: str = "medium", related_count: int = 1
) -> Severity:
    """Map a non-probabilistic anomaly score to an operational severity."""
    adjusted = min(
        1.0, score + {"low": -0.05, "medium": 0, "high": 0.04, "critical": 0.08}.get(criticality, 0)
    )
    adjusted = min(1.0, adjusted + min(0.06, max(0, related_count - 1) * 0.02))
    if adjusted >= 0.95:
        return "critical"
    if adjusted >= 0.80:
        return "high"
    if adjusted >= 0.65:
        return "medium"
    if adjusted >= 0.45:
        return "low"
    return "informational"
