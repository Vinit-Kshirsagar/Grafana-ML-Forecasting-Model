import json
import logging
from datetime import UTC, datetime
from typing import Any, Literal, cast

from pydantic import ValidationError

from predictive_observability.domain import LogRecord

logger = logging.getLogger(__name__)

_LEVELS = {
    "TRACE": "DEBUG",
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "NOTICE": "INFO",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "ERROR": "ERROR",
    "ERR": "ERROR",
    "FATAL": "CRITICAL",
    "CRITICAL": "CRITICAL",
}


def parse_timestamp(value: Any, default: datetime | None = None) -> datetime:
    if value is None:
        if default is None:
            raise ValueError("timestamp is required")
        return default
    if isinstance(value, datetime):
        return value.replace(tzinfo=value.tzinfo or UTC).astimezone(UTC)
    if isinstance(value, (int, float)) or str(value).replace(".", "", 1).isdigit():
        numeric = float(value)
        if numeric > 1e17:
            numeric /= 1e9
        elif numeric > 1e13:
            numeric /= 1e6
        elif numeric > 1e10:
            numeric /= 1e3
        return datetime.fromtimestamp(numeric, UTC)
    text = str(value).strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed.replace(tzinfo=parsed.tzinfo or UTC).astimezone(UTC)


def normalise_log(
    raw: str | dict[str, Any],
    *,
    timestamp: Any = None,
    labels: dict[str, str] | None = None,
) -> LogRecord:
    """Normalise structured or plain-text logs without dropping the original payload."""
    labels = labels or {}
    raw_message = raw if isinstance(raw, str) else json.dumps(raw, separators=(",", ":"))
    try:
        payload = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if not isinstance(payload, dict):
            payload = {}
    except (json.JSONDecodeError, TypeError):
        payload = {}

    message = str(payload.get("message") or payload.get("msg") or raw_message)
    level_value = str(payload.get("level") or labels.get("level") or "INFO").upper()
    service = str(payload.get("service") or labels.get("service") or "unknown")
    event_timestamp = payload.get("timestamp") or payload.get("time") or timestamp
    raw_route = payload.get("route") or labels.get("route")
    record = LogRecord(
        timestamp=parse_timestamp(event_timestamp),
        service=service,
        level=cast(
            Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            _LEVELS.get(level_value, "INFO"),
        ),
        message=message,
        event=payload.get("event") or payload.get("event_type"),
        trace_id=payload.get("trace_id"),
        request_id=payload.get("request_id"),
        route=str(raw_route) if raw_route else None,
        raw_message=raw_message,
        labels={str(key): str(value) for key, value in labels.items()},
    )
    return record


SEVERITY_RULES = {
    "critical": ("fatal", "panic", "critical"),
    "error": ("error", "exception", "failed", "failure", "timeout", "unable"),
    "warning": ("warn", "warning", "degraded"),
}


def infer_level(message: str) -> str:
    """Infer severity for datasets that have no explicit level field."""
    lowered = message.lower()
    for level in ("critical", "error", "warning"):
        if any(keyword in lowered for keyword in SEVERITY_RULES[level]):
            return {"critical": "CRITICAL", "error": "ERROR", "warning": "WARNING"}[level]
    return "INFO"


def payload_level(raw: str | dict[str, Any]) -> str | None:
    if isinstance(raw, dict):
        value = raw.get("level")
        return str(value) if value is not None else None
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            value = payload.get("level")
            return str(value) if value is not None else None
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def safe_normalise_log(
    raw: str | dict[str, Any],
    *,
    timestamp: Any = None,
    labels: dict[str, str] | None = None,
    infer_severity: bool = False,
) -> LogRecord | None:
    try:
        record = normalise_log(raw, timestamp=timestamp, labels=labels)
        if infer_severity and not (payload_level(raw) or (labels or {}).get("level")):
            record = record.model_copy(update={"level": infer_level(record.message)})
        return record
    except (ValueError, TypeError, ValidationError) as exc:
        logger.warning("Skipping invalid log record: %s", exc)
        return None


def log_identity(record: LogRecord) -> tuple[datetime, str, str, str | None]:
    return record.timestamp, record.service, record.message, record.request_id


def deduplicate_and_sort(records: list[LogRecord]) -> list[LogRecord]:
    unique: dict[tuple[Any, ...], LogRecord] = {}
    for record in records:
        unique[log_identity(record)] = record
    return sorted(unique.values(), key=lambda item: item.timestamp)
