import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Protocol

import httpx
import pandas as pd

from predictive_observability.domain import LogRecord, MetricPoint, ensure_utc
from predictive_observability.normalisation import (
    deduplicate_and_sort,
    parse_timestamp,
    safe_normalise_log,
)
from predictive_observability.telemetry import METRIC_SAMPLE_ISSUES

logger = logging.getLogger(__name__)


class LogSource(Protocol):
    def query_logs(self, start: datetime, end: datetime) -> list[LogRecord]: ...


class MetricSource(Protocol):
    def query_metrics(
        self,
        query: str,
        service: str,
        metric: str,
        unit: str,
        start: datetime,
        end: datetime,
        step: int,
    ) -> list[MetricPoint]: ...


class LokiAdapter:
    def __init__(self, base_url: str, query: str, max_entries: int = 10000, timeout: float = 20):
        self.base_url = base_url.rstrip("/")
        self.query = query
        self.max_entries = max_entries
        self.client = httpx.Client(timeout=timeout)

    def query_logs(self, start: datetime, end: datetime) -> list[LogRecord]:
        """Page forward through the bounded range so truncation cannot discard recent logs."""
        end_ns = int(end.timestamp() * 1e9)
        page_start_ns = int(start.timestamp() * 1e9)
        records: list[LogRecord] = []
        for _ in range(100):
            response = self.client.get(
                f"{self.base_url}/loki/api/v1/query_range",
                params={
                    "query": self.query,
                    "start": page_start_ns,
                    "end": end_ns,
                    "limit": self.max_entries,
                    "direction": "forward",
                },
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "success":
                raise RuntimeError(f"Loki query failed: {payload}")
            entry_count = 0
            latest_timestamp_ns = page_start_ns
            for stream in payload.get("data", {}).get("result", []):
                labels = {key: str(value) for key, value in stream.get("stream", {}).items()}
                for timestamp, line in stream.get("values", []):
                    entry_count += 1
                    latest_timestamp_ns = max(latest_timestamp_ns, int(timestamp))
                    record = safe_normalise_log(line, timestamp=timestamp, labels=labels)
                    if record:
                        records.append(record)
            if entry_count < self.max_entries:
                return deduplicate_and_sort(records)
            next_start_ns = latest_timestamp_ns + 1
            if next_start_ns <= page_start_ns or next_start_ns > end_ns:
                break
            page_start_ns = next_start_ns
        logger.warning("Loki pagination reached its page/entry boundary for %s", self.query)
        return deduplicate_and_sort(records)


class PrometheusAdapter:
    def __init__(
        self,
        base_url: str,
        timeout: float = 20,
        *,
        query_budget: float | None = None,
        max_attempts: int = 1,
        backoff: float = 0.05,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.query_budget = timeout if query_budget is None else query_budget
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.client = httpx.Client(timeout=timeout)

    def _query_range(self, params: dict[str, str | int | float]) -> httpx.Response:
        deadline = monotonic() + self.query_budget
        delay = self.backoff
        url = f"{self.base_url}/api/v1/query_range"
        for attempt in range(1, self.max_attempts + 1):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise httpx.TimeoutException("Prometheus query budget exhausted")
            timeout = min(self.timeout, remaining)
            try:
                response = self.client.get(
                    url,
                    params={**params, "timeout": f"{max(1, int(timeout * 1000))}ms"},
                    timeout=timeout,
                )
                response.raise_for_status()
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                if attempt == self.max_attempts or monotonic() + delay >= deadline:
                    raise
            except httpx.HTTPStatusError as exc:
                if (
                    exc.response.status_code not in {500, 502, 503, 504}
                    or attempt == self.max_attempts
                    or monotonic() + delay >= deadline
                ):
                    raise
            else:
                if monotonic() >= deadline:
                    raise httpx.TimeoutException("Prometheus query budget exhausted")
                return response
            sleep(delay)
            delay *= 2
        raise RuntimeError("Prometheus requires at least one query attempt")

    def query_metrics(
        self,
        query: str,
        service: str,
        metric: str,
        unit: str,
        start: datetime,
        end: datetime,
        step: int,
    ) -> list[MetricPoint]:
        start, end = ensure_utc(start), ensure_utc(end)
        start_seconds, end_seconds = start.timestamp(), end.timestamp()
        response = self._query_range(
            {
                "query": query,
                "start": int(start_seconds) if start.microsecond == 0 else start_seconds,
                "end": int(end_seconds) if end.microsecond == 0 else end_seconds,
                "step": f"{step}s",
            },
        )
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if (
            not isinstance(data, dict)
            or payload.get("status") != "success"
            or data.get("resultType") != "matrix"
            or not isinstance(result := data.get("result"), list)
        ):
            raise RuntimeError("Expected a successful Prometheus matrix response")
        if len(result) > 1:
            raise RuntimeError(f"Prometheus returned {len(result)} series; expected at most one")
        if not result:
            return []

        series = result[0]
        if (
            not isinstance(series, dict)
            or not isinstance(raw_labels := series.get("metric"), dict)
            or not isinstance(samples := series.get("values", []), list)
            or not isinstance(histograms := series.get("histograms", []), list)
            or ("values" not in series and "histograms" not in series)
        ):
            raise RuntimeError("Invalid series in Prometheus matrix response")

        labels = {key: str(value) for key, value in raw_labels.items()}
        invalid_samples = len(histograms)
        out_of_order_samples = duplicate_rows = 0
        conflicts: set[datetime] = set()
        points: dict[datetime, MetricPoint] = {}
        previous_timestamp: datetime | None = None
        step_duration = timedelta(seconds=step)
        for sample in samples:
            try:
                if not isinstance(sample, list) or len(sample) != 2:
                    raise ValueError("Expected a timestamp and value pair")
                raw_timestamp, raw_value = sample
                if isinstance(raw_timestamp, bool) or isinstance(raw_value, bool):
                    raise ValueError("Expected a numeric timestamp and value")
                seconds = float(raw_timestamp)
                timestamp = datetime.fromtimestamp(seconds, UTC)
                if (
                    timestamp.timestamp() != seconds
                    or not start <= timestamp <= end
                    or (timestamp - start) % step_duration
                ):
                    raise ValueError("Timestamp is outside the requested evaluation grid")
                point = MetricPoint(
                    timestamp=timestamp,
                    service=service,
                    metric=metric,
                    value=float(raw_value),
                    unit=unit,
                    labels=labels,
                )
            except (ValueError, TypeError, OverflowError, OSError):
                invalid_samples += 1
                continue

            if previous_timestamp is not None and timestamp < previous_timestamp:
                out_of_order_samples += 1
            previous_timestamp = timestamp
            existing = points.get(timestamp)
            if existing is None:
                points[timestamp] = point
            else:
                duplicate_rows += 1
                if existing.value != point.value:
                    conflicts.add(timestamp)

        diagnostics = {
            "invalid_samples": invalid_samples,
            "out_of_order_samples": out_of_order_samples,
            "duplicate_rows": duplicate_rows,
            "conflicting_timestamps": len(conflicts),
        }
        for reason, count in diagnostics.items():
            METRIC_SAMPLE_ISSUES.labels(service, metric, reason).inc(count)
        issues = ", ".join(f"{name}={count}" for name, count in diagnostics.items() if count)
        if issues:
            logger.warning("Prometheus sample quality for %s/%s: %s", service, metric, issues)
        return [points[timestamp] for timestamp in sorted(points.keys() - conflicts)]


class CSVLogAdapter:
    """CSV columns: timestamp, service, message and optional level/event/trace_id/request_id."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def query_logs(self, start: datetime, end: datetime) -> list[LogRecord]:
        frame = pd.read_csv(self.path)
        records = []
        for row in frame.to_dict(orient="records"):
            payload: dict[str, Any] = {key: value for key, value in row.items() if pd.notna(value)}
            record = safe_normalise_log(payload, timestamp=payload.get("timestamp"))
            if record and start <= record.timestamp <= end:
                records.append(record)
        return deduplicate_and_sort(records)


class CSVMetricAdapter:
    """Long-form CSV columns: timestamp, service, metric, value and optional unit."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def query_metrics(
        self,
        query: str,
        service: str,
        metric: str,
        unit: str,
        start: datetime,
        end: datetime,
        step: int,
    ) -> list[MetricPoint]:
        del query, step
        frame = pd.read_csv(self.path)
        frame = frame[(frame["service"] == service) & (frame["metric"] == metric)]
        points = []
        for row in frame.to_dict(orient="records"):
            timestamp = parse_timestamp(row["timestamp"])
            if start <= timestamp <= end:
                try:
                    points.append(
                        MetricPoint(
                            timestamp=timestamp,
                            service=service,
                            metric=metric,
                            value=float(row["value"]),
                            unit=str(row.get("unit") or unit),
                        )
                    )
                except (ValueError, TypeError):
                    continue
        return sorted(points, key=lambda item: item.timestamp)
