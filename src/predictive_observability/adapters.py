import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
import pandas as pd

from predictive_observability.domain import LogRecord, MetricPoint
from predictive_observability.normalisation import (
    deduplicate_and_sort,
    parse_timestamp,
    safe_normalise_log,
)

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
    def __init__(self, base_url: str, timeout: float = 20):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)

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
        response = self.client.get(
            f"{self.base_url}/api/v1/query_range",
            params={
                "query": query,
                "start": start.timestamp(),
                "end": end.timestamp(),
                "step": f"{step}s",
            },
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Prometheus query failed: {payload}")
        points: list[MetricPoint] = []
        for series in payload.get("data", {}).get("result", []):
            labels = {key: str(value) for key, value in series.get("metric", {}).items()}
            for timestamp, raw_value in series.get("values", []):
                try:
                    value = float(raw_value)
                    point = MetricPoint(
                        timestamp=parse_timestamp(timestamp),
                        service=service,
                        metric=metric,
                        value=value,
                        unit=unit,
                        labels=labels,
                    )
                    points.append(point)
                except (ValueError, TypeError):
                    continue
        return sorted(points, key=lambda item: item.timestamp)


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
