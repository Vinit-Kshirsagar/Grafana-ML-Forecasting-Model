from datetime import UTC, datetime, timedelta
from typing import Literal, cast

import pytest

from predictive_observability.domain import AnomalyEvent
from predictive_observability.storage import Database, IntelligenceRepository


@pytest.fixture
def repository(tmp_path):
    database = Database(f"sqlite:///{tmp_path / 'test.db'}")
    database.create_schema()
    return IntelligenceRepository(database)


@pytest.fixture
def base_time():
    return datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def make_event(
    event_id: str,
    service: str = "payment-service",
    source: str = "metrics",
    timestamp: datetime | None = None,
    severity: str = "high",
    score: float = 0.85,
    anomaly_type: str = "cpu_forecast_deviation",
) -> AnomalyEvent:
    timestamp = timestamp or datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    return AnomalyEvent(
        event_id=event_id,
        source=cast(Literal["logs", "metrics"], source),
        detector="test-detector",
        service=service,
        anomaly_type=anomaly_type,
        timestamp=timestamp,
        window_start=timestamp - timedelta(minutes=1),
        window_end=timestamp,
        severity=cast(Literal["informational", "low", "medium", "high", "critical"], severity),
        score=score,
        evidence={"actual": 90, "predicted": 40},
    )
