from datetime import UTC, datetime, timedelta

from predictive_observability.domain import ForecastPoint
from predictive_observability.metric_anomaly import (
    predictive_degradation_event,
    residual_anomaly_event,
    score_residual,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def residual(actual=90, direction="both"):
    return score_residual(
        timestamp=NOW,
        service="payment-service",
        metric="cpu_usage_percent",
        actual=actual,
        predicted=50,
        lower_bound=40,
        upper_bound=60,
        historical_residuals=[0, 1, -1, 0.5, -0.5, 0],
        model_version="v1",
        unhealthy_direction=direction,
    )


def test_residual_detects_interval_violation_with_direction():
    result = residual()
    assert result.residual == 40
    assert result.direction == "high"
    assert result.is_anomaly
    event = residual_anomaly_event(
        result, criticality="critical", unhealthy_direction="high", aggregation_seconds=60
    )
    assert event.evidence["actual"] == 90
    assert event.severity in {"high", "critical"}


def test_unhealthy_direction_suppresses_opposite_deviation():
    result = residual(actual=20, direction="high")
    assert result.direction == "low"
    assert not result.is_anomaly


def test_normal_observation_is_not_anomaly():
    result = residual(actual=51)
    assert not result.is_anomaly
    assert result.score == 0


def test_predictive_warning_is_separate_from_current_anomaly():
    point = ForecastPoint(
        timestamp=NOW + timedelta(minutes=10),
        service="payment-service",
        metric="cpu_usage_percent",
        predicted=93,
        lower_bound=85,
        upper_bound=100,
        horizon_minutes=15,
        model_name="ets",
        model_version="v1",
    )
    warning = predictive_degradation_event(
        [point],
        latest_actual=70,
        latest_timestamp=NOW,
        criticality="high",
        unhealthy_direction="high",
        degradation_threshold=90,
        aggregation_seconds=60,
    )
    assert warning.anomaly_type.startswith("predictive_")
    assert warning.evidence["category"] == "predictive_warning_not_current_anomaly"
    assert warning.evidence["latest_actual"] == 70
    assert (
        predictive_degradation_event(
            [point],
            latest_actual=95,
            latest_timestamp=NOW,
            criticality="high",
            unhealthy_direction="high",
            degradation_threshold=90,
            aggregation_seconds=60,
        )
        is None
    )
