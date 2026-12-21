from datetime import UTC, datetime, timedelta

import pytest

from predictive_observability.domain import ForecastPoint
from predictive_observability.metric_anomaly import (
    comparable_residuals,
    predictive_degradation_event,
    residual_anomaly_event,
    score_residual,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def residual(actual=90, direction="both", history=(0, 1, -1, 0.5, -0.5, 0)):
    return score_residual(
        timestamp=NOW,
        service="payment-service",
        metric="cpu_usage_percent",
        actual=actual,
        predicted=50,
        lower_bound=40,
        upper_bound=60,
        historical_residuals=list(history),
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
    assert event is not None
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


@pytest.mark.parametrize(("actual", "direction"), [(60.001, "high"), (39.999, "low")])
@pytest.mark.parametrize("history", [(), (0,) * 6])
def test_small_interval_breach_stays_below_threshold(actual, direction, history):
    result = residual(actual, direction, history)
    assert 0 <= result.score < 0.72
    assert not result.is_anomaly


@pytest.mark.parametrize(("actual", "direction"), [(90, "high"), (10, "low")])
def test_large_interval_breach_detected_without_residual_history(actual, direction):
    assert residual(actual, direction, ()).is_anomaly


def test_mad_cannot_flag_shift_opposite_to_the_residual_direction():
    result = residual(actual=51, direction="high", history=(30,) * 6)
    assert not result.is_anomaly


def test_mad_does_not_flag_a_near_prediction_after_a_biased_history():
    result = residual(actual=50.1, direction="high", history=(-30,) * 6)
    assert result.score < 0.72
    assert not result.is_anomaly


@pytest.mark.parametrize(
    ("history_count", "expected_severity"), [(0, "medium"), (4, "medium"), (5, "critical")]
)
def test_extreme_breach_can_alert_during_warmup_with_bounded_severity(
    history_count, expected_severity
):
    result = residual(history=(0,) * history_count)
    event = residual_anomaly_event(
        result,
        criticality="critical",
        unhealthy_direction="high",
        aggregation_seconds=60,
        residual_history_count=history_count,
    )
    assert event is not None
    assert event.severity == expected_severity
    assert event.evidence["warming_up"] == (history_count < 5)


@pytest.mark.parametrize("change", ["forecast_level", "model_family", "gap", "age"])
def test_residual_history_ends_at_operating_change_or_time_limit(change):
    minute = timedelta(minutes=1)
    template = residual(actual=51, history=())
    recent = [
        template.model_copy(
            update={
                "timestamp": NOW - offset * minute,
                "model_version": "ets-new",
            }
        )
        for offset in range(5, 0, -1)
    ]
    old_values = {
        "timestamp": NOW - 6 * minute,
        "model_version": "ets-old",
        "residual": -40,
    }
    if change == "forecast_level":
        old_values["predicted"] = 120
    elif change == "model_family":
        old_values["model_version"] = "seasonal_naive-old"
    elif change == "gap":
        old_values["timestamp"] = NOW - 9 * minute
    else:
        # Keep the history continuous so the age limit is exercised independently of gaps.
        recent = [
            template.model_copy(
                update={"timestamp": NOW - offset * minute, "model_version": "ets-old"}
            )
            for offset in range(60, 5, -1)
        ] + recent
        old_values["timestamp"] = NOW - 61 * minute
    old = template.model_copy(update=old_values)
    cutoff = comparable_residuals(
        [old, *recent],
        timestamp=NOW,
        predicted=50,
        lower_bound=40,
        upper_bound=60,
        model_version="backtest-ets-current",
        interval=minute,
        excluded={NOW - 2 * minute},
    )
    assert cutoff == [1.0] * (len(recent) - 1)


@pytest.mark.parametrize(("direction", "sign"), [("high", 1), ("low", -1)])
def test_predictive_warning_waits_for_the_whole_interval_to_cross(direction, sign):
    threshold = 50

    def point(minutes, distance, width):
        predicted = threshold + sign * distance
        return ForecastPoint(
            timestamp=NOW + timedelta(minutes=minutes),
            service="payment-service",
            metric="cpu_usage_percent",
            predicted=predicted,
            lower_bound=predicted - width,
            upper_bound=predicted + width,
            horizon_minutes=15,
            model_name="ets",
            model_version="v1",
        )

    def detect(points):
        return predictive_degradation_event(
            points,
            latest_actual=threshold - 10 * sign,
            latest_timestamp=NOW,
            criticality="high",
            unhealthy_direction=direction,
            degradation_threshold=threshold,
            aggregation_seconds=60,
        )

    uncertain = point(1, 2, 5)
    supported = point(3, 7, 2)
    assert detect([uncertain]) is None
    assert detect([point(0, 20, 1)]) is None
    warning = detect([supported, uncertain])
    assert warning.evidence["first_point_crossing"] == uncertain.timestamp.isoformat()
    assert warning.evidence["first_expected_crossing"] == supported.timestamp.isoformat()
    assert warning.evidence["supporting_bound"] == threshold + sign * 5


def test_predictive_warning_is_separate_from_current_anomaly():
    point = ForecastPoint(
        timestamp=NOW + timedelta(minutes=10),
        service="payment-service",
        metric="cpu_usage_percent",
        predicted=93,
        lower_bound=91,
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
    assert warning is not None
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
