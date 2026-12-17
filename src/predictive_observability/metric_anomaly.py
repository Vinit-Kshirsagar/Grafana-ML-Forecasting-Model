import math
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np

from predictive_observability.domain import (
    AnomalyEvent,
    ForecastPoint,
    ResidualPoint,
    severity_for_score,
)


def score_residual(
    *,
    timestamp: datetime,
    service: str,
    metric: str,
    actual: float,
    predicted: float,
    lower_bound: float,
    upper_bound: float,
    historical_residuals: list[float],
    model_version: str,
    threshold: float = 0.72,
    unhealthy_direction: Literal["high", "low", "both"] = "both",
) -> ResidualPoint:
    residual = actual - predicted
    deviation_direction = "high" if residual > 0 else "low" if residual < 0 else "within"
    width = max(upper_bound - lower_bound, abs(predicted) * 0.02, 0.001)
    outside = max(lower_bound - actual, actual - upper_bound, 0.0)
    interval_violation = outside > 0
    interval_score = 0.0
    if interval_violation:
        interval_score = min(1.0, 0.75 + 0.25 * (1 - math.exp(-outside / width)))

    robust_z = 0.0
    mad_score = 0.0
    expected_residual = 0.0
    if len(historical_residuals) >= 5:
        values = np.asarray(historical_residuals, dtype=float)
        expected_residual = float(np.median(values))
        mad = float(np.median(np.abs(values - expected_residual)))
        scale = max(1.4826 * mad, abs(expected_residual) * 0.02, width * 0.01, 0.001)
        robust_z = abs(residual - expected_residual) / scale
        mad_score = min(1.0, 1 - math.exp(-max(0.0, robust_z - 2.0) / 3.0))

    score = max(interval_score, mad_score)
    direction_is_unhealthy = (
        unhealthy_direction == "both" or deviation_direction == unhealthy_direction
    )
    is_anomaly = score >= threshold and direction_is_unhealthy and deviation_direction != "within"
    return ResidualPoint(
        timestamp=timestamp,
        service=service,
        metric=metric,
        actual=actual,
        predicted=predicted,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        residual=residual,
        score=score,
        is_anomaly=is_anomaly,
        direction=deviation_direction,
        model_version=model_version,
    )


def residual_anomaly_event(
    residual: ResidualPoint,
    *,
    criticality: str,
    unhealthy_direction: str,
    aggregation_seconds: int,
) -> AnomalyEvent | None:
    if not residual.is_anomaly:
        return None
    return AnomalyEvent(
        source="metrics",
        detector="forecast_interval_and_mad_residual_detector",
        service=residual.service,
        anomaly_type=f"{residual.metric}_forecast_deviation",
        timestamp=residual.timestamp,
        window_start=residual.timestamp,
        window_end=residual.timestamp + timedelta(seconds=aggregation_seconds),
        severity=severity_for_score(residual.score, criticality),
        score=residual.score,
        model_version=residual.model_version,
        evidence={
            "actual": residual.actual,
            "predicted": residual.predicted,
            "lower_bound": residual.lower_bound,
            "upper_bound": residual.upper_bound,
            "residual": residual.residual,
            "direction": residual.direction,
            "unhealthy_direction": unhealthy_direction,
            "prediction_interval_violated": not (
                residual.lower_bound <= residual.actual <= residual.upper_bound
            ),
            "score_semantics": "Interval excess and robust residual magnitude; not a probability",
        },
    )


def predictive_degradation_event(
    forecasts: list[ForecastPoint],
    *,
    latest_actual: float,
    latest_timestamp: datetime,
    criticality: str,
    unhealthy_direction: Literal["high", "low", "both"],
    degradation_threshold: float,
    aggregation_seconds: int,
) -> AnomalyEvent | None:
    """Emit a future warning only when the latest observation has not crossed the limit."""
    currently_unhealthy = (
        unhealthy_direction == "high" and latest_actual >= degradation_threshold
    ) or (unhealthy_direction == "low" and latest_actual <= degradation_threshold)
    if currently_unhealthy or not forecasts:
        return None

    crossing: ForecastPoint | None = None
    for point in forecasts:
        if unhealthy_direction == "high" and point.predicted >= degradation_threshold:
            crossing = point
            break
        if unhealthy_direction == "low" and point.predicted <= degradation_threshold:
            crossing = point
            break
    if crossing is None:
        return None

    distance = abs(crossing.predicted - degradation_threshold)
    scale = max(abs(degradation_threshold) * 0.05, 0.01)
    score = min(0.94, 0.70 + 0.2 * (1 - math.exp(-distance / scale)))
    service = crossing.service
    return AnomalyEvent(
        source="metrics",
        detector="forecast_threshold_detector",
        service=service,
        anomaly_type=f"predictive_{crossing.metric}_degradation",
        timestamp=latest_timestamp,
        window_start=latest_timestamp,
        window_end=latest_timestamp + timedelta(seconds=aggregation_seconds),
        severity=severity_for_score(score, criticality),
        score=score,
        model_version=crossing.model_version,
        evidence={
            "category": "predictive_warning_not_current_anomaly",
            "latest_actual": latest_actual,
            "degradation_threshold": degradation_threshold,
            "direction": unhealthy_direction,
            "first_expected_crossing": crossing.timestamp.isoformat(),
            "predicted": crossing.predicted,
            "lower_bound": crossing.lower_bound,
            "upper_bound": crossing.upper_bound,
            "forecast_evidence": [
                {
                    "timestamp": item.timestamp.isoformat(),
                    "predicted": item.predicted,
                    "lower_bound": item.lower_bound,
                    "upper_bound": item.upper_bound,
                }
                for item in forecasts
            ],
        },
    )


def residual_evidence(residual: ResidualPoint, historical_residuals: list[float]) -> dict[str, Any]:
    return {
        "residual_history_count": len(historical_residuals),
        "recent_residuals": historical_residuals[-20:],
        "current": residual.model_dump(mode="json"),
    }
