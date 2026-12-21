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

MIN_RESIDUAL_HISTORY = 5
RESIDUAL_HISTORY_BUCKETS = 60


def comparable_residuals(
    history: list[ResidualPoint],
    *,
    timestamp: datetime,
    predicted: float,
    lower_bound: float,
    upper_bound: float,
    model_version: str,
    interval: timedelta,
    excluded: set[datetime],
) -> list[float]:
    """Keep the recent run of comparable forecasts, excluding confirmed failures."""
    cutoff = timestamp - RESIDUAL_HISTORY_BUCKETS * interval
    current_family = model_version.removeprefix("backtest-").split("-", 1)[0]
    current_width = upper_bound - lower_bound
    newer = timestamp
    stable = []
    for point in reversed(history):
        if point.timestamp < cutoff or newer - point.timestamp > 2 * interval:
            break
        newer = point.timestamp
        if point.timestamp in excluded:
            continue
        family = point.model_version.removeprefix("backtest-").split("-", 1)[0]
        prior_width = point.upper_bound - point.lower_bound
        level_tolerance = max(min(current_width, prior_width), abs(predicted) * 0.05, 0.001)
        if family != current_family or abs(point.predicted - predicted) > level_tolerance:
            break
        if math.isfinite(point.residual):
            stable.append(point.residual)
    return list(reversed(stable))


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
    directional_span = upper_bound - predicted if residual > 0 else predicted - lower_bound
    practical_scale = max(directional_span, abs(predicted) * 0.01, 0.0005)
    outside = max(lower_bound - actual, actual - upper_bound, 0.0)
    interval_score = -math.expm1(-outside / practical_scale)

    mad_score = 0.0
    values = np.asarray(historical_residuals, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) >= MIN_RESIDUAL_HISTORY:
        expected_residual = float(np.median(values))
        mad = float(np.median(np.abs(values - expected_residual)))
        scale = max(1.4826 * mad, abs(expected_residual) * 0.02, width * 0.01, 0.001)
        centered_residual = residual - expected_residual
        if centered_residual * residual > 0:
            robust_z = abs(centered_residual) / scale
            robust_score = -math.expm1(-max(0.0, robust_z - 2.0) / 3.0)
            practical_deviation = min(abs(residual), abs(centered_residual))
            magnitude_score = -math.expm1(-practical_deviation / practical_scale)
            mad_score = min(robust_score, magnitude_score)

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
    residual_history_count: int = MIN_RESIDUAL_HISTORY,
) -> AnomalyEvent | None:
    if not residual.is_anomaly:
        return None
    warming_up = residual_history_count < MIN_RESIDUAL_HISTORY
    severity = severity_for_score(residual.score, criticality)
    if warming_up and severity in {"high", "critical"}:
        severity = "medium"
    return AnomalyEvent(
        source="metrics",
        detector="forecast_interval_and_mad_residual_detector",
        service=residual.service,
        anomaly_type=f"{residual.metric}_forecast_deviation",
        timestamp=residual.timestamp,
        window_start=residual.timestamp,
        window_end=residual.timestamp + timedelta(seconds=aggregation_seconds),
        severity=severity,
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
            "warming_up": warming_up,
            "residual_history_count": residual_history_count,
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

    if unhealthy_direction == "both":
        return None
    future = sorted(
        (
            point
            for point in forecasts
            if point.timestamp > latest_timestamp
            and all(
                math.isfinite(value)
                for value in (point.predicted, point.lower_bound, point.upper_bound)
            )
            and point.lower_bound <= point.predicted <= point.upper_bound
        ),
        key=lambda point: point.timestamp,
    )
    sign = 1 if unhealthy_direction == "high" else -1
    point_crossing = None
    crossing = None
    supporting_bound = degradation_threshold
    for point in future:
        if sign * (point.predicted - degradation_threshold) < 0:
            continue
        if point_crossing is None:
            point_crossing = point.timestamp
        bound = point.lower_bound if sign == 1 else point.upper_bound
        if sign * (bound - degradation_threshold) >= 0:
            crossing, supporting_bound = point, bound
            break
    if crossing is None or point_crossing is None:
        return None

    distance = abs(supporting_bound - degradation_threshold)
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
            "first_point_crossing": point_crossing.isoformat(),
            "supporting_bound": supporting_bound,
            "uncertainty_rule": "entire prediction interval reaches the unhealthy threshold",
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
                for item in future
            ],
        },
    )


def residual_evidence(residual: ResidualPoint, historical_residuals: list[float]) -> dict[str, Any]:
    return {
        "residual_history_count": len(historical_residuals),
        "recent_residuals": historical_residuals[-20:],
        "current": residual.model_dump(mode="json"),
    }
