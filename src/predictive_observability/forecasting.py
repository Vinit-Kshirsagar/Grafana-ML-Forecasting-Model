import hashlib
import math
import os
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from predictive_observability.domain import (
    ForecastPoint,
    MetricPoint,
    ModelInfo,
    ensure_utc,
    utc_now,
)


class InsufficientDataError(ValueError):
    pass


def preprocess_metric_points(
    points: list[MetricPoint], interval_seconds: int = 60, aggregation: str = "mean"
) -> pd.DataFrame:
    """Deduplicate, order and align observations, interpolating at most three internal gaps."""
    if not points:
        return pd.DataFrame(columns=["timestamp", "value", "imputed"])
    frame = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp(ensure_utc(point.timestamp)) for point in points],
            "value": [point.value for point in points],
        }
    )
    frame["timestamp"] = frame["timestamp"].dt.floor(f"{interval_seconds}s")
    frame = (
        frame.groupby("timestamp", as_index=True)["value"].agg(aggregation).sort_index().to_frame()
    )
    complete_index = pd.date_range(
        frame.index.min(), frame.index.max(), freq=f"{interval_seconds}s", tz="UTC"
    )
    frame = frame.reindex(complete_index)
    frame["imputed"] = frame["value"].isna()
    frame["value"] = frame["value"].interpolate(limit=3, limit_area="inside")
    frame = frame.dropna(subset=["value"])
    frame["imputed"] = frame["imputed"].fillna(False).astype(bool)
    frame.index.name = "timestamp"
    return frame.reset_index()[["timestamp", "value", "imputed"]]


class BaseForecaster(ABC):
    name = "base"

    def __init__(self, confidence: float = 0.95):
        self.confidence = confidence
        self.values = np.asarray([])
        self.last_timestamp: datetime | None = None
        self.residual_scale = 1.0

    def fit(self, values: np.ndarray, timestamps: list[datetime] | None = None) -> "BaseForecaster":
        clean = np.asarray(values, dtype=float)
        clean = clean[np.isfinite(clean)]
        if len(clean) < 3:
            raise InsufficientDataError("At least three finite metric observations are required")
        self.values = clean
        self.last_timestamp = timestamps[-1] if timestamps else utc_now()
        return self

    @abstractmethod
    def point_forecast(self, horizon: int) -> np.ndarray:
        raise NotImplementedError

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        predicted = np.asarray(self.point_forecast(horizon), dtype=float)
        z_value = NormalDist().inv_cdf(0.5 + self.confidence / 2)
        steps = np.sqrt(np.arange(1, horizon + 1))
        margin = z_value * self.residual_scale * steps
        return predicted, predicted - margin, predicted + margin


class SeasonalNaiveForecaster(BaseForecaster):
    name = "seasonal_naive"

    def __init__(self, seasonal_period: int = 60, confidence: float = 0.95):
        super().__init__(confidence)
        self.seasonal_period = seasonal_period

    def fit(
        self, values: np.ndarray, timestamps: list[datetime] | None = None
    ) -> "SeasonalNaiveForecaster":
        super().fit(values, timestamps)
        period = self.seasonal_period
        if len(self.values) > period:
            residuals = self.values[period:] - self.values[:-period]
        else:
            residuals = np.diff(self.values)
        centre = float(np.mean(np.abs(self.values)))
        scale_floor = max(centre * 0.005, 0.001)
        self.residual_scale = (
            max(float(np.std(residuals, ddof=1)), scale_floor)
            if len(residuals) > 1
            else scale_floor
        )
        return self

    def point_forecast(self, horizon: int) -> np.ndarray:
        if len(self.values) < self.seasonal_period:
            return np.repeat(self.values[-1], horizon)
        season = self.values[-self.seasonal_period :]
        return np.asarray([season[index % self.seasonal_period] for index in range(horizon)])


class ETSForecaster(BaseForecaster):
    name = "ets"

    def __init__(self, confidence: float = 0.95):
        super().__init__(confidence)
        self.fitted_model: Any = None

    def fit(self, values: np.ndarray, timestamps: list[datetime] | None = None) -> "ETSForecaster":
        super().fit(values, timestamps)
        trend = "add" if len(self.values) >= 10 else None
        model = ExponentialSmoothing(
            self.values,
            trend=trend,
            damped_trend=bool(trend),
            seasonal=None,
            initialization_method="estimated",
        )
        self.fitted_model = model.fit(optimized=True, remove_bias=False)
        residuals = self.values - np.asarray(self.fitted_model.fittedvalues)
        scale_floor = max(float(np.mean(np.abs(self.values))) * 0.005, 0.001)
        self.residual_scale = max(float(np.std(residuals[1:], ddof=1)), scale_floor)
        return self

    def point_forecast(self, horizon: int) -> np.ndarray:
        if self.fitted_model is None:
            raise RuntimeError("ETS model is not fitted")
        return np.asarray(self.fitted_model.forecast(horizon), dtype=float)


class ARIMAForecaster(BaseForecaster):
    name = "arima"

    def __init__(self, order: tuple[int, int, int] = (1, 1, 1), confidence: float = 0.95):
        super().__init__(confidence)
        self.order = order
        self.fitted_model: Any = None

    def fit(
        self, values: np.ndarray, timestamps: list[datetime] | None = None
    ) -> "ARIMAForecaster":
        super().fit(values, timestamps)
        model = ARIMA(
            self.values,
            order=self.order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted_model = model.fit()
        fitted = np.asarray(self.fitted_model.fittedvalues)
        residuals = self.values[-len(fitted) :] - fitted
        finite = residuals[np.isfinite(residuals)]
        scale_floor = max(float(np.mean(np.abs(self.values))) * 0.005, 0.001)
        self.residual_scale = (
            max(float(np.std(finite, ddof=1)), scale_floor) if len(finite) > 1 else scale_floor
        )
        return self

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.fitted_model is None:
            raise RuntimeError("ARIMA model is not fitted")
        result = self.fitted_model.get_forecast(horizon)
        predicted = np.asarray(result.predicted_mean, dtype=float)
        intervals = np.asarray(result.conf_int(alpha=1 - self.confidence), dtype=float)
        return predicted, intervals[:, 0], intervals[:, 1]

    def point_forecast(self, horizon: int) -> np.ndarray:
        return self.predict(horizon)[0]


def create_forecaster(
    algorithm: str, *, seasonal_period: int = 60, confidence: float = 0.95
) -> BaseForecaster:
    if algorithm == "seasonal_naive":
        return SeasonalNaiveForecaster(seasonal_period, confidence)
    if algorithm == "ets":
        return ETSForecaster(confidence)
    if algorithm == "arima":
        return ARIMAForecaster(confidence=confidence)
    raise ValueError(f"Unsupported forecaster: {algorithm}")


def regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = actual - predicted
    nonzero = np.abs(actual) > 1e-9
    result: dict[str, float | int | None] = {
        "observations": len(actual),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape_percent": float(np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100)
        if nonzero.any()
        else None,
    }
    if lower is not None and upper is not None:
        lower = np.asarray(lower)
        upper = np.asarray(upper)
        result["prediction_interval_coverage"] = float(
            np.mean((actual >= lower) & (actual <= upper))
        )
        result["mean_prediction_interval_width"] = float(np.mean(upper - lower))
    return result


def make_forecast_points(
    model: BaseForecaster,
    service: str,
    metric: str,
    version: str,
    last_timestamp: datetime,
    horizon: int,
    interval_seconds: int,
) -> list[ForecastPoint]:
    predicted, lower, upper = model.predict(horizon)
    generated_at = utc_now()
    points = []
    for index in range(horizon):
        points.append(
            ForecastPoint(
                timestamp=ensure_utc(last_timestamp)
                + timedelta(seconds=interval_seconds * (index + 1)),
                generated_at=generated_at,
                service=service,
                metric=metric,
                predicted=float(predicted[index]),
                lower_bound=float(lower[index]),
                upper_bound=float(upper[index]),
                horizon_minutes=max(1, math.ceil(horizon * interval_seconds / 60)),
                model_name=model.name,
                model_version=version,
            )
        )
    return points


class ModelManager:
    """Validate candidates against a naive baseline before changing the active algorithm."""

    def __init__(self, repository: Any, model_dir: str | Path, retraining_hours: int = 24):
        self.repository = repository
        self.model_dir = Path(model_dir)
        self.retraining_interval = timedelta(hours=retraining_hours)

    def get_or_train(
        self,
        service: str,
        metric: str,
        requested_algorithm: str,
        values: np.ndarray,
        timestamps: list[datetime],
        *,
        seasonal_period: int,
        confidence: float,
        validation_horizon: int,
    ) -> tuple[BaseForecaster, ModelInfo]:
        key = f"forecast:{service}:{metric}"
        previous: ModelInfo | None = self.repository.get_model(key)
        now = utc_now()
        selected_at = now
        if previous and previous.configuration.get("selected_at"):
            selected_at = datetime.fromisoformat(previous.configuration["selected_at"])
        selection_due = previous is None or now - selected_at >= self.retraining_interval
        algorithm = previous.algorithm if previous and not selection_due else requested_algorithm
        evaluation: dict[str, Any] = previous.evaluation if previous else {}

        if selection_due:
            validation_size = max(2, min(validation_horizon, len(values) // 4))
            train_values = values[:-validation_size]
            validation_values = values[-validation_size:]
            train_timestamps = timestamps[:-validation_size]
            candidates: dict[str, dict[str, Any]] = {}
            for candidate_name in dict.fromkeys([requested_algorithm, "seasonal_naive"]):
                try:
                    candidate = create_forecaster(
                        candidate_name, seasonal_period=seasonal_period, confidence=confidence
                    ).fit(train_values, train_timestamps)
                    predicted, lower, upper = candidate.predict(validation_size)
                    candidates[candidate_name] = regression_metrics(
                        validation_values, predicted, lower, upper
                    )
                except Exception as exc:
                    candidates[candidate_name] = {"error": str(exc), "rmse": None}

            def candidate_rmse(name: str) -> float:
                value = candidates[name].get("rmse")
                return float(value) if isinstance(value, (int, float)) else math.inf

            baseline_rmse = candidate_rmse("seasonal_naive")
            requested_rmse = candidate_rmse(requested_algorithm)
            algorithm = requested_algorithm if requested_rmse <= baseline_rmse else "seasonal_naive"
            if not math.isfinite(candidate_rmse(algorithm)):
                raise InsufficientDataError(
                    f"No forecasting candidate could be trained for {service}/{metric}"
                )
            evaluation = {
                "split": "chronological train/validation; no shuffling",
                "validation_observations": validation_size,
                "candidates": candidates,
                "promotion_rule": (
                    "requested model promoted only when validation RMSE <= seasonal naive RMSE"
                ),
            }

        model = create_forecaster(
            algorithm, seasonal_period=seasonal_period, confidence=confidence
        ).fit(values, timestamps)
        training_digest = hashlib.sha256(
            np.ascontiguousarray(values, dtype=float).tobytes()
        ).hexdigest()[:12]
        version = f"{algorithm}-{timestamps[-1].strftime('%Y%m%dT%H%M%SZ')}-{training_digest}"
        artifact = self.model_dir / "forecasts" / service / metric / f"{version}.joblib"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        temporary = artifact.with_suffix(".tmp")
        joblib.dump(model, temporary)
        os.replace(temporary, artifact)
        old_artifacts = sorted(
            (path for path in artifact.parent.glob("*.joblib") if path != artifact),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for old_artifact in old_artifacts[4:]:
            old_artifact.unlink()
        info = ModelInfo(
            model_key=key,
            name=f"{service}/{metric} forecaster",
            algorithm=algorithm,
            version=version,
            service=service,
            metric=metric,
            training_timestamp=now,
            training_dataset=(
                f"Prometheus {timestamps[0].isoformat()}..{timestamps[-1].isoformat()}; "
                f"{len(values)} aligned observations"
            ),
            configuration={
                "requested_algorithm": requested_algorithm,
                "seasonal_period": seasonal_period,
                "prediction_confidence": confidence,
                "selected_at": selected_at.isoformat(),
            },
            evaluation=evaluation,
            artifact_path=str(artifact),
            active=True,
        )
        self.repository.upsert_model(info)
        return model, info
