import hashlib
import json
import logging
import math
import os
import pickle
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from predictive_observability.config import DEFAULT_ARIMA_ORDERS, ARIMAOrder
from predictive_observability.domain import (
    ForecastPoint,
    MetricPoint,
    ModelInfo,
    ensure_utc,
    utc_now,
)

logger = logging.getLogger(__name__)


class InsufficientDataError(ValueError):
    pass


def preprocess_metric_points(
    points: list[MetricPoint],
    interval_seconds: int = 60,
    aggregation: str = "mean",
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Aggregate on a UTC grid and fill only complete internal gaps of up to three buckets."""
    if (start is None) != (end is None):
        raise ValueError("Metric preprocessing requires both start and end bounds")

    frequency = f"{interval_seconds}s"
    timestamps = pd.DatetimeIndex([point.timestamp for point in points], tz="UTC")
    samples = pd.Series([point.value for point in points], index=timestamps, dtype=float)
    if aggregation == "last":
        samples = samples.sort_index(kind="stable")
    buckets = samples.groupby(
        pd.DatetimeIndex(samples.index).floor(frequency)  # ty: ignore[missing-attribute]
    )
    percentiles = {"p50": 0.50, "p90": 0.90, "p95": 0.95, "p99": 0.99}
    if aggregation in percentiles:
        values = buckets.quantile(percentiles[aggregation])
    else:
        values = buckets.agg(aggregation)
    values = values.where(np.isfinite(values))
    if start is not None and end is not None:
        first = pd.Timestamp(ensure_utc(start))
        stop = pd.Timestamp(ensure_utc(end))
        if not isinstance(first, pd.Timestamp) or not isinstance(stop, pd.Timestamp):
            raise ValueError("Metric preprocessing requires finite UTC bounds")
        if stop < first or first != first.floor(frequency) or stop != stop.floor(frequency):
            raise ValueError("Metric preprocessing requires ordered, bucket-aligned bounds")
        bucket_count = (stop - first).to_pytimedelta() // timedelta(seconds=interval_seconds)
        complete_index = pd.date_range(first, periods=bucket_count, freq=frequency)
    elif values.empty:
        complete_index = timestamps
    else:
        complete_index = pd.date_range(values.index.min(), values.index.max(), freq=frequency)
    values = values.reindex(complete_index)

    missing = values.isna()
    # Each run starts at an observed bucket and includes the missing buckets that follow it.
    runs = (~missing).cumsum()
    short_gaps = missing & missing.groupby(runs).transform("sum").le(3)
    if short_gaps.any():
        interpolated = values.interpolate(limit_area="inside")
        finite_runs = np.isfinite(interpolated).groupby(runs).transform("all")
        values = values.mask(short_gaps & finite_runs, interpolated)

    return pd.DataFrame(
        {
            "timestamp": complete_index,
            "value": values.to_numpy(),
            "imputed": (missing & values.notna()).to_numpy(),
        }
    )


class BaseForecaster(ABC):
    name = "base"

    @property
    def calibration(self) -> dict[str, Any]:
        return {"method": "heuristic"}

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


class SplitConformalForecaster(BaseForecaster):
    """A fitted forecaster with horizon-specific split-conformal intervals."""

    def __init__(
        self,
        model: BaseForecaster,
        calibration_values: np.ndarray,
        calibration_timestamps: list[datetime],
        confidence: float = 0.95,
    ):
        super().__init__(confidence)
        self.name = model.name
        self.model = model
        self.calibration_values = np.asarray(calibration_values, dtype=float)
        self.calibration_timestamps = calibration_timestamps
        self.confidence = confidence
        self._calibration_scores: dict[int, np.ndarray] | None = None
        self._horizon_widths: np.ndarray | None = None
        if len(self.calibration_values) < 3:
            raise InsufficientDataError("Conformal calibration needs at least three observations")
        self._fit_calibration()

    def _fit_calibration(self) -> None:
        if len(self.calibration_timestamps) != len(self.calibration_values):
            raise ValueError("Conformal calibration values and timestamps must be aligned")
        if not np.isfinite(self.calibration_values).all():
            raise ValueError("Conformal calibration values must be finite")
        self.values = self.model.values
        self.last_timestamp = self.model.last_timestamp
        self.residual_scale = self.model.residual_scale

    def set_calibration_scores(self, scores: dict[int, list[float]]) -> None:
        """Set out-of-sample, horizon-indexed nonconformity scores."""
        if not scores or min(scores) < 1:
            raise ValueError("Calibration scores require positive forecast horizons")
        maximum = max(scores)
        widths = np.empty(maximum, dtype=float)
        counts = {}
        normalized: dict[int, np.ndarray] = {}
        for horizon in range(1, maximum + 1):
            values = np.asarray(scores.get(horizon, []), dtype=float)
            if not len(values) or not np.isfinite(values).all():
                raise ValueError(f"No finite calibration scores for horizon {horizon}")
            values = np.sort(values)
            # Split-conformal order statistic, saturated at the largest score.
            rank = min(len(values), math.ceil((len(values) + 1) * self.confidence))
            widths[horizon - 1] = float(values[rank - 1])
            counts[str(horizon)] = len(values)
            normalized[horizon] = values
        self._calibration_scores = normalized
        self._horizon_widths = widths
        self._calibration_counts = counts

    def point_forecast(self, horizon: int) -> np.ndarray:
        return self.model.point_forecast(horizon)

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        predicted = np.asarray(self.point_forecast(horizon), dtype=float)
        if self._horizon_widths is None:
            raise RuntimeError("Conformal calibration was not fitted")
        widths = np.asarray(
            [
                self._horizon_widths[min(index, len(self._horizon_widths) - 1)]
                for index in range(horizon)
            ]
        )
        return predicted, predicted - widths, predicted + widths

    @property
    def calibration(self) -> dict[str, Any]:
        return {
            "method": "split_conformal",
            "confidence": self.confidence,
            "calibration_observations": len(self.calibration_values),
            "calibration_start": self.calibration_timestamps[0].isoformat(),
            "calibration_end": self.calibration_timestamps[-1].isoformat(),
            "calibration_scores_by_horizon": {
                str(horizon): values.tolist()
                for horizon, values in (self._calibration_scores or {}).items()
            },
            "calibration_score_count": getattr(self, "_calibration_counts", {}),
            "horizon_widths": self._horizon_widths.tolist()
            if self._horizon_widths is not None
            else [],
            "exchangeability_limit": "Coverage is for ordinary traffic, not injected faults",
        }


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

    @property
    def calibration(self) -> dict[str, Any]:
        return {"method": "native_arima", "confidence": self.confidence}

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
            enforce_stationarity=True,
            enforce_invertibility=True,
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
    algorithm: str,
    *,
    seasonal_period: int = 60,
    confidence: float = 0.95,
    arima_order: ARIMAOrder = (1, 1, 1),
) -> BaseForecaster:
    if algorithm == "seasonal_naive":
        return SeasonalNaiveForecaster(seasonal_period, confidence)
    if algorithm == "ets":
        return ETSForecaster(confidence)
    if algorithm == "arima":
        return ARIMAForecaster(order=arima_order, confidence=confidence)
    raise ValueError(f"Unsupported forecaster: {algorithm}")


def with_split_conformal(
    model: BaseForecaster,
    values: np.ndarray,
    timestamps: list[datetime],
    *,
    calibration_size: int = 30,
    horizon: int = 15,
    confidence: float = 0.95,
) -> BaseForecaster:
    """Wrap a fitted model with rolling-origin, horizon-specific split-conformal bands.

    Calibration origins are in the most recent suffix. Each origin's model sees
    only observations before that origin. The final wrapped model is still fit on
    all supplied observations; the calibration scores are never computed from
    fitted values of that final model.
    """
    if isinstance(model, ARIMAForecaster):
        return model
    if len(values) < 6 or len(timestamps) != len(values):
        return model
    seasonal_period = max(2, int(getattr(model, "seasonal_period", 60)))
    calibration_size = min(
        max(3, calibration_size, 2 * seasonal_period, horizon + 2 * seasonal_period),
        len(values) - 3,
    )
    calibration_values = values[-calibration_size:]
    calibration_timestamps = timestamps[-calibration_size:]
    training_window = min(len(values), max(2 * seasonal_period, 240))
    if training_window < len(values):
        model = create_forecaster(
            model.name,
            seasonal_period=seasonal_period,
            confidence=confidence,
            arima_order=getattr(model, "order", (1, 1, 1)),
        ).fit(values[-training_window:], timestamps[-training_window:])
    wrapped = SplitConformalForecaster(
        model,
        calibration_values,
        calibration_timestamps,
        confidence,
    )
    scores: dict[int, list[float]] = {step: [] for step in range(1, horizon + 1)}
    origin_candidates = list(
        range(max(3, len(values) - calibration_size), len(values) - horizon + 1)
    )
    if len(origin_candidates) > 24:
        indices = np.linspace(0, len(origin_candidates) - 1, 24, dtype=int)
        origin_candidates = [origin_candidates[index] for index in indices]
    for origin in origin_candidates:
        try:
            calibration_model = create_forecaster(
                model.name,
                seasonal_period=getattr(model, "seasonal_period", 60),
                confidence=confidence,
                arima_order=getattr(model, "order", (1, 1, 1)),
            ).fit(
                values[max(0, origin - training_window) : origin],
                timestamps[max(0, origin - training_window) : origin],
            )
            predicted = calibration_model.point_forecast(horizon)
            for step in range(1, horizon + 1):
                scores[step].append(float(abs(values[origin + step - 1] - predicted[step - 1])))
        except Exception:
            logger.warning("Skipping failed conformal calibration origin %d", origin, exc_info=True)
    available = {step: values for step, values in scores.items() if values}
    if len(origin_candidates) < 3 or any(
        len(available.get(step, [])) < 3 for step in range(1, horizon + 1)
    ):
        logger.warning("Insufficient rolling-origin scores; retaining heuristic intervals")
        return model
    wrapped.set_calibration_scores(available)
    return wrapped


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


def finite_forecast(
    model: BaseForecaster, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predicted, lower, upper = model.predict(horizon)
    if not (
        all(
            values.shape == (horizon,) and np.isfinite(values).all()
            for values in (predicted, lower, upper)
        )
        and (lower <= upper).all()
    ):
        raise ValueError("Forecast returned invalid values or prediction intervals")
    return predicted, lower, upper


def make_forecast_points(
    model: BaseForecaster,
    service: str,
    metric: str,
    version: str,
    last_timestamp: datetime,
    horizon: int,
    interval_seconds: int,
    *,
    lead_steps: int = 0,
) -> list[ForecastPoint]:
    predicted, lower, upper = finite_forecast(model, horizon + lead_steps)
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
                predicted=float(predicted[index + lead_steps]),
                lower_bound=float(lower[index + lead_steps]),
                upper_bound=float(upper[index + lead_steps]),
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
        min_selection_samples: int = 30,
        arima_orders: tuple[ARIMAOrder, ...] = DEFAULT_ARIMA_ORDERS,
        observed: np.ndarray | None = None,
        anomaly_threshold: float | None = None,
        threshold_provenance: dict[str, Any] | None = None,
    ) -> tuple[BaseForecaster, ModelInfo]:
        if len(values) != len(timestamps) or len(values) < 3 or not np.isfinite(values).all():
            raise InsufficientDataError("Forecast training requires aligned, finite observations")
        key = f"forecast:{service}:{metric}"
        now = utc_now()
        settings = {
            "requested_algorithm": requested_algorithm,
            "seasonal_period": seasonal_period,
            "prediction_confidence": confidence,
            "validation_horizon": validation_horizon,
            "min_selection_samples": min_selection_samples,
            "anomaly_threshold": anomaly_threshold,
            "threshold_provenance": threshold_provenance or {},
            "arima_orders": (
                [list(order) for order in arima_orders] if requested_algorithm == "arima" else []
            ),
        }
        previous: ModelInfo | None = self.repository.get_model(key)
        compatible = (
            previous if previous and previous.configuration.get("selection") == settings else None
        )
        selected_at = compatible.configuration.get("selected_at") if compatible else None
        # The holdout and its training prefix must come from a contiguous observed segment.
        imputed = np.flatnonzero(~observed) if observed is not None else []
        selection_start = imputed[-1] + 1 if len(imputed) else 0
        selection_values = values[selection_start:]
        selection_due = len(selection_values) >= min_selection_samples and (
            selected_at is None
            or now - ensure_utc(datetime.fromisoformat(selected_at)) >= self.retraining_interval
        )
        algorithm = compatible.algorithm if compatible else "seasonal_naive"
        order = (
            tuple(compatible.configuration["arima_order"])
            if compatible and algorithm == "arima"
            else None
        )
        evaluation: dict[str, Any] = compatible.evaluation if compatible else {}

        if selection_due:
            validation_size = max(2, min(validation_horizon, len(selection_values) // 4))
            test_size = validation_size
            train_values = selection_values[: -2 * validation_size]
            validation_values = selection_values[-2 * validation_size : -validation_size]
            test_values = selection_values[-validation_size:]
            train_timestamps = timestamps[selection_start : -2 * validation_size]
            candidates: dict[str, dict[str, Any]] = {}
            choices: dict[str, tuple[str, ARIMAOrder | None]] = {
                "seasonal_naive": ("seasonal_naive", None),
            }
            if requested_algorithm in {"ets", "arima"}:
                choices["ets"] = ("ets", None)
            if requested_algorithm == "arima":
                choices.update({f"arima{option}": ("arima", option) for option in arima_orders})
            for candidate_name, (family, candidate_order) in choices.items():
                try:
                    if candidate_order is not None and len(train_values) < max(
                        12, 3 * (sum(candidate_order) + 1)
                    ):
                        raise InsufficientDataError("Too few training rows for this ARIMA order")
                    candidate = self._fit(
                        family,
                        candidate_order,
                        train_values,
                        train_timestamps,
                        seasonal_period,
                        confidence,
                    )
                    predicted, lower, upper = finite_forecast(
                        candidate, validation_size + test_size
                    )
                    candidates[candidate_name] = {
                        **regression_metrics(
                            validation_values,
                            predicted[:validation_size],
                            lower[:validation_size],
                            upper[:validation_size],
                        ),
                        "test": regression_metrics(
                            test_values,
                            predicted[validation_size:],
                            lower[validation_size:],
                            upper[validation_size:],
                        ),
                    }
                except Exception as exc:
                    candidates[candidate_name] = {"error": str(exc), "rmse": None}

            def candidate_rmse(name: str) -> float:
                value = candidates[name].get("rmse")
                if isinstance(value, (int, float)) and math.isfinite(value):
                    return float(value)
                return math.inf

            ranked = sorted(choices, key=candidate_rmse)
            winner = ranked[0]
            if not math.isfinite(candidate_rmse(winner)):
                raise InsufficientDataError(
                    f"No forecasting candidate could be trained for {service}/{metric}"
                )
            algorithm, order = choices[winner]
            selected_at = now.isoformat()
            evaluation = {
                "split": "chronological train/validation/test; no shuffling",
                "training_observations": len(train_values),
                "validation_observations": validation_size,
                "test_observations": test_size,
                "candidates": candidates,
                "promotion_rule": "lowest validation RMSE; test block is held out from selection",
                "selected_candidate": winner,
                "selected_validation_score": candidates[winner],
                "test_score": candidates[winner].get("test"),
            }

        training_digest = hashlib.sha256(np.ascontiguousarray(values, dtype=float).tobytes())
        training_digest.update(
            np.asarray([ensure_utc(value).timestamp() for value in timestamps]).tobytes()
        )

        def model_version() -> str:
            digest = training_digest.copy()
            digest.update(json.dumps([settings, algorithm, order], sort_keys=True).encode())
            origin = ensure_utc(timestamps[-1]).strftime("%Y%m%dT%H%M%SZ")
            return f"{algorithm}-{origin}-{digest.hexdigest()[:12]}"

        version = model_version()
        artifact = self.model_dir / "forecasts" / service / metric / f"{version}.joblib"
        if compatible and compatible.version == version:
            try:
                with artifact.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                    if checksum != compatible.configuration.get("artifact_sha256"):
                        raise ValueError("Forecast artifact checksum mismatch")
                    stream.seek(0)
                    model = joblib.load(stream)
                if not isinstance(model, BaseForecaster) or model.name != algorithm:
                    raise ValueError("Persisted forecast model has an unexpected type")
                if selection_due:
                    compatible.configuration["selected_at"] = selected_at
                    compatible.evaluation = evaluation
                    self.repository.upsert_model(compatible)
                return model, compatible
            except (OSError, ValueError, EOFError, ImportError, AttributeError, pickle.PickleError):
                logger.warning("Refitting unavailable forecast artifact %s", artifact)

        try:
            model = self._fit(algorithm, order, values, timestamps, seasonal_period, confidence)
            model = with_split_conformal(
                model,
                values,
                timestamps,
                calibration_size=max(3, min(30, len(values) // 3)),
                confidence=confidence,
            )
            finite_forecast(model, validation_horizon)
        except Exception:
            if algorithm == "seasonal_naive":
                raise
            logger.warning(
                "Forecast refit failed for %s/%s; using Seasonal Naive",
                service,
                metric,
                exc_info=True,
            )
            # Keep candidate scores in the registry even when the full-window refit fails.
            evaluation = {**evaluation, "full_fit_fallback_from": algorithm}
            algorithm, order = "seasonal_naive", None
            version = model_version()
            artifact = artifact.with_name(f"{version}.joblib")
            model = self._fit(algorithm, order, values, timestamps, seasonal_period, confidence)
            model = with_split_conformal(
                model,
                values,
                timestamps,
                calibration_size=max(3, min(30, len(values) // 3)),
                confidence=confidence,
            )

        artifact.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=artifact.parent, suffix=".tmp", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            joblib.dump(model, temporary)
            with temporary.open("rb") as stream:
                artifact_checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            os.replace(temporary, artifact)
        finally:
            temporary.unlink(missing_ok=True)
        old_artifacts = sorted(
            (path for path in artifact.parent.glob("*.joblib") if path != artifact),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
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
                **settings,
                "selection": settings,
                "arima_order": order,
                "selected_at": selected_at,
                "artifact_sha256": artifact_checksum,
                "prediction_interval": getattr(
                    model,
                    "calibration",
                    {"method": "native_arima" if algorithm == "arima" else "split_conformal"},
                ),
            },
            evaluation=evaluation,
            artifact_path=str(artifact),
            active=True,
        )
        self.repository.upsert_model(info)
        for old_artifact in old_artifacts[4:]:
            old_artifact.unlink(missing_ok=True)
        return model, info

    @staticmethod
    def _fit(
        algorithm: str,
        order: ARIMAOrder | None,
        values: np.ndarray,
        timestamps: list[datetime],
        seasonal_period: int,
        confidence: float,
    ) -> BaseForecaster:
        model = create_forecaster(
            algorithm,
            seasonal_period=seasonal_period,
            confidence=confidence,
            arima_order=order or (1, 1, 1),
        ).fit(values, timestamps)
        if isinstance(model, ARIMAForecaster) and not model.fitted_model.mle_retvals.get(
            "converged", True
        ):
            raise ValueError("ARIMA fit failed to converge")
        return model
