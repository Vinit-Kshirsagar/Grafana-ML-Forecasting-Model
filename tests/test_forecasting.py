from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from predictive_observability.domain import MetricPoint
from predictive_observability.forecasting import (
    ARIMAForecaster,
    ETSForecaster,
    ModelManager,
    SeasonalNaiveForecaster,
    make_forecast_points,
    preprocess_metric_points,
    regression_metrics,
)


def test_preprocessing_aligns_deduplicates_and_interpolates_short_gaps():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    points = [
        MetricPoint(timestamp=start, service="a", metric="cpu", value=10),
        MetricPoint(timestamp=start + timedelta(seconds=20), service="a", metric="cpu", value=20),
        MetricPoint(timestamp=start + timedelta(minutes=2), service="a", metric="cpu", value=30),
        MetricPoint(timestamp=start + timedelta(minutes=4), service="a", metric="cpu", value=50),
    ]
    frame = preprocess_metric_points(points, 60)
    assert len(frame) == 5
    assert frame.iloc[0].value == 15
    assert frame.iloc[1].value == pytest.approx(22.5)
    assert bool(frame.iloc[1].imputed)
    assert frame.iloc[2].value == 30


def test_seasonal_naive_repeats_season_and_produces_ordered_intervals():
    values = np.array([1, 2, 3, 2, 3, 4], dtype=float)
    model = SeasonalNaiveForecaster(3).fit(values)
    predicted, lower, upper = model.predict(4)
    assert predicted.tolist() == [2, 3, 4, 2]
    assert np.all(lower <= predicted)
    assert np.all(upper >= predicted)


def test_ets_and_arima_generate_finite_forecasts():
    index = np.arange(48)
    values = 10 + index * 0.1 + np.sin(index / 3)
    ets = ETSForecaster().fit(values)
    arima = ARIMAForecaster().fit(values)
    for model in (ets, arima):
        predicted, lower, upper = model.predict(3)
        assert len(predicted) == 3
        assert np.isfinite(predicted).all()
        assert np.all(lower <= upper)


def test_forecast_points_and_regression_metrics():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    model = SeasonalNaiveForecaster(2).fit(np.array([1, 2, 1, 2], dtype=float), [start] * 4)
    points = make_forecast_points(model, "a", "cpu", "v1", start, 2, 60)
    assert points[0].timestamp == start + timedelta(minutes=1)
    assert points[1].horizon_minutes == 2
    metrics = regression_metrics(
        np.array([1.0, 2.0]), np.array([1.0, 3.0]), np.array([0.0, 1.0]), np.array([2.0, 4.0])
    )
    assert metrics["mae"] == 0.5
    assert metrics["prediction_interval_coverage"] == 1.0


def test_model_manager_validates_and_persists_candidate(repository, tmp_path):
    timestamps = [datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=i) for i in range(40)]
    values = 10 + np.tile([0, 1, 2, 1], 10)
    manager = ModelManager(repository, tmp_path, retraining_hours=24)
    model, info = manager.get_or_train(
        "payment-service",
        "cpu",
        "ets",
        values,
        timestamps,
        seasonal_period=4,
        confidence=0.95,
        validation_horizon=5,
    )
    assert model.name in {"ets", "seasonal_naive"}
    assert set(info.evaluation["candidates"]) == {"ets", "seasonal_naive"}
    assert repository.get_model(info.model_key).version == info.version
    artifact_directory = tmp_path / "forecasts" / "payment-service" / "cpu"
    assert (artifact_directory / f"{info.version}.joblib").exists()
    assert len(list(artifact_directory.glob("*.joblib"))) == 1
    _, repeated = manager.get_or_train(
        "payment-service",
        "cpu",
        "ets",
        values,
        timestamps,
        seasonal_period=4,
        confidence=0.95,
        validation_horizon=5,
    )
    assert repeated.version == info.version
    assert len(list(artifact_directory.glob("*.joblib"))) == 1
