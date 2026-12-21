from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from predictive_observability.config import MetricConfig
from predictive_observability.domain import MetricPoint
from predictive_observability.forecasting import (
    ARIMAForecaster,
    ETSForecaster,
    ModelManager,
    SeasonalNaiveForecaster,
    make_forecast_points,
    preprocess_metric_points,
    regression_metrics,
    with_split_conformal,
)


@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [
        ("mean", 14),
        ("min", 2),
        ("max", 30),
        ("sum", 42),
        ("count", 3),
        ("last", 2),
        ("p50", 10),
        ("p90", 26),
        ("p95", 28),
        ("p99", 29.6),
    ],
)
def test_preprocessing_applies_configured_bucket_aggregation(aggregation, expected):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    points = [
        MetricPoint(
            timestamp=start + timedelta(seconds=offset), value=value, service="a", metric="m"
        )
        for offset, value in [(45, 2), (15, 30), (0, 10)]
    ]
    frame = preprocess_metric_points(
        points, aggregation=aggregation, start=start, end=start + timedelta(minutes=2)
    )
    assert frame.iloc[0].value == pytest.approx(expected)
    assert np.isnan(frame.iloc[1].value)
    assert not frame["imputed"].any()


def test_preprocessing_aggregates_distinct_samples_and_interpolates_short_gaps():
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


@pytest.mark.parametrize("gap_length", [1, 3, 4, 12])
def test_preprocessing_fills_only_short_internal_runs(gap_length):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    minute = timedelta(minutes=1)
    left = start + minute
    right = left + (gap_length + 1) * minute
    end = right + 2 * minute
    points = [
        MetricPoint(timestamp=timestamp, value=value, service="a", metric="cpu")
        for timestamp, value in [
            (end, 99),
            (right, 20),
            (start - minute, 99),
            (left, 10),
        ]
    ]
    frame = preprocess_metric_points(points, start=start, end=end)

    assert frame["timestamp"].tolist() == [start + i * minute for i in range(gap_length + 4)]
    assert frame.iloc[[1, -2]]["value"].to_list() == [10, 20]
    for edge in (frame.iloc[0], frame.iloc[-1]):
        assert np.isnan(edge.value)
        assert not edge.imputed
    gap = frame.iloc[2:-2]
    if gap_length <= 3:
        np.testing.assert_allclose(gap["value"], np.linspace(10, 20, gap_length + 2)[1:-1])
        assert gap["imputed"].all()
    else:
        assert gap["value"].isna().all()
        assert not gap["imputed"].any()


def test_preprocessing_materializes_empty_windows_when_bounded():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    frame = preprocess_metric_points([], start=start, end=start + timedelta(minutes=2))

    assert frame.columns.to_list() == ["timestamp", "value", "imputed"]
    assert frame["timestamp"].to_list() == [start, start + timedelta(minutes=1)]
    assert frame["value"].isna().all()
    assert not frame["imputed"].any()
    assert preprocess_metric_points([], start=start, end=start).empty
    assert preprocess_metric_points([]).empty


def test_seasonal_naive_repeats_season_and_produces_ordered_intervals():
    values = np.array([1, 2, 3, 2, 3, 4], dtype=float)
    model = SeasonalNaiveForecaster(3).fit(values)
    predicted, lower, upper = model.predict(4)
    assert predicted.tolist() == [2, 3, 4, 2]
    assert np.all(lower <= predicted)
    assert np.all(upper >= predicted)


def test_split_conformal_uses_out_of_sample_horizon_scores():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    index = np.arange(120)
    values = 20 + 3 * np.sin(2 * np.pi * index / 12)
    timestamps = [start + timedelta(minutes=i) for i in range(len(values))]
    model = with_split_conformal(
        SeasonalNaiveForecaster(12).fit(values, timestamps),
        values,
        timestamps,
        calibration_size=36,
        horizon=6,
        confidence=0.95,
    )
    predicted, lower, upper = model.predict(6)
    assert model.calibration["method"] == "split_conformal"
    assert len(model.calibration["horizon_widths"]) == 6
    assert model.calibration["calibration_score_count"]["6"] >= 3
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
    delayed = make_forecast_points(model, "a", "cpu", "v1", start, 2, 60, lead_steps=1)
    assert [point.predicted for point in delayed] == [2, 1]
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
        anomaly_threshold=0.7330804636538342,
        threshold_provenance={"source": "test"},
    )
    assert model.name in {"ets", "seasonal_naive"}
    assert set(info.evaluation["candidates"]) == {"ets", "seasonal_naive"}
    assert info.evaluation["test_score"] is not None
    assert info.evaluation["test_score"]["observations"] == 5
    assert info.configuration["anomaly_threshold"] == 0.7330804636538342
    assert info.configuration["threshold_provenance"] == {"source": "test"}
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
        anomaly_threshold=0.7330804636538342,
        threshold_provenance={"source": "test"},
    )
    assert repeated.version == info.version
    assert len(list(artifact_directory.glob("*.joblib"))) == 1


def test_model_selection_refreshes_once_and_reuses_identical_fit(repository, tmp_path, monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    now = start
    monkeypatch.setattr("predictive_observability.forecasting.utc_now", lambda: now)
    timestamps = [start + timedelta(minutes=i) for i in range(40)]
    values = 10 + np.tile([0, 1, 2, 1], 10)
    manager = ModelManager(repository, tmp_path, retraining_hours=1)
    fit = Mock(wraps=manager._fit)
    monkeypatch.setattr(manager, "_fit", fit)
    options: dict[str, Any] = {"seasonal_period": 4, "confidence": 0.95, "validation_horizon": 5}
    _, first = manager.get_or_train("service", "cpu", "ets", values, timestamps, **options)
    assert first.configuration["selected_at"] == start.isoformat()
    assert fit.call_count == 3

    now += timedelta(hours=2)
    fit.reset_mock()
    _, refreshed = manager.get_or_train("service", "cpu", "ets", values, timestamps, **options)
    assert refreshed.configuration["selected_at"] == now.isoformat()
    assert refreshed.training_timestamp == first.training_timestamp
    assert fit.call_count == 2

    now += timedelta(minutes=1)
    fit.reset_mock()
    manager.get_or_train("service", "cpu", "ets", values, timestamps, **options)
    fit.assert_not_called()
    updated = np.r_[values[1:], 11]
    updated_times = timestamps[1:] + [timestamps[-1] + timedelta(minutes=1)]
    model, updated_info = manager.get_or_train(
        "service", "cpu", "ets", updated, updated_times, **options
    )
    assert model.last_timestamp == updated_times[-1]
    assert updated_info.configuration["selected_at"] == refreshed.configuration["selected_at"]
    assert fit.call_count == 1

    fit.reset_mock()
    restarted = ModelManager(repository, tmp_path, retraining_hours=1)
    monkeypatch.setattr(restarted, "_fit", fit)
    _, loaded = restarted.get_or_train("service", "cpu", "ets", updated, updated_times, **options)
    assert loaded.version == updated_info.version
    fit.assert_not_called()

    Path(updated_info.artifact_path).write_bytes(b"damaged")
    _, restored = restarted.get_or_train("service", "cpu", "ets", updated, updated_times, **options)
    fit.assert_called_once()
    assert restored.version == updated_info.version


def test_model_uses_baseline_until_observed_history_supports_selection(repository, tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    times = [start + timedelta(minutes=i) for i in range(40)]
    observed = np.ones(len(times), dtype=bool)
    observed[20] = False
    manager = ModelManager(repository, tmp_path)
    model, info = manager.get_or_train(
        "service",
        "cpu",
        "arima",
        np.arange(40.0),
        times,
        seasonal_period=4,
        confidence=0.95,
        validation_horizon=5,
        observed=observed,
    )
    assert model.name == "seasonal_naive"
    assert info.configuration["selected_at"] is None
    assert info.evaluation == {}


def test_configured_arima_orders_compete_against_both_baselines(repository, tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    times = [start + timedelta(minutes=i) for i in range(90)]
    values = 10 + np.random.default_rng(42).normal(size=len(times)).cumsum()
    metric = MetricConfig(query="test", model="arima", arima_orders=((1, 0, 0), (0, 1, 0)))
    manager = ModelManager(repository, tmp_path)
    model, info = manager.get_or_train(
        "service",
        "cpu",
        metric.model,
        values,
        times,
        seasonal_period=8,
        confidence=0.95,
        validation_horizon=8,
        arima_orders=metric.arima_orders,
    )
    candidates = info.evaluation["candidates"]
    assert set(candidates) == {"seasonal_naive", "ets", "arima(1, 0, 0)", "arima(0, 1, 0)"}
    selected = candidates[info.evaluation["selected_candidate"]]
    assert {"mae", "rmse", "mape_percent", "prediction_interval_coverage"} <= selected.keys()
    assert np.isfinite(model.predict(8)).all()
