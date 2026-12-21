from contextlib import ExitStack
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from prometheus_client import REGISTRY

from predictive_observability.adapters import PrometheusAdapter
from predictive_observability.config import MetricConfig, ProcessingConfig, load_config
from predictive_observability.domain import ForecastPoint, LogRecord, MetricPoint
from predictive_observability.log_anomaly import IsolationForestLogDetector, LogTemplateExtractor
from predictive_observability.pipeline import IntelligencePipeline
from predictive_observability.settings import Settings

SERVICE = "payment-service"
METRIC = "cpu_usage_percent"
MODEL_KEY = f"forecast:{SERVICE}:{METRIC}"
BOUNDARY = datetime(2026, 1, 2, 12, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


class FakePrometheus:
    def query_metrics(self, query, service, metric, unit, start, end, step):
        return [
            MetricPoint(
                timestamp=start + timedelta(seconds=step * index),
                service=service,
                metric=metric,
                value=40 + (index % 5),
                unit=unit,
            )
            for index in range((end - start) // timedelta(seconds=step) + 1)
        ]


@pytest.fixture
def pipeline(repository, tmp_path):
    config = load_config("config/services.yaml")
    config.services = {SERVICE: config.services[SERVICE]}
    config.metrics = {METRIC: config.metrics[METRIC]}
    # Legacy log fixtures predate the 200-window production default.
    config.processing.min_log_windows = 6
    settings = Settings(model_dir=tmp_path / "models", state_dir=tmp_path / "state")
    pipeline = IntelligencePipeline(settings, config, repository)
    pipeline.prometheus = FakePrometheus()  # ty: ignore[invalid-assignment]
    return pipeline


@pytest.fixture
def prometheus_transport(pipeline, monkeypatch):
    with ExitStack() as clients:

        def install(handler):
            adapter = PrometheusAdapter("http://prometheus:9090")
            adapter.client.close()
            adapter.client = clients.enter_context(
                httpx.Client(transport=httpx.MockTransport(handler))
            )
            monkeypatch.setattr(pipeline, "prometheus", adapter)

        yield install


def matrix_response(*series):
    return httpx.Response(
        200, json={"status": "success", "data": {"resultType": "matrix", "result": list(series)}}
    )


def test_metric_pipeline_generates_forecasts_residuals_and_model_metadata(pipeline, repository):
    result = pipeline.run_metric_pipeline(BOUNDARY)

    assert result == {"series": 1, "anomalies": 0}
    forecasts, total = repository.list_forecasts(service=SERVICE, metric=METRIC)
    assert total == 15
    assert forecasts[0]["timestamp"] == BOUNDARY
    assert repository.get_model(MODEL_KEY) is not None
    residuals = repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert len(residuals) == 1
    assert residuals[0].residual == residuals[0].actual - residuals[0].predicted
    assert residuals[0].timestamp == BOUNDARY - MINUTE


def test_forecast_horizon_uses_duration_not_step_count(pipeline, repository):
    pipeline.config.processing.aggregation_seconds = 30
    pipeline.config.processing.forecast_horizon_minutes = 1

    pipeline.run_metric_pipeline(BOUNDARY)

    _, total = repository.list_forecasts(service=SERVICE, metric=METRIC)
    assert total == 2


def test_metric_pipeline_uses_the_configured_aggregation_for_the_actual(pipeline, repository):
    pipeline.config.metrics[METRIC].aggregation = "max"
    pipeline.run_metric_pipeline(BOUNDARY)
    residuals = repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert residuals[0].actual == 44


@pytest.mark.parametrize(
    "end",
    [
        BOUNDARY,
        BOUNDARY + timedelta(seconds=37),
        BOUNDARY.astimezone(timezone(timedelta(hours=5, minutes=30))),
        BOUNDARY.replace(tzinfo=None),
    ],
)
def test_metric_pipeline_requests_only_completed_utc_windows(pipeline, prometheus_transport, end):
    def handler(request):
        assert request.url.path == "/api/v1/query_range"
        assert request.url.params["query"] == pipeline.config.metrics[METRIC].query_for(SERVICE)
        assert request.url.params["start"] == str(int((BOUNDARY - timedelta(days=1)).timestamp()))
        assert request.url.params["end"] == str(int((BOUNDARY - timedelta(seconds=15)).timestamp()))
        assert request.url.params["step"] == "15s"
        return matrix_response()

    prometheus_transport(handler)
    assert pipeline.run_metric_pipeline(end)["series"] == 1


def test_completed_step_boundary_does_not_drop_valid_history(pipeline, prometheus_transport):
    pipeline.config.processing.history_hours = 1
    observed_start = int((BOUNDARY - timedelta(hours=1)).timestamp())
    observed_end = int(BOUNDARY.timestamp()) - 15
    evaluation_grid = range(observed_start, observed_end + 1, 15)

    def handler(request):
        assert int(request.url.params["start"]) == observed_start
        assert int(request.url.params["end"]) == observed_end
        return matrix_response(
            {
                "metric": {"service": SERVICE},
                "values": [[timestamp, "40"] for timestamp in evaluation_grid],
            }
        )

    prometheus_transport(handler)

    history = pipeline._load_metric_history(SERVICE, METRIC, BOUNDARY + timedelta(seconds=37))

    assert len(history[history["value"].notna()]) == 60
    assert history.iloc[-1].timestamp.to_pydatetime() == BOUNDARY - MINUTE
    assert not history.iloc[-1].imputed


def test_query_step_that_does_not_divide_bucket_keeps_overlapping_evaluations(
    pipeline, prometheus_transport
):
    pipeline.config.processing.aggregation_seconds = 30
    pipeline.config.processing.query_step_seconds = 11
    evaluation_ranges = []

    def handler(request):
        assert request.url.params["step"] == "11s"
        start, end = (int(request.url.params[key]) for key in ("start", "end"))
        evaluation_ranges.append(range(start, end + 1, 11))
        return matrix_response()

    prometheus_transport(handler)
    for end in (BOUNDARY, BOUNDARY + timedelta(seconds=30)):
        assert pipeline.run_metric_pipeline(end)["series"] == 1

    for end, evaluations in zip(
        (BOUNDARY, BOUNDARY + timedelta(seconds=30)), evaluation_ranges, strict=True
    ):
        boundary = int(end.timestamp())
        assert boundary - 86400 <= evaluations[0] < boundary - 86400 + 11
        assert boundary - 11 <= evaluations[-1] < boundary
        assert evaluations[0] % 11 == 0
    first, second = evaluation_ranges
    assert [t for t in first if t >= second[0]] == [t for t in second if t <= first[-1]]


def test_worker_skips_query_when_history_contains_no_complete_buckets(pipeline, monkeypatch):
    pipeline.config.processing.history_hours = 1
    pipeline.config.processing.aggregation_seconds = 7200
    query = Mock(side_effect=AssertionError("No complete bucket to query"))
    monkeypatch.setattr(pipeline.prometheus, "query_metrics", query)

    assert pipeline.run_metric_pipeline(BOUNDARY) == {"series": 1, "anomalies": 0}
    query.assert_not_called()


@pytest.mark.parametrize("failure", ["collision", "http-503", "timeout"])
def test_metric_query_failure_leaves_other_metric_running(
    pipeline, repository, prometheus_transport, failure
):
    neighbor = "memory_usage_percent"
    pipeline.config.metrics[neighbor] = MetricConfig(query="healthy_metric")
    key = {"pipeline": f"metrics:{SERVICE}:{METRIC}"}
    get_failure_count = REGISTRY.get_sample_value
    before = get_failure_count("ml_inference_failures_total", key) or 0

    def handler(request):
        params = request.url.params
        last = int(params["end"])
        values = [[timestamp, "40"] for timestamp in range(last - 7 * 60, last + 1, 60)]
        healthy_series = {"metric": {"instance": "demo"}, "values": values}
        if params["query"] == "healthy_metric":
            return matrix_response(healthy_series)
        if failure == "timeout":
            raise httpx.ReadTimeout("sample timeout", request=request)
        if failure == "http-503":
            return httpx.Response(503)
        return matrix_response(healthy_series, {"metric": {"instance": "other"}, "values": values})

    prometheus_transport(handler)
    assert pipeline.run_metric_pipeline(BOUNDARY)["series"] == 1

    assert get_failure_count("ml_inference_failures_total", key) == before + 1
    labels = {"service": SERVICE, "metric": METRIC}
    assert REGISTRY.get_sample_value("ml_metric_inference_eligible", labels) == 0
    assert repository.get_model(MODEL_KEY) is None
    assert repository.list_forecasts(service=SERVICE, metric=METRIC)[1] == 0
    assert not repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert repository.list_forecasts(service=SERVICE, metric=neighbor)[1] == 15


def test_missing_latest_bucket_leaves_stored_results_untouched(
    pipeline, repository, monkeypatch, caplog
):
    pipeline.run_metric_pipeline(BOUNDARY - MINUTE)
    forecasts_before = repository.list_forecasts(service=SERVICE, metric=METRIC)
    residuals_before = repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    model_before = repository.get_model(MODEL_KEY)
    assert any(point["timestamp"] == BOUNDARY - MINUTE for point in forecasts_before[0])
    assert residuals_before and model_before is not None
    original_query = pipeline.prometheus.query_metrics

    def omit_latest(*args):
        return [point for point in original_query(*args) if point.timestamp < BOUNDARY - MINUTE]

    monkeypatch.setattr(pipeline.prometheus, "query_metrics", omit_latest)
    lookup = Mock(wraps=repository.find_forecast)
    monkeypatch.setattr(repository, "find_forecast", lookup)

    with caplog.at_level("INFO"):
        assert pipeline.run_metric_pipeline(BOUNDARY)["anomalies"] == 0

    assert "latest_bucket_unobserved observed=1439 imputed=0 missing=1" in caplog.text
    assert (
        REGISTRY.get_sample_value(
            "ml_input_data_points", {"pipeline": "metrics", "service": SERVICE, "metric": METRIC}
        )
        == 1439
    )
    assert (
        REGISTRY.get_sample_value(
            "ml_metric_buckets", {"service": SERVICE, "metric": METRIC, "state": "missing"}
        )
        == 1
    )
    lookup.assert_not_called()
    assert repository.list_forecasts(service=SERVICE, metric=METRIC) == forecasts_before
    assert repository.recent_residuals(SERVICE, METRIC, BOUNDARY) == residuals_before
    assert repository.get_model(MODEL_KEY) == model_before


@pytest.mark.parametrize("older_offsets", [[], [-14, -13]], ids=["sparse", "post-gap"])
def test_inference_requires_six_observed_buckets_in_contiguous_suffix(
    pipeline, repository, monkeypatch, caplog, older_offsets
):
    pipeline.config.metrics[METRIC].model = "seasonal_naive"
    offsets = older_offsets + [-8, -6, -5, -4, -3, -2]

    def query(query, service, metric, unit, start, end, step):
        timestamps = [BOUNDARY + offset * MINUTE for offset in offsets]
        return [
            MetricPoint(timestamp=timestamp, value=40, service=service, metric=metric, unit=unit)
            for timestamp in timestamps
            if start <= timestamp <= end
        ]

    monkeypatch.setattr(pipeline.prometheus, "query_metrics", query)
    backtest = Mock(wraps=pipeline._backtest_latest)
    train = Mock(wraps=pipeline.model_manager.get_or_train)
    monkeypatch.setattr(pipeline, "_backtest_latest", backtest)
    monkeypatch.setattr(pipeline.model_manager, "get_or_train", train)

    with caplog.at_level("INFO"):
        pipeline.run_metric_pipeline(BOUNDARY - 2 * MINUTE)
    observed_count = len(older_offsets) + 5
    assert f"observed={observed_count} imputed=1 missing={1440 - observed_count - 1}" in caplog.text
    assert "insufficient_contiguous_history" in caplog.text
    backtest.assert_not_called()
    train.assert_not_called()
    assert not repository.recent_residuals(SERVICE, METRIC, BOUNDARY)

    pipeline.run_metric_pipeline(BOUNDARY - MINUTE)

    expected = [BOUNDARY + offset * MINUTE for offset in range(-8, -1)]
    for call in (backtest, train):
        call.assert_called_once()
        values, timestamps = call.call_args.args[-2:]
        assert timestamps == expected
        np.testing.assert_array_equal(values, [40] * len(expected))
    residuals = repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert residuals[0].timestamp == BOUNDARY - 2 * MINUTE
    forecasts, total = repository.list_forecasts(service=SERVICE, metric=METRIC)
    assert total == 15
    assert forecasts[0]["timestamp"] == BOUNDARY - MINUTE


def test_inference_needs_enough_rows_for_training_and_validation(pipeline, repository, monkeypatch):
    pipeline.config.processing.min_metric_samples = 3
    original_query = pipeline.prometheus.query_metrics

    def four_buckets(*args):
        first_bucket = BOUNDARY - 4 * MINUTE
        return [point for point in original_query(*args) if point.timestamp >= first_bucket]

    monkeypatch.setattr(pipeline.prometheus, "query_metrics", four_buckets)

    assert pipeline.run_metric_pipeline(BOUNDARY) == {"series": 1, "anomalies": 0}
    assert not repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert repository.get_model(MODEL_KEY) is None


def test_many_prometheus_timeouts_leave_time_for_last_healthy_metric(
    pipeline, repository, monkeypatch
):
    config = load_config("config/services.yaml")
    pipeline = IntelligencePipeline(pipeline.settings, config, repository)
    pipeline.prometheus.client.close()
    elapsed = 0.0
    attempts = 0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    def handler(request):
        nonlocal attempts
        attempts += 1
        healthy = config.metrics["db_query_duration_seconds"].query_for("database")
        if request.url.params["query"] == healthy:
            last = int(request.url.params["end"])
            values = [[ts, "1"] for ts in range(last - 7 * 60, last + 1, 60)]
            return matrix_response({"metric": {}, "values": values})
        advance(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("unavailable", request=request)

    monkeypatch.setattr("predictive_observability.adapters.monotonic", lambda: elapsed)
    monkeypatch.setattr("predictive_observability.adapters.sleep", advance)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pipeline.prometheus.client = client
        assert pipeline.run_metric_pipeline(BOUNDARY)["series"] == 1

    assert 45 < attempts <= 44 * config.processing.prometheus_max_attempts + 1
    assert elapsed <= pipeline.settings.processing_interval_seconds / 2
    assert repository.list_forecasts(service="database", metric="db_query_duration_seconds")[1]


def test_log_and_metric_availability_are_independent(pipeline, monkeypatch):
    pipeline.config.metrics["another_metric"] = MetricConfig(query="empty")
    original_query = pipeline.prometheus.query_metrics
    monkeypatch.setattr(pipeline.loki, "query_logs", lambda *_: [])
    monkeypatch.setattr(
        pipeline.prometheus,
        "query_metrics",
        lambda query, *args: [] if query == "empty" else original_query(query, *args),
    )
    pipeline.run_log_pipeline(BOUNDARY)
    pipeline.run_metric_pipeline(BOUNDARY)

    def available(source, metric):
        return REGISTRY.get_sample_value(
            "ml_input_data_points", {"pipeline": source, "service": SERVICE, "metric": metric}
        )

    assert available("logs", "windows") == 0
    assert available("metrics", METRIC) == 1440
    assert available("metrics", "another_metric") == 0


def test_confirmed_simulation_is_excluded_from_fitting_and_preserved_as_actual(
    pipeline, repository, monkeypatch
):
    pipeline.config.metrics[METRIC].model = "seasonal_naive"
    repository.create_simulation(
        "SIM-01",
        "cpu_spike",
        SERVICE,
        BOUNDARY - 2 * MINUTE + timedelta(seconds=5),
        BOUNDARY,
        [METRIC],
        [],
    )
    repository.create_simulation(
        "SIM-02",
        "memory_spike",
        SERVICE,
        BOUNDARY - 10 * MINUTE,
        BOUNDARY,
        ["memory_usage_percent"],
        [],
    )
    original_query = pipeline.prometheus.query_metrics

    def inject(*args):
        return [
            point.model_copy(
                update={"value": 95 if BOUNDARY - 2 * MINUTE <= point.timestamp < BOUNDARY else 40}
            )
            for point in original_query(*args)
        ]

    monkeypatch.setattr(pipeline.prometheus, "query_metrics", inject)
    fitted = Mock(wraps=pipeline.model_manager.get_or_train)
    monkeypatch.setattr(pipeline.model_manager, "get_or_train", fitted)

    pipeline.run_metric_pipeline(BOUNDARY)

    _, _, _, values, timestamps = fitted.call_args.args
    assert timestamps[-1] == BOUNDARY - 3 * MINUTE
    assert len(values) == 1438 and np.all(values == 40)
    residuals = repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert residuals[0].actual == 95
    assert residuals[0].predicted == 40
    assert residuals[0].is_anomaly
    forecasts, count = repository.list_forecasts(service=SERVICE, metric=METRIC)
    assert count == 13 and forecasts[0]["timestamp"] == BOUNDARY
    assert forecasts[-1]["timestamp"] == BOUNDARY + 12 * MINUTE

    pipeline.run_metric_pipeline(BOUNDARY + 6 * MINUTE)

    _, _, _, recovered_values, recovered_timestamps = fitted.call_args.args
    assert recovered_timestamps == [BOUNDARY + index * MINUTE for index in range(6)]
    assert np.all(recovered_values == 40)


def test_metric_worker_records_a_tiny_breach_without_alerting(pipeline, repository, monkeypatch):
    latest = BOUNDARY - MINUTE
    repository.save_forecasts(
        [
            ForecastPoint(
                timestamp=latest,
                generated_at=latest - MINUTE,
                service=SERVICE,
                metric=METRIC,
                predicted=50,
                lower_bound=40,
                upper_bound=60,
                horizon_minutes=15,
                model_name="seasonal_naive",
                model_version="seasonal_naive-test",
            )
        ]
    )
    original_query = pipeline.prometheus.query_metrics

    def slightly_over(*args):
        return [
            point.model_copy(update={"value": 60.001}) if point.timestamp >= latest else point
            for point in original_query(*args)
        ]

    monkeypatch.setattr(pipeline.prometheus, "query_metrics", slightly_over)

    assert pipeline.run_metric_pipeline(BOUNDARY)["anomalies"] == 0
    residuals = repository.recent_residuals(SERVICE, METRIC, BOUNDARY)
    assert residuals[0].actual == pytest.approx(60.001)
    assert residuals[0].score < pipeline.config.processing.metric_anomaly_threshold
    assert not residuals[0].is_anomaly


def _log_records(history_windows=6):
    first = BOUNDARY - (history_windows + 1) * MINUTE
    return [
        LogRecord(
            timestamp=first + window * MINUTE + timedelta(seconds=second),
            service=SERVICE,
            level="ERROR" if window == history_windows else "INFO",
            message="Database failed" if window == history_windows else "Request completed",
            raw_message="Database failed" if window == history_windows else "Request completed",
        )
        for window in range(history_windows + 1)
        for second in range(20 if window == history_windows else 3)
    ]


def test_log_worker_reuses_identical_model_and_restores_templates_after_restart(
    pipeline, repository, monkeypatch
):
    records = _log_records()
    first_time = records[0].timestamp

    def read_history(start, end):
        return [record for record in records if start <= record.timestamp <= end]

    fit = IsolationForestLogDetector.fit
    calls = []

    def count_fit(detector, history):
        calls.append(history)
        return fit(detector, history)

    monkeypatch.setattr(IsolationForestLogDetector, "fit", count_fit)
    monkeypatch.setattr(pipeline.loki, "query_logs", read_history)
    assert pipeline.run_log_pipeline(BOUNDARY)["successful_services"] == 1
    model_key = f"logs:{SERVICE}:isolation_forest"
    first = repository.get_model(model_key)
    assert first is not None and len(calls) == 1

    restarted = IntelligencePipeline(pipeline.settings, pipeline.config, repository)
    monkeypatch.setattr(restarted.loki, "query_logs", read_history)
    assert restarted.run_log_pipeline(BOUNDARY)["successful_services"] == 1
    assert repository.get_model(model_key) == first and len(calls) == 1

    checkpoint = pipeline.settings.state_dir / "drain3" / f"{SERVICE}.json"
    restored = LogTemplateExtractor.for_rolling_history(checkpoint)
    assert sum(cluster.size for cluster in restored.miner.drain.clusters) == len(records)
    # A late unseen record at an already processed timestamp must still be mined once.
    records.append(
        records[0].model_copy(update={"timestamp": first_time, "request_id": "late-arrival"})
    )
    assert restarted.run_log_pipeline(BOUNDARY)["successful_services"] == 1
    restored = LogTemplateExtractor.for_rolling_history(checkpoint)
    assert sum(cluster.size for cluster in restored.miner.drain.clusters) == len(records)
    assert len(calls) == 2


def test_log_worker_waits_for_five_historical_windows_with_legacy_configuration(
    pipeline, repository, monkeypatch
):
    pipeline.config.processing = ProcessingConfig(min_log_windows=3)
    monkeypatch.setattr(pipeline.loki, "query_logs", lambda *_: _log_records(history_windows=4))
    monkeypatch.setattr(
        IsolationForestLogDetector, "fit", Mock(side_effect=AssertionError("still warming up"))
    )

    assert pipeline.config.processing.min_log_windows == 5
    assert pipeline.run_log_pipeline(BOUNDARY)["successful_services"] == 1
    IsolationForestLogDetector.fit.assert_not_called()  # ty: ignore[missing-attribute]
    assert repository.get_model(f"logs:{SERVICE}:isolation_forest") is None


def test_log_worker_defaults_to_200_historical_windows(pipeline, repository, monkeypatch):
    pipeline.config.processing = ProcessingConfig()
    monkeypatch.setattr(pipeline.loki, "query_logs", lambda *_: _log_records(history_windows=199))
    monkeypatch.setattr(
        IsolationForestLogDetector, "fit", Mock(side_effect=AssertionError("still warming up"))
    )

    assert pipeline.config.processing.min_log_windows == 200
    assert pipeline.run_log_pipeline(BOUNDARY)["successful_services"] == 1
    IsolationForestLogDetector.fit.assert_not_called()  # ty: ignore[missing-attribute]
    assert repository.get_model(f"logs:{SERVICE}:isolation_forest") is None


def test_log_worker_refits_a_damaged_artifact_and_keeps_its_training_identity(
    pipeline, repository, monkeypatch
):
    monkeypatch.setattr(pipeline.loki, "query_logs", lambda *_: _log_records())
    pipeline.run_log_pipeline(BOUNDARY)
    key = f"logs:{SERVICE}:isolation_forest"
    prior = repository.get_model(key)
    artifact = pipeline.settings.model_dir / "logs" / SERVICE / f"{prior.version}.joblib"
    artifact.write_bytes(b"invalid artifact")

    assert pipeline.run_log_pipeline(BOUNDARY)["successful_services"] == 1
    rebuilt = repository.get_model(key)
    assert rebuilt.version == prior.version
    assert rebuilt.training_timestamp > prior.training_timestamp
    assert IsolationForestLogDetector.load(artifact).version == rebuilt.version


@pytest.mark.parametrize("method", ["fit", "score", "save"])
def test_log_worker_preserves_statistics_and_metric_processing_when_forest_fails(
    pipeline, repository, monkeypatch, method
):
    monkeypatch.setattr(pipeline.loki, "query_logs", lambda *_: _log_records())
    monkeypatch.setattr(
        IsolationForestLogDetector, method, Mock(side_effect=OSError(f"failed {method}"))
    )
    monkeypatch.setattr("predictive_observability.pipeline.utc_now", lambda: BOUNDARY)
    failure_labels = {"pipeline": f"logs:{SERVICE}:isolation_forest"}
    metric_name = "ml_inference_failures_total"
    before = REGISTRY.get_sample_value(metric_name, failure_labels) or 0

    summary = pipeline.run_once()

    assert summary["logs"]["successful_services"] == 1
    assert summary["logs"]["anomalies"] == 1
    assert summary["metrics"]["series"] == 1
    log_anomalies, _ = repository.list_anomalies(source="logs")
    assert log_anomalies[0].detector == "robust_template_frequency_detector"
    assert repository.get_model(f"logs:{SERVICE}:isolation_forest") is None
    assert REGISTRY.get_sample_value(metric_name, failure_labels) == before + 1
