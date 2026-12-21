"""Opt-in integration checks against the Prometheus instance in Docker Compose."""

import os
from datetime import timedelta

import pytest

from predictive_observability.config import load_config
from predictive_observability.domain import utc_now
from predictive_observability.pipeline import IntelligencePipeline
from predictive_observability.settings import Settings

pytestmark = pytest.mark.integration

SERVICE = "payment-service"
METRIC = "cpu_usage_percent"
MINUTE = timedelta(minutes=1)


@pytest.fixture
def live_pipeline(repository, tmp_path):
    url = os.getenv("PHASE1_PROMETHEUS_URL")
    if not url:
        pytest.skip("Set PHASE1_PROMETHEUS_URL to the running Compose Prometheus endpoint")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
    config = load_config("config/services.yaml")
    config.services = {SERVICE: config.services[SERVICE]}
    config.metrics = {METRIC: config.metrics[METRIC]}
    settings = Settings(
        prometheus_url=url, model_dir=tmp_path / "models", state_dir=tmp_path / "state"
    )
    pipeline = IntelligencePipeline(settings, config, repository)
    with pipeline.prometheus.client, pipeline.loki.client:
        yield pipeline


def test_live_prometheus_preserves_complete_buckets_and_recovers_after_a_gap(
    live_pipeline, repository
):
    boundary = utc_now().replace(second=0, microsecond=0)
    latest_buckets = [boundary - (11 - index) * MINUTE for index in range(11)]
    baseline = live_pipeline._load_metric_history(SERVICE, METRIC, boundary).tail(11)
    assert baseline["timestamp"].tolist() == latest_buckets
    assert (baseline["value"].notna() & ~baseline["imputed"]).all(), (
        "The demo service must have 11 completed buckets of CPU coverage"
    )

    gap_start, gap_end = latest_buckets[1], latest_buckets[5]
    metric_config = live_pipeline.config.metrics[METRIC]
    metric_config.query += (
        f" and on() (vector(time()) < {int(gap_start.timestamp())}"
        f" or vector(time()) >= {int(gap_end.timestamp())})"
    )
    masked = live_pipeline._load_metric_history(SERVICE, METRIC, boundary).tail(11)
    assert masked["timestamp"].tolist() == latest_buckets
    assert masked.iloc[1:5]["value"].isna().all()
    assert not masked.iloc[1:5]["imputed"].any()
    assert (masked.iloc[5:]["value"].notna() & ~masked.iloc[5:]["imputed"]).all()

    assert live_pipeline.run_metric_pipeline(boundary)["series"] == 1

    forecasts, count = repository.list_forecasts(service=SERVICE, metric=METRIC)
    assert count == 15
    assert forecasts[0]["timestamp"] == boundary
    residuals = repository.recent_residuals(SERVICE, METRIC, boundary)
    assert residuals[0].timestamp == latest_buckets[-1]
    assert residuals[0].actual == pytest.approx(baseline.iloc[-1]["value"])


def test_live_prometheus_rejects_multiple_series_without_blocking_healthy_metric(
    live_pipeline, repository, caplog
):
    boundary = utc_now().replace(second=0, microsecond=0)
    collision = "multi_series_cpu"
    live_pipeline.config.metrics = {
        collision: live_pipeline.config.metrics[METRIC].model_copy(
            update={"query": 'demo_cpu_usage_percent{service=~"api-gateway|payment-service"}'}
        ),
        **live_pipeline.config.metrics,
    }

    assert live_pipeline.run_metric_pipeline(boundary)["series"] == 1

    assert "Prometheus returned 2 series" in caplog.text
    assert repository.get_model(f"forecast:{SERVICE}:{collision}") is None
    assert repository.list_forecasts(service=SERVICE, metric=collision)[1] == 0
    assert not repository.recent_residuals(SERVICE, collision, boundary)
    forecasts, count = repository.list_forecasts(service=SERVICE, metric=METRIC)
    assert count == 15
    assert forecasts[0]["timestamp"] == boundary


def test_live_request_duration_keeps_latest_request_weighted_estimate(live_pipeline):
    metric = "http_response_duration_seconds"
    config = load_config("config/services.yaml").metrics[metric]
    live_pipeline.config.metrics = {metric: config}
    boundary = utc_now().replace(second=0, microsecond=0)
    step = timedelta(seconds=15)
    start, end = boundary - MINUTE, boundary - step

    def rates(component):
        expr = (
            f"sum by (service) (rate(demo_http_request_duration_seconds_{component}"
            f'{{service="{SERVICE}"}}[1m]))'
        )
        return live_pipeline.prometheus.query_metrics(
            expr, SERVICE, metric, "seconds", start, end, 15
        )

    totals = {point.timestamp: point.value for point in rates("sum")}
    active = [point for point in rates("count") if point.value > 0 and point.timestamp in totals]
    assert active, "Allow the checkout load generator to produce at least one request"
    latest = active[-1]
    history = live_pipeline._load_metric_history(SERVICE, metric, boundary)
    assert history.iloc[-1].timestamp == start
    assert history.iloc[-1].value == pytest.approx(totals[latest.timestamp] / latest.value)
    assert not history.iloc[-1].imputed
