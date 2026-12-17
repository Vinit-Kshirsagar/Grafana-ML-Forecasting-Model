from datetime import UTC, datetime, timedelta

from predictive_observability.config import load_config
from predictive_observability.domain import MetricPoint
from predictive_observability.pipeline import IntelligencePipeline
from predictive_observability.settings import Settings


class FakePrometheus:
    def query_metrics(self, query, service, metric, unit, start, end, step):
        points = []
        current = start
        index = 0
        while current <= end:
            points.append(
                MetricPoint(
                    timestamp=current,
                    service=service,
                    metric=metric,
                    value=40 + (index % 5),
                    unit=unit,
                )
            )
            current += timedelta(seconds=step)
            index += 1
        return points


def test_metric_pipeline_generates_forecasts_residuals_and_model_metadata(repository, tmp_path):
    config = load_config("config/services.yaml")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'worker.db'}",
        model_dir=tmp_path / "models",
        state_dir=tmp_path / "state",
    )
    pipeline = IntelligencePipeline(settings, config, repository)
    pipeline.prometheus = FakePrometheus()
    end = datetime(2026, 1, 1, 0, 30, tzinfo=UTC)
    events = pipeline._run_one_metric("payment-service", "cpu_usage_percent", end)
    assert events == []
    forecasts, total = repository.list_forecasts(
        service="payment-service", metric="cpu_usage_percent"
    )
    assert total == 15
    assert len(forecasts) == 15
    assert repository.get_model("forecast:payment-service:cpu_usage_percent") is not None
    residuals = repository.recent_residuals(
        "payment-service", "cpu_usage_percent", end + timedelta(minutes=1)
    )
    assert len(residuals) == 1
    assert residuals[0].residual == residuals[0].actual - residuals[0].predicted
    assert residuals[0].timestamp == end - timedelta(minutes=1)


def test_metric_pipeline_excludes_partial_minute(repository, tmp_path):
    config = load_config("config/services.yaml")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'partial.db'}",
        model_dir=tmp_path / "models",
        state_dir=tmp_path / "state",
    )
    pipeline = IntelligencePipeline(settings, config, repository)
    pipeline.prometheus = FakePrometheus()
    end = datetime(2026, 1, 1, 0, 30, 45, tzinfo=UTC)
    pipeline._run_one_metric("payment-service", "cpu_usage_percent", end)
    residuals = repository.recent_residuals("payment-service", "cpu_usage_percent", end)
    assert residuals[-1].timestamp == datetime(2026, 1, 1, 0, 29, tzinfo=UTC)


def test_forecast_horizon_uses_duration_not_step_count(repository, tmp_path):
    config = load_config("config/services.yaml")
    config.processing.aggregation_seconds = 30
    config.processing.forecast_horizon_minutes = 1
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'horizon.db'}",
        model_dir=tmp_path / "models",
        state_dir=tmp_path / "state",
    )
    pipeline = IntelligencePipeline(settings, config, repository)
    pipeline.prometheus = FakePrometheus()
    pipeline._run_one_metric(
        "payment-service", "cpu_usage_percent", datetime(2026, 1, 1, 0, 30, tzinfo=UTC)
    )
    _, total = repository.list_forecasts(service="payment-service", metric="cpu_usage_percent")
    assert total == 2
