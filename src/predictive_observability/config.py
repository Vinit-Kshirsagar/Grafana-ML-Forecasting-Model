from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

MIN_ISOLATION_FOREST_WINDOWS = 5
DEFAULT_CORRELATION_MAX_SPAN_SECONDS = 180


class ProcessingConfig(BaseModel):
    aggregation_seconds: int = Field(default=60, ge=10)
    history_hours: int = Field(default=24, ge=1)
    forecast_horizon_minutes: int = Field(default=15, ge=1, le=120)
    retraining_hours: int = Field(default=24, ge=1)
    correlation_window_seconds: int = Field(default=120, ge=30)
    correlation_max_span_seconds: int = Field(default=DEFAULT_CORRELATION_MAX_SPAN_SECONDS, gt=0)
    min_metric_samples: int = Field(default=6, ge=3)
    forecast_min_selection_samples: int = Field(default=30, ge=5)
    min_log_windows: int = Field(default=200, ge=3)
    log_contamination: float = Field(default=0.05, gt=0, le=0.25)
    log_anomaly_threshold: float = Field(default=0.68, gt=0, lt=1)
    log_threshold_provenance: dict[str, Any] = Field(default_factory=dict)
    metric_anomaly_threshold: float = Field(default=0.72, gt=0, lt=1)
    metric_threshold_provenance: dict[str, Any] = Field(default_factory=dict)
    prediction_confidence: float = Field(default=0.95, gt=0.5, lt=1)
    seasonal_period_minutes: int = Field(default=60, ge=2)
    loki_max_entries: int = Field(default=10000, ge=100)
    query_step_seconds: int = Field(default=15, ge=5)
    prometheus_timeout_seconds: float = Field(default=0.4, gt=0)
    prometheus_query_budget_seconds: float = Field(default=2.0, gt=0)
    prometheus_max_attempts: int = Field(default=3, ge=1, le=8)
    prometheus_backoff_seconds: float = Field(default=0.05, gt=0)

    @field_validator("min_log_windows")
    @classmethod
    def align_log_warmup(cls, windows: int) -> int:
        # Configurations created with the older minimum of three remain loadable.
        return max(windows, MIN_ISOLATION_FOREST_WINDOWS)


ARIMAOrder = tuple[
    Annotated[int, Field(ge=0, le=5)],
    Annotated[int, Field(ge=0, le=2)],
    Annotated[int, Field(ge=0, le=5)],
]
DEFAULT_ARIMA_ORDERS: tuple[ARIMAOrder, ...] = ((1, 0, 1), (0, 1, 1), (1, 1, 1))


class MetricConfig(BaseModel):
    query: str
    unit: str = ""
    aggregation: Literal[
        "mean", "min", "max", "sum", "count", "last", "p50", "p90", "p95", "p99"
    ] = "mean"
    direction: Literal["high", "low", "both"] = "both"
    degradation_threshold: float | None = None
    model: Literal["seasonal_naive", "ets", "arima"] = "seasonal_naive"
    arima_orders: tuple[ARIMAOrder, ...] = Field(
        default=DEFAULT_ARIMA_ORDERS, min_length=1, max_length=8
    )

    def query_for(self, service: str) -> str:
        return self.query.replace("$service", service)


class ServiceConfig(BaseModel):
    type: str
    environment: str = "local"
    criticality: Literal["low", "medium", "high", "critical"] = "medium"
    dependencies: list[str] = Field(default_factory=list)
    demo_url: str | None = None


class ScenarioConfig(BaseModel):
    name: str
    expected_metrics: list[str]
    expected_logs: list[str]


class PlatformConfig(BaseModel):
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    loki_query: str = '{environment="local"} | json'
    metrics: dict[str, MetricConfig]
    services: dict[str, ServiceConfig]
    scenarios: dict[str, ScenarioConfig]

    def dependency_graph(self) -> dict[str, set[str]]:
        graph = {name: set(config.dependencies) for name, config in self.services.items()}
        for name, config in self.services.items():
            for dependency in config.dependencies:
                graph.setdefault(dependency, set()).add(name)
        return graph


def load_config(path: str | Path) -> PlatformConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = PlatformConfig.model_validate(raw)
    unknown_dependencies = {
        dependency
        for service in config.services.values()
        for dependency in service.dependencies
        if dependency not in config.services
    }
    if unknown_dependencies:
        raise ValueError(f"Unknown service dependencies: {sorted(unknown_dependencies)}")
    return config
