from typing import Any

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

PIPELINE_DURATION = Histogram(
    "ml_inference_duration_seconds", "ML pipeline execution duration", ["pipeline"]
)
PIPELINE_FAILURES = Counter("ml_inference_failures_total", "ML inference failures", ["pipeline"])
LAST_SUCCESS = Gauge(
    "ml_last_success_timestamp_seconds", "Last successful inference timestamp", ["pipeline"]
)
PROCESSED = Counter(
    "ml_telemetry_records_processed_total",
    "Records processed by the ML worker",
    ["pipeline", "service"],
)
ANOMALIES = Counter(
    "ml_anomalies_total", "Persisted anomaly events", ["source", "service", "severity"]
)
ANOMALY_SCORE = Gauge(
    "ml_anomaly_score",
    "Latest non-probabilistic anomaly score",
    ["service", "source", "anomaly_type"],
)
FORECAST_VALUE = Gauge("ml_forecast_value", "Latest one-step forecast value", ["service", "metric"])
FORECAST_BOUND = Gauge(
    "ml_forecast_bound", "Latest one-step prediction interval", ["service", "metric", "bound"]
)
DATA_AVAILABILITY = Gauge(
    "ml_input_data_points",
    "Finite metric buckets or log windows from the latest successful input read",
    ["pipeline", "service", "metric"],
)
METRIC_SAMPLE_ISSUES = Counter(
    "ml_metric_sample_issues_total",
    "Sample issues encountered in Prometheus responses, including overlapping queries",
    ["service", "metric", "reason"],
)
METRIC_BUCKETS = Gauge(
    "ml_metric_buckets",
    "Metric buckets by state in the latest queried history",
    ["service", "metric", "state"],
)
METRIC_INFERENCE_ELIGIBLE = Gauge(
    "ml_metric_inference_eligible",
    "Whether the latest metric input qualified for inference",
    ["service", "metric"],
)
METRIC_INFERENCE_SKIPS = Counter(
    "ml_metric_inference_skips_total",
    "Metric inference skips by reason",
    ["service", "metric", "reason"],
)
OPEN_INCIDENTS = Gauge("ml_open_incidents", "Current open and investigating incidents")
WORKER_RUNNING = Gauge("ml_worker_running", "Whether the ML worker loop is running")


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def create_worker_app(repository: Any) -> FastAPI:
    app = FastAPI(title="ML worker health", docs_url=None, redoc_url=None)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "healthy" if repository.database.healthy() else "unhealthy",
            "database": repository.database.healthy(),
            "worker": repository.get_state("worker"),
        }

    @app.get("/metrics")
    def metrics() -> Response:
        counts = repository.counts()
        OPEN_INCIDENTS.set(counts["open_incidents"])
        return metrics_response()

    return app
