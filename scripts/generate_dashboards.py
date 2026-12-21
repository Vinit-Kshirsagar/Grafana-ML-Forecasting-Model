"""Generate the five provisioned Grafana dashboards without external dependencies."""

import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "config" / "grafana" / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
DB = {"type": "postgres", "uid": "intelligence-db"}


def target(
    expr: str, datasource: dict, legend: str = "", sql: bool = False, table: bool = False
) -> dict:
    if sql:
        return {
            "datasource": datasource,
            "rawSql": expr,
            "format": "table" if table else "time_series",
            "refId": "A",
        }
    result = {"datasource": datasource, "expr": expr, "refId": "A"}
    if legend:
        result["legendFormat"] = legend
    return result


def panel(
    panel_id: int,
    title: str,
    kind: str,
    x: int,
    y: int,
    w: int,
    h: int,
    targets: list[dict],
    datasource: dict,
    unit: str = "short",
) -> dict:
    return {
        "id": panel_id,
        "title": title,
        "type": kind,
        "datasource": datasource,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {
            "defaults": {"unit": unit, "custom": {}},
            "overrides": [],
        },
        "options": {},
    }


def variable(name: str, datasource: dict, query: str) -> dict:
    return {
        "name": name,
        "label": name.capitalize(),
        "type": "query",
        "datasource": datasource,
        "query": query,
        "refresh": 2,
        "includeAll": True,
        "multi": True,
        "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
        "options": [],
    }


def dashboard(
    uid: str, title: str, panels: list[dict], variables: list[dict] | None = None
) -> dict:
    return {
        "annotations": {"list": []},
        "editable": True,
        "graphTooltip": 1,
        "links": [
            {
                "title": "Intelligence API",
                "type": "link",
                "url": "http://localhost:8000/docs",
                "targetBlank": True,
            }
        ],
        "panels": panels,
        "refresh": "30s",
        "schemaVersion": 39,
        "tags": ["predictive-observability", "ml"],
        "templating": {"list": variables or []},
        "time": {"from": "now-6h", "to": "now"},
        "timezone": "utc",
        "title": title,
        "uid": uid,
        "version": 1,
    }


def build() -> dict[str, dict]:
    service_prom = variable("service", PROM, "label_values(demo_cpu_usage_percent, service)")
    service_loki = variable("service", LOKI, "label_values(service)")
    service_db = variable("service", DB, "SELECT DISTINCT service FROM forecasts ORDER BY 1")
    metric_db = variable("metric", DB, "SELECT DISTINCT metric FROM forecasts ORDER BY 1")
    for db_variable in (service_db, metric_db):
        db_variable["includeAll"] = False
        db_variable["multi"] = False
        db_variable["current"] = {}

    overview = dashboard(
        "ml-system-overview",
        "01 - System Overview",
        [
            panel(
                1,
                "Monitored services",
                "stat",
                0,
                0,
                4,
                5,
                [target("sum(demo_service_up)", PROM)],
                PROM,
            ),
            panel(
                2,
                "Open incidents",
                "stat",
                4,
                0,
                4,
                5,
                [
                    target(
                        "SELECT count(*) AS open_incidents FROM incidents WHERE status IN ('open','investigating')",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                3,
                "Active anomalies (latest scrape)",
                "stat",
                8,
                0,
                4,
                5,
                [target("count(ml_anomaly_score > 0)", PROM)],
                PROM,
            ),
            panel(
                4,
                "Last successful ML inference",
                "stat",
                12,
                0,
                6,
                5,
                [target("time() - max(ml_last_success_timestamp_seconds)", PROM)],
                PROM,
                "s",
            ),
            panel(
                5,
                "API availability",
                "stat",
                18,
                0,
                6,
                5,
                [target("up{job='intelligence-api'}", PROM)],
                PROM,
            ),
            panel(
                6,
                "CPU utilisation",
                "timeseries",
                0,
                5,
                12,
                8,
                [target("demo_cpu_usage_percent{service=~'$service'}", PROM, "{{service}}")],
                PROM,
                "percent",
            ),
            panel(
                7,
                "Memory utilisation",
                "timeseries",
                12,
                5,
                12,
                8,
                [target("demo_memory_usage_percent{service=~'$service'}", PROM, "{{service}}")],
                PROM,
                "percent",
            ),
            panel(
                8,
                "HTTP error rate",
                "timeseries",
                0,
                13,
                8,
                8,
                [target("demo_http_error_rate_percent{service=~'$service'}", PROM, "{{service}}")],
                PROM,
                "percent",
            ),
            panel(
                9,
                "Request rate",
                "timeseries",
                8,
                13,
                8,
                8,
                [target("demo_http_requests_per_second{service=~'$service'}", PROM, "{{service}}")],
                PROM,
                "reqps",
            ),
            panel(
                10,
                "Mean request duration (1m)",
                "timeseries",
                16,
                13,
                8,
                8,
                [
                    target(
                        "sum by (service) (rate(demo_http_request_duration_seconds_sum"
                        '{service=~"$service"}[1m])) / (sum by (service) '
                        "(rate(demo_http_request_duration_seconds_count"
                        '{service=~"$service"}[1m])) > 0)',
                        PROM,
                        "{{service}}",
                    )
                ],
                PROM,
                "s",
            ),
            panel(
                11,
                "Latest anomaly scores",
                "timeseries",
                0,
                21,
                24,
                8,
                [
                    target(
                        "ml_anomaly_score{service=~'$service'}",
                        PROM,
                        "{{service}} {{anomaly_type}}",
                    )
                ],
                PROM,
            ),
        ],
        [service_prom],
    )

    logs = dashboard(
        "ml-log-anomalies",
        "02 - Log Anomalies",
        [
            panel(
                1,
                "Log volume",
                "timeseries",
                0,
                0,
                12,
                8,
                [
                    target(
                        "sum by (service) (count_over_time({service=~'$service'}[$__interval]))",
                        LOKI,
                        "{{service}}",
                    )
                ],
                LOKI,
                "logs",
            ),
            panel(
                2,
                "Errors and warnings",
                "timeseries",
                12,
                0,
                12,
                8,
                [
                    target(
                        "sum by (level) (count_over_time({service=~'$service',level=~'ERROR|CRITICAL|WARNING'}[$__interval]))",
                        LOKI,
                        "{{level}}",
                    )
                ],
                LOKI,
                "logs",
            ),
            panel(
                3,
                "ML log anomaly score",
                "timeseries",
                0,
                8,
                12,
                8,
                [
                    target(
                        "ml_anomaly_score{source='logs',service=~'$service'}",
                        PROM,
                        "{{service}} {{anomaly_type}}",
                    )
                ],
                PROM,
            ),
            panel(
                4,
                "Recent log anomalies",
                "table",
                12,
                8,
                12,
                8,
                [
                    target(
                        "SELECT timestamp, service, anomaly_type, severity, score, detector, event_id FROM anomalies WHERE source='logs' AND $__timeFilter(timestamp) ORDER BY timestamp DESC LIMIT 100",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                5,
                "Relevant raw log records",
                "logs",
                0,
                16,
                24,
                10,
                [target("{service=~'$service'} | json", LOKI)],
                LOKI,
            ),
        ],
        [service_loki],
    )

    forecast_sql = """WITH ranked AS (
  SELECT f.*, ROW_NUMBER() OVER (PARTITION BY f.service, f.metric, f.timestamp ORDER BY f.generated_at DESC) AS rn
  FROM forecasts f
  WHERE f.service = ${service:sqlstring} AND f.metric = ${metric:sqlstring} AND $__timeFilter(f.timestamp)
)
SELECT r.timestamp AS time, r.predicted, r.lower_bound, r.upper_bound, a.actual
FROM ranked r
LEFT JOIN residuals a ON a.service = r.service AND a.metric = r.metric AND a.timestamp = r.timestamp
WHERE r.rn = 1 ORDER BY r.timestamp"""
    forecasts = dashboard(
        "ml-metric-forecasting",
        "03 - Metric Forecasting",
        [
            panel(
                1,
                "Forecast, prediction interval and actual",
                "timeseries",
                0,
                0,
                24,
                10,
                [target(forecast_sql, DB, sql=True)],
                DB,
            ),
            panel(
                2,
                "Forecast residual",
                "timeseries",
                0,
                10,
                12,
                8,
                [
                    target(
                        "SELECT timestamp AS time, residual FROM residuals WHERE service = ${service:sqlstring} AND metric = ${metric:sqlstring} AND $__timeFilter(timestamp) ORDER BY timestamp",
                        DB,
                        sql=True,
                    )
                ],
                DB,
            ),
            panel(
                3,
                "Residual anomaly score",
                "timeseries",
                12,
                10,
                12,
                8,
                [
                    target(
                        "SELECT timestamp AS time, score FROM residuals WHERE service = ${service:sqlstring} AND metric = ${metric:sqlstring} AND $__timeFilter(timestamp) ORDER BY timestamp",
                        DB,
                        sql=True,
                    )
                ],
                DB,
            ),
            panel(
                4,
                "Predictive degradation warnings",
                "table",
                0,
                18,
                12,
                8,
                [
                    target(
                        "SELECT timestamp, service, anomaly_type, severity, score, evidence FROM anomalies WHERE anomaly_type LIKE 'predictive_%' AND $__timeFilter(timestamp) ORDER BY timestamp DESC LIMIT 50",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                5,
                "Current forecast deviations",
                "table",
                12,
                18,
                12,
                8,
                [
                    target(
                        "SELECT timestamp, service, anomaly_type, severity, score, model_version FROM anomalies WHERE anomaly_type LIKE '%forecast_deviation' AND $__timeFilter(timestamp) ORDER BY timestamp DESC LIMIT 50",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
        ],
        [service_db, metric_db],
    )

    incidents = dashboard(
        "ml-incident-intelligence",
        "04 - Incident Intelligence",
        [
            panel(
                1,
                "Open incidents",
                "stat",
                0,
                0,
                6,
                5,
                [
                    target(
                        "SELECT count(*) FROM incidents WHERE status IN ('open','investigating')",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                2,
                "Critical incidents",
                "stat",
                6,
                0,
                6,
                5,
                [
                    target(
                        "SELECT count(*) FROM incidents WHERE severity='critical'",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                3,
                "Correlated anomalies",
                "stat",
                12,
                0,
                6,
                5,
                [
                    target(
                        "SELECT count(*) FROM anomalies WHERE incident_id IS NOT NULL",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                4,
                "Mean detection latency",
                "stat",
                18,
                0,
                6,
                5,
                [
                    target(
                        "SELECT COALESCE(EXTRACT(EPOCH FROM avg(created_at - window_end)), 0) AS seconds FROM anomalies",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
                "s",
            ),
            panel(
                5,
                "Incident timeline",
                "timeseries",
                0,
                5,
                24,
                8,
                [
                    target(
                        "SELECT first_seen AS time, count(*) AS incidents FROM incidents WHERE $__timeFilter(first_seen) GROUP BY first_seen ORDER BY first_seen",
                        DB,
                        sql=True,
                    )
                ],
                DB,
            ),
            panel(
                6,
                "Incident investigation",
                "table",
                0,
                13,
                24,
                10,
                [
                    target(
                        "SELECT incident_id, title, severity, status, first_seen, last_seen, affected_services, probable_cause, confidence, recommendations FROM incidents ORDER BY last_seen DESC LIMIT 100",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                7,
                "Severity distribution",
                "table",
                0,
                23,
                8,
                7,
                [
                    target(
                        "SELECT severity, status, count(*) AS incidents FROM incidents GROUP BY severity, status ORDER BY severity",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                8,
                "Probable contributing causes",
                "table",
                8,
                23,
                8,
                7,
                [
                    target(
                        "SELECT probable_cause, count(*) AS incidents, max(confidence) AS heuristic_confidence FROM incidents GROUP BY probable_cause ORDER BY incidents DESC",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                9,
                "Recent status changes",
                "table",
                16,
                23,
                8,
                7,
                [
                    target(
                        "SELECT incident_id, from_status, to_status, timestamp, note FROM incident_status_history ORDER BY timestamp DESC LIMIT 50",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
        ],
    )

    models = dashboard(
        "ml-model-health",
        "05 - Model Health",
        [
            panel(
                1,
                "ML worker running",
                "stat",
                0,
                0,
                6,
                5,
                [target("ml_worker_running", PROM)],
                PROM,
            ),
            panel(
                2,
                "Mean inference duration (5m)",
                "timeseries",
                6,
                0,
                9,
                5,
                [
                    target(
                        "sum by (pipeline) (rate(ml_inference_duration_seconds_sum[5m])) / sum by (pipeline) (rate(ml_inference_duration_seconds_count[5m]))",
                        PROM,
                        "{{pipeline}}",
                    )
                ],
                PROM,
                "s",
            ),
            panel(
                3,
                "Inference failures",
                "timeseries",
                15,
                0,
                9,
                5,
                [
                    target(
                        "sum by (pipeline) (increase(ml_inference_failures_total[15m]))",
                        PROM,
                        "{{pipeline}}",
                    )
                ],
                PROM,
            ),
            panel(
                4,
                "Last successful inference",
                "timeseries",
                0,
                5,
                12,
                7,
                [target("ml_last_success_timestamp_seconds", PROM, "{{pipeline}}")],
                PROM,
                "dateTimeAsIso",
            ),
            panel(
                5,
                "Input observations",
                "timeseries",
                12,
                5,
                12,
                7,
                [target("ml_input_data_points", PROM, "{{pipeline}} {{service}} {{metric}}")],
                PROM,
            ),
            panel(
                6,
                "Active model versions and validation",
                "table",
                0,
                12,
                24,
                10,
                [
                    target(
                        "SELECT name, algorithm, version, service, metric, training_timestamp, training_dataset, configuration, evaluation, active FROM model_records ORDER BY name",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                7,
                "Forecast coverage summary",
                "table",
                0,
                22,
                24,
                8,
                [
                    target(
                        "SELECT service, metric, algorithm, version, evaluation FROM model_records WHERE model_key LIKE 'forecast:%' ORDER BY service, metric",
                        DB,
                        sql=True,
                        table=True,
                    )
                ],
                DB,
            ),
            panel(
                8,
                "Metric buckets by state",
                "timeseries",
                0,
                30,
                12,
                8,
                [target("ml_metric_buckets", PROM, "{{service}} {{metric}} {{state}}")],
                PROM,
            ),
            panel(
                9,
                "Prometheus sample issues",
                "timeseries",
                12,
                30,
                12,
                8,
                [
                    target(
                        "increase(ml_metric_sample_issues_total[15m])",
                        PROM,
                        "{{service}} {{metric}} {{reason}}",
                    )
                ],
                PROM,
            ),
            panel(
                10,
                "Metric inference eligibility",
                "timeseries",
                0,
                38,
                12,
                8,
                [target("ml_metric_inference_eligible", PROM, "{{service}} {{metric}}")],
                PROM,
            ),
            panel(
                11,
                "Metric inference skips",
                "timeseries",
                12,
                38,
                12,
                8,
                [
                    target(
                        "increase(ml_metric_inference_skips_total[15m])",
                        PROM,
                        "{{service}} {{metric}} {{reason}}",
                    )
                ],
                PROM,
            ),
        ],
    )
    return {
        "system-overview.json": overview,
        "log-anomalies.json": logs,
        "metric-forecasting.json": forecasts,
        "incident-intelligence.json": incidents,
        "model-health.json": models,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, content in build().items():
        (OUTPUT / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {OUTPUT / filename}")


if __name__ == "__main__":
    main()
