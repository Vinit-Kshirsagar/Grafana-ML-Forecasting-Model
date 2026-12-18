# Deployment Guide

## Requirements

- Docker Engine/Desktop with Compose v2.
- Approximately 4 GB available memory for the local stack; actual use depends on telemetry retention and model selection.
- Linux/macOS are the PRD targets. Docker Desktop on Windows is supported for development. Host-level CPU/memory metrics are intentionally simulated rather than collected from the host.

## Start

```bash
cp .env.example .env
# Edit .env: replace both change-me-local-only passwords.
docker compose --env-file .env up --build -d
docker compose ps
python scripts/smoke_test.py
```

Open Grafana at `http://localhost:3000`, using the configured admin credentials. API documentation is at `http://localhost:8000/docs`. Prometheus is at `http://localhost:9090`. Host ports bind to `127.0.0.1`; PostgreSQL and Alloy have no host port.

The gateway is available at `http://localhost:8081`; try a real checkout with `curl -X POST http://localhost:8081/api/checkout -H 'Content-Type: application/json' -d '{"amount_cents":2500}'`. The gateway forwards it to payment, and each service records a row in its own PostgreSQL checkout table. For parallel test deployments, override `GRAFANA_PORT`, `INTELLIGENCE_API_PORT`, `GATEWAY_PORT`, `PROMETHEUS_PORT`, and `LOKI_PORT` rather than changing internal service URLs.

Wait for at least six complete one-minute metric/log windows before expecting ML events. Forecasts and model records can be checked directly:

```bash
curl 'http://localhost:8000/api/v1/models'
curl 'http://localhost:8000/api/v1/forecasts?service=payment-service&metric=cpu_usage_percent'
```

## Failure scenarios

| ID | Scenario name | Suggested service |
|---|---|---|
| SIM-01 | CPU-intensive workload | payment-service |
| SIM-02 | Memory spike | payment-service |
| SIM-03 | Database connection failures | database or payment-service |
| SIM-04 | Traffic surge | api-gateway |
| SIM-05 | Slow database queries | database |
| SIM-06 | Authentication failures | auth-service |
| SIM-07 | Service downtime | payment-service |
| SIM-08 | Network degradation | api-gateway |
| SIM-09 | Disk growth | database |
| SIM-10 | Worker backlog | background-worker |

```bash
curl -X POST http://localhost:8000/api/v1/simulations \
  -H 'Content-Type: application/json' \
  -d '{"scenario_id":"SIM-05","service":"database","duration_seconds":300}'
curl http://localhost:8000/api/v1/simulations
curl 'http://localhost:8000/api/v1/incidents?status=open'
```

For a correlated demonstration, inject slow queries on `database`, then database connection failures on `payment-service` within the two-minute correlation window.

## Configuration

`config/services.yaml` controls topology, criticality, PromQL, model per metric, aggregation/history/horizon, confidence, thresholds, contamination, retraining, correlation window, and scenarios. `.env` controls credentials, URLs, directories, log level, worker interval, and checkout load/failure settings. Do not commit `.env`.

Stop an active failure and close its ground-truth run with `curl -X DELETE 'http://localhost:8000/api/v1/simulations/active?scenario_id=SIM-03&service=payment-service'`. Gateway/payment accept all ten scenarios; real PostgreSQL connection failures and `pg_sleep` slow queries are used for SIM-03/SIM-05, while other switches publish explicit injected-failure telemetry.

The worker needs enough observations for the selected model. ARIMA is available but is not the default for local resource reasons. Any fit/promotion failure falls back to seasonal naive where possible and is visible in worker logs/model evaluation.

## Persistent state and shutdown

```bash
docker compose down              # retains all named volumes
docker compose up -d             # incidents/models remain
docker compose down -v           # permanently deletes all local state
```

Volumes: PostgreSQL, Loki, Prometheus, Grafana, Alloy positions, shared demo logs, model artifacts, and ML state.

## Troubleshooting

- **No Loki logs:** inspect `docker compose logs alloy`; verify demo files exist and `/ready` on Loki. Alloy preserves original JSON and labels `service`, `level`, `event`, and `environment`.
- **No forecasts:** check Prometheus targets, worker logs, and `ml_input_data_points`; six aligned observations are required.
- **No incidents:** isolated informational/low/medium events may intentionally remain individual anomalies. High/critical or correlated qualifying events create incidents.
- **Postgres authentication errors:** recreate the database volume after changing initial credentials, or update the existing role consistently. Never delete a volume with needed history.
- **Stale dashboards:** Grafana provisioning reloads every ten seconds. Validate JSON with `python scripts/generate_dashboards.py` and `pytest tests/test_configuration.py`.
- **Backend temporarily unavailable:** restore Loki/Prometheus/PostgreSQL; subsequent worker iterations retry. Collection and ML remain independent.
