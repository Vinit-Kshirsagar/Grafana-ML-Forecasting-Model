# Predictive Observability & Incident Intelligence

A local-first, ML-powered Grafana platform for structured log anomaly detection, metric forecasting, residual anomaly detection, predictive degradation warnings, dependency-aware incident correlation, and incident investigation.

## Architecture

Grafana Alloy collects JSON logs into Loki. Prometheus scrapes five synthetic application services plus the intelligence API and ML worker. The independent Python worker retrieves bounded telemetry windows, extracts Drain3 templates and log features, runs robust statistical and Isolation Forest detection, trains/validates forecasting models, compares actuals with forecasts, and correlates evidence into PostgreSQL incidents. FastAPI exposes the results; provisioned Grafana dashboards combine Prometheus, Loki, and PostgreSQL.

## Quick start

Prerequisites: Docker with Compose v2. Linux and macOS are the deployment targets; the stack also runs under Docker Desktop on Windows.

```bash
cp .env.example .env
# Change the local passwords in .env before starting.
docker compose --env-file .env up --build -d
```

- Grafana: http://localhost:3000
- Intelligence API and OpenAPI docs: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Loki readiness: http://localhost:3100/ready

All host bindings use localhost. Persistent volumes retain telemetry, incidents, model artifacts, and worker state. Models need approximately 6 completed one-minute windows for initial inference; the default seasonal period is 60 minutes, so forecasts become more useful as history accumulates.

## Inject a failure

```bash
curl -X POST http://localhost:8000/api/v1/simulations \
  -H 'Content-Type: application/json' \
  -d '{"scenario_id":"SIM-03","service":"payment-service","duration_seconds":300}'
```

The request activates `database_connection_failures`, records expected telemetry and a ground-truth label, and returns its end time. Watch **Log Anomalies**, **Metric Forecasting**, and **Incident Intelligence** in Grafana. Detection is asynchronous and normally appears after the affected complete aggregation window.

Scenarios `SIM-01` through `SIM-10` cover CPU, memory, database connections, traffic, slow queries, authentication, downtime, network, disk, and worker backlog. List runs at `GET /api/v1/simulations`.

## Main API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API, database, and last worker status |
| GET | `/api/v1/anomalies` | Filtered/paginated anomaly events |
| GET | `/api/v1/anomalies/{id}` | Evidence for one anomaly |
| GET/PATCH | `/api/v1/incidents[/{id}]` | Incident list/details and lifecycle updates |
| GET | `/api/v1/forecasts` | Predictions and intervals |
| GET | `/api/v1/models` | Active model versions, configuration, and validation |
| GET/POST | `/api/v1/simulations` | Ground-truth failure runs |
| GET | `/metrics` | Prometheus-compatible API metrics |

Incident lifecycle: `open → investigating → resolved → closed`; invalid transitions return HTTP 409.

## Local development

Python 3.11 or 3.12 is supported. All packages must be installed in an isolated environment.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pytest
ruff check .
```

For local API development, use `DATABASE_URL=sqlite:///./state/intelligence.db` and `SERVICE_CONFIG=config/services.yaml`. Loki and Prometheus URLs default to localhost. The API can start without those telemetry backends; the continuous worker requires them.

```bash
uvicorn predictive_observability.asgi:app --reload
python -m predictive_observability.worker
```

## Reproducible evaluation

```bash
# Synthetic forecasting, detection, and correlation comparison
python -m predictive_observability.evaluation --output reports/synthetic-evaluation.json

# Existing TraceBench preprocessed files; limits keep local evaluation bounded
python scripts/evaluate_tracebench.py \
  --normal data/preprocessed/normal_trace.csv \
  --failure data/preprocessed/failure_trace.csv \
  --max-rows 3000 --output reports/tracebench-evaluation.json
```

Evaluation uses held-out data and chronological splits for time series. Scores and incident confidence are heuristic/non-probabilistic unless a report explicitly demonstrates calibration. The 5 GB local `data/` directory is intentionally not committed; see `docs/datasets.md` for dataset management and `docs/ml-research.md` for methods and limitations.

## Operations

```bash
docker compose ps
docker compose logs -f ml-worker intelligence-api alloy
docker compose down                 # preserve volumes
docker compose down -v              # destructive: removes all demo state
```

Keep Grafana read/write credentials and PostgreSQL credentials out of source control. The included defaults are explicitly local-only. No autonomous remediation, cloud ML dependency, Kubernetes, or LLM-generated findings are included in the MVP.

More detail: `docs/architecture.md`, `docs/deployment.md`, `docs/api.md`, `docs/ml-research.md`, `docs/testing.md`, and `docs/evaluation-results.md`. The supplied PRD is at `docs/prd.md`.
