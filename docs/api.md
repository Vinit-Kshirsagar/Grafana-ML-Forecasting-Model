# Intelligence API

Interactive OpenAPI documentation and schemas are available at `/docs` and `/openapi.json`.

## Conventions

- Base URL: `http://localhost:8000`.
- Timestamps are RFC 3339 UTC in stored/generated data. Query `start`/`end` parameters accept ISO datetimes.
- List endpoints use `limit` and `offset` and return `{items,total,limit,offset}` (models/simulations omit pagination metadata where noted).
- Unknown resources return 404. Invalid lifecycle transitions return 409. Validation errors return 422.

## Anomalies

```text
GET /api/v1/anomalies?service=payment-service&source=logs&severity=high&limit=50&offset=0
GET /api/v1/anomalies/{event_id}
```

Filters: service, source (`logs`/`metrics`), severity, start, end. Every event includes its detector, complete window, score, model version where applicable, and supporting telemetry.

## Incidents

```text
GET /api/v1/incidents?status=open&service=payment-service
GET /api/v1/incidents/{incident_id}
PATCH /api/v1/incidents/{incident_id}
Content-Type: application/json

{"status":"investigating","note":"Reviewing database connection evidence"}
```

Detail responses include associated anomalies and all status transitions. Allowed transitions:

- open → investigating or resolved
- investigating → open or resolved
- resolved → closed or investigating
- closed → no further transition

## Forecasts and models

```text
GET /api/v1/forecasts?service=payment-service&metric=cpu_usage_percent&limit=100
GET /api/v1/models?active_only=true
```

Forecast rows include generated/target timestamps, predicted value, bounds, horizon, model name/version. Model metadata includes configuration, dataset range, chronological validation, and artifact location. Artifact paths are internal deployment paths, not download endpoints.

## Simulation ground truth

```text
POST /api/v1/simulations
{"scenario_id":"SIM-03","service":"payment-service","duration_seconds":300}
GET /api/v1/simulations
DELETE /api/v1/simulations/active?scenario_id=SIM-03&service=payment-service
```

The API calls the internal demo service and stores scenario ID/name, affected service, start/end, injected condition, expected metrics/logs, and a ground-truth incident label. Stop requests clear the demo failure switch and mark the latest matching running record as `stopped`; expired runs are reported as `completed`. All ten scenarios remain available on the PostgreSQL-backed gateway and payment service. These endpoints exist only for the local demonstration environment.

## Health and metrics

- `GET /health`: API version, database health, latest worker summary.
- `GET /metrics`: Prometheus exposition, including `ml_open_incidents` and process metrics.
- ML worker (internal port 8001): `/health`, `/metrics` with inference duration, failures, data availability, forecasts, anomaly scores, and last success.
