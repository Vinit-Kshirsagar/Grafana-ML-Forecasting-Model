# Database Schema

SQLAlchemy creates the MVP schema at API/worker startup (`storage.Base.metadata.create_all`). Compose uses PostgreSQL 16; offline tests/development may use SQLite. JSON columns store bounded evidence/configuration lists.

| Table | Key | Purpose |
|---|---|---|
| `anomalies` | `event_id`; unique `dedup_key` | Common anomaly format, evidence, model version, optional incident link |
| `forecasts` | `forecast_key` | Target/generated times, values, bounds, horizon, model identity |
| `residuals` | `residual_key` | Actual/predicted/residual, interval, score, direction, anomaly flag |
| `incidents` | `incident_id` | Lifecycle, affected services, anomaly IDs, cause heuristic, evidence/recommendations |
| `incident_services` | `(incident_id, service)` | Exact, portable incident-service filtering before pagination |
| `incident_status_history` | auto ID | From/to status, timestamp, operator note |
| `model_records` | `model_key` | Algorithm/version, dataset, configuration, validation, artifact path, active flag |
| `worker_state` | `key` | Last pipeline summary and heartbeat |
| `simulation_runs` | `simulation_id` | Failure injection interval, expected signals, ground-truth label |
| `gateway_requests` | auto ID | Gateway checkout request ID, route, upstream status, UTC timestamp |
| `payment_checkouts` | auto ID | Payment checkout request ID, route, amount, UTC timestamp |

The gateway and payment services create their own checkout tables independently of the intelligence schema. Real checkout writes remain separate from anomaly and incident records. PostgreSQL connection-failure scenarios intentionally connect to an unreachable local endpoint; they do not shut down the shared database.

Indexes support service/source/severity/status/time/model filtering. All timestamps are UTC. Forecasts and residuals are merged using deterministic hashes; anomalies are inserted only when their deduplication key is absent. Source anomaly rows remain intact when grouped into incidents.

For production evolution, introduce versioned migrations (for example Alembic) before making destructive or incompatible schema changes. The current local MVP deliberately avoids a separate migration service.
