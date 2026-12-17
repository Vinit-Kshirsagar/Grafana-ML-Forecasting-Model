# Testing and Evaluation

## Offline verification

```bash
pytest
ruff check .
python -m compileall -q src tests scripts
python scripts/generate_dashboards.py
docker compose --env-file .env.example config --quiet
```

Tests cover normalisation, invalid/duplicate/out-of-order records, Drain3 snapshots, log features, robust detection, Isolation Forest persistence, metric alignment/interpolation, seasonal naive/ETS/ARIMA, intervals, model validation/artifact persistence, residual direction, predictive warnings, correlation, probable cause, idempotency, API filtering, incident lifecycle, simulations, adapters, configuration, and dashboard validity. External telemetry and Docker are not needed.

## Deployment smoke test

```bash
docker compose --env-file .env up --build -d
python scripts/smoke_test.py --timeout 240
# After allowing for ML warm-up:
python scripts/smoke_test.py --require-ml --timeout 600
```

The smoke test checks API/Grafana readiness, database health, all primary list endpoints, and Prometheus exposition without injecting failures or deleting state. `--require-ml` additionally waits for model/forecast rows and verifies Loki's service/environment labels.

For an automated controlled detection check after warm-up, run `python scripts/validate_detection.py`. It injects SIM-03 on payment-service, waits up to ten minutes for a correlated incident, and validates evidence, anomalies, and recommendations. CLI arguments support other scenarios/services/timeouts.

## Controlled end-to-end procedure

1. Run the stack for at least six complete aggregation windows and confirm model/forecast rows exist.
2. Record `GET /api/v1/anomalies` and incident counts.
3. Inject SIM-05 on `database` and SIM-03 on `payment-service` within two minutes.
4. Confirm raw records in Loki, affected Prometheus metrics, residual/forecast rows, and evidence-bearing log/metric anomalies.
5. Confirm a correlated incident contains both anomaly IDs, topology evidence, probable-cause ranking, and recommendations.
6. Transition `open → investigating → resolved → closed`; verify history and rejection of invalid transitions.
7. Repeat the worker iteration and confirm deduplication does not create uncontrolled events.
8. Restart `ml-worker`; confirm persisted model/incident history and resumed processing.
9. Stop/restart the ML worker while telemetry continues; collection should be unaffected.
10. Temporarily stop and restore Loki or Prometheus; confirm isolated errors and subsequent worker recovery.

For reproducible metrics, use simulation start/end and ground-truth labels in `simulation_runs`. Compare static thresholds, independent anomaly detection, and the combined correlated system. Detection latency is measured from telemetry becoming queryable to anomaly `created_at`, not from the user injection request alone.

## Research reports

Generated reports are ignored by Git except `reports/.gitkeep`; preserve them as release/evaluation artifacts when needed. See `docs/ml-research.md` for commands and interpretation. No fixed F1 target should be reported as passed without inspecting the generated report and its dataset limitations.
