# Testing and Evaluation

## Offline verification

```bash
pytest
ruff check .
python -m compileall -q src tests scripts
ty check src tests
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

## Claim protocol

A performance number may be presented as a supported claim only when the following evidence is present. Otherwise it must be labelled **provisional** and must not be described as meeting a production target.

1. **Two datasets and two label units.** TraceBench task-level and BGL 100-line window-level reports are generated independently. Each report records its label rule and unit. A committed 22-scenario compact subset under `data/tracebench-subset/` makes the TraceBench protocol runnable on a clean clone; the full-data report is explicitly distinguished from subset smoke metrics.
2. **No label leakage.** TraceBench labels come only from `AN_`/`COM_` and `NM_` collection names. BGL labels come only from the supplied `Label` field. Message content and error-description share are features/diagnostics, never the class label. The split regression test checks every train/validation/test hash-set intersection, not merely that a small fixture is rejected.
3. **Separated fitting, calibration, and testing.** TraceBench keeps identical normal vectors in one hash-group split, uses one failure family for threshold calibration, and excludes that family from final testing. BGL uses chronological train/calibration/test blocks. Test data never updates Drain3 or selects a threshold.
4. **Chronological evidence.** BGL uses a chronological 40/20/40 split and forecasting uses rolling-origin backtests. TraceBench has no chronological task timestamps, so its split is explicitly non-chronological.
5. **Five seeds and variability.** Five family assignments/model seeds are reported as mean and standard deviation, with individual runs retained. Five BGL model seeds share one train-only template preparation pass.
6. **Complete metric set.** Every headline table includes average precision, F1, recall at 1% and 5% FPR, class prior, natural-prior and sampled-prior results, and the cheap baselines in the same protocol.
7. **Reproducibility fields.** Reports include source hashes, seeds, row caps, family assignments, split sizes, threshold rule/value, model settings, timestamp, and limitations. Claim artifacts are committed under `docs/reports/`.
8. **Live-system evidence.** For metric detection and incident-grouping claims, run controlled live-stack scenarios with ground-truth records and report per-scenario recall, top-1 accuracy, duplicate rate, and latency. The current ten-scenario benchmark is an offline replay and does not satisfy this live requirement.

The historical F1 0.8061 TraceBench result fails this protocol and has been withdrawn. The current dataset and correlation results are provisional; they do not establish the PRD's log F1, metric F1, or incident-grouping targets.

## Research reports

Committed reports live under `docs/reports/`; ordinary generated files under `reports/` remain ignored. See `docs/ml-research.md` for commands and interpretation. No fixed F1 target should be reported as passed without inspecting the generated report and its dataset limitations.
