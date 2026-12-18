# System Architecture

## Runtime flow

1. `api-gateway` and `payment-service` are FastAPI applications backed by PostgreSQL. A load generator sends a repeating checkout cycle to the gateway, which forwards requests to payment with request/trace IDs. Each service records its own writes in `gateway_requests` or `payment_checkouts`. `auth-service`, `background-worker`, and `database` remain telemetry simulators. All five emit structured JSON logs and Prometheus metrics.
2. Gateway/payment support all ten failure scenarios. Database connection failures use a deliberately unreachable PostgreSQL connection, and slow-query scenarios execute `SELECT pg_sleep(...)` before the checkout write. The other compatibility scenarios publish explicit injected-failure telemetry and never silently modify production infrastructure.
3. Bounded failure switches can be stopped through the intelligence API or each demo service. Stop requests also close the corresponding ground-truth run; expired switches clear automatically. `db_query_duration_seconds` is available to the metric forecasting pipeline alongside the original metric set.
4. Alloy tails the shared log files, parses timestamps, adds labels/structured metadata, retries Loki writes, and retains positions in a persistent volume. Original JSON lines and route metadata remain intact.
5. Prometheus scrapes the demo services every five seconds and the API/worker for self-observability.
6. The independent ML worker retrieves bounded historical windows. SQLite is supported for offline development; Compose uses PostgreSQL.
7. Drain3 extracts templates. One-minute log windows contain count, severity, template, rarity, entropy, and variation features. Robust median/MAD and Isolation Forest detectors produce separate evidence-backed events.
8. Metric observations are deduplicated, aligned, aggregated, and short internal gaps interpolated. Seasonal naive, ETS, and ARIMA implementations expose a common fit/predict interface with prediction intervals. A requested model is promoted only if held-out chronological RMSE is no worse than seasonal naive.
9. Actual observations are compared with prior forecasts (or a one-step backtest during warm-up). Residuals are persisted. Interval violations and robust residual scoring drive current anomalies; threshold crossings in future forecasts create a distinct predictive-warning category.
10. Temporal, direct-dependency, and cross-signal relationships group anomalies. Incidents preserve every source event, probable-cause ranking, deterministic recommendations, and lifecycle history.
11. FastAPI serves filtered/paginated results. Grafana uses Prometheus for operational ML metrics, Loki for raw logs, and PostgreSQL for historical forecast/incident tables.

## Separation and failure isolation

Telemetry collection never calls an ML model. API request handling is separate from continuous inference. Log, metric, and correlation failures are caught independently; individual service/metric failures do not stop other series. Backend errors are retried by subsequent worker iterations. Named volumes preserve incidents, model artifacts, Drain3 snapshots, and worker status.

## Idempotency and watermarks

- Anomalies use a SHA-256 key over source, detector, service, type, and complete window end.
- Forecasts use service, metric, and target timestamp; newer generations replace the same target while retaining the generating model version.
- Residuals use service, metric, and observation timestamp, so replays update rather than duplicate them.
- The worker records its last summary in `worker_state`; log detection uses only complete aggregation windows.
- Correlation considers recent unassigned events and compatible open incidents. Low isolated events can remain ungrouped.

## Model management

`ModelManager` performs chronological train/validation evaluation when a series is first seen and at the configured retraining interval. Each fit version is deterministically derived from the selected algorithm, training end, and training-data hash, so replaying identical data retains its identity while a new fit receives a new version. Versioned artifacts are replaced atomically and the five most recent artifacts per model are retained; database metadata points to the active version. Metadata records requested algorithm, selected algorithm, selection time, dataset interval, validation metrics, promotion rule, and artifact path. Isolation Forest uses the same deterministic fit-version strategy with fixed feature schemas and p01/p99 training-score normalisation.

## Topology and causality

Dependencies are configured in `config/services.yaml`: gateway → payment/auth → database. Correlation treats dependency edges as undirected for grouping. Probable-cause ranking combines event timing, dependent-service reach, and signal diversity. This is an explainable heuristic—not proof of causation and not a calibrated confidence probability.

## Self-observability

Prometheus metrics include processing duration/failures, last successful inference, input observations, processed records, forecast values/bounds, anomaly scores/counts, worker state, and open incidents. Grafana also queries model metadata and validation results.
