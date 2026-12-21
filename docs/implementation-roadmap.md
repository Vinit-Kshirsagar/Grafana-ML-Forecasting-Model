# Implementation Roadmap and Status

## Developer B reliability roadmap

| Phase | Main outcome |
| --- | --- |
| 1 — Data & Pipeline Reliability | Reliable input data |
| 2 — ML & Anomaly Detection | Reliable predictions and anomaly detection |
| 3 — Correlation & System Validation | Reliable incidents and a validated system |

### Phase 1 — Data & Pipeline Reliability

**Unit 1 is implemented.** Prometheus queries use aligned timestamps, duplicate and multi-series responses are validated, and missing windows stay visible. Forecasting eligibility uses the latest observed bucket and contiguous usable history. [Phase 1 implementation specification and validation results](phase-1-metric-pipeline-spec.md)

**Unit 2 is implemented.** Each metric can select its aggregation, and the worker and Grafana use the same request-weighted latency query. [Unit 2 validation results](phase-1-metric-pipeline-spec.md#unit-2--per-metric-aggregation-and-request-duration)

**Phase 1 passed local acceptance.** Units 3 and 4 added bounded Prometheus retries and per-metric quality telemetry. The rebuilt worker produced fresh aligned forecasts and completed three consecutive healthy cycles with all five log services and 45 metric pairs. [Final Phase 1 validation](phase-1-metric-pipeline-spec.md#final-phase-1-validation)

### Phase 2 — ML & Anomaly Detection Reliability

**Entry gate.** Start Phase 2 after all Phase 1 units pass their offline regression and live acceptance tests. Use the verified metric inputs for model training and evaluation. [Phase 1 acceptance criteria and validation results](phase-1-metric-pipeline-spec.md)

- **Forecasting is implemented and locally verified.** Reselection follows the configured cadence, identical training inputs can reuse saved fits, and recorded simulation windows are excluded from model training. Chronological holdouts compare configurable ARIMA orders with ETS and Seasonal Naive. [Forecasting evaluation and deployment evidence](evaluation-results.md#phase-2-forecasting-reliability)
- **Isolation Forest worker reliability is implemented and locally verified.** The log worker reuses models for identical training inputs, observes the forest's warm-up minimum, preserves statistical detection on forest failures, and restores Drain3 without replaying known records. Labelled evaluation will inform threshold, feature, and training changes and the decision on metric-level Isolation Forest. [Worker verification and benchmark status](evaluation-results.md#phase-2-isolation-forest-reliability)
- **Metric Anomaly Detection is implemented and locally verified.** Residuals use magnitude-based scoring, warm-up severity limits, and recent comparable history. Predictive degradation warnings require confirmation from prediction bounds. [Scoring and validation evidence](evaluation-results.md#phase-2-metric-anomaly-reliability)

**Phase 2 passed local acceptance.** The deployed worker produced fresh forecasts, processed logs for all five services, and detected both CPU and memory simulation failures while keeping their windows out of training. The archived TraceBench result still awaits its original input files for reproduction. [Final Phase 2 validation](evaluation-results.md#final-phase-2-validation)

### Phase 3 — Correlation & System Validation

**Incident grouping, Task 1 is implemented.** The 120-second proximity window still governs individual links. The configurable `correlation_max_span_seconds` limits the combined first-to-last event span both when grouping a batch and when attaching a group to an incident. An incident beyond the span keeps its existing status and links. [Grouping validation](evaluation-results.md#phase-3-incident-span-validation)

**Incident grouping, Task 2 is implemented.** Same-service CPU and HTTP duration or active connections and HTTP error rate can correlate with evidence of both increases. Batch grouping and incident attachment use the same rules. [Same-service grouping validation](evaluation-results.md#same-service-metric-grouping)

**Incident grouping, Task 3 is implemented.** Open and investigating incidents can accept eligible evidence. The write rechecks eligibility and commits the incident, affected services, and anomaly links together. A stale or conflicting match leaves its pending anomalies for a later cycle. [Lifecycle and persistence validation](evaluation-results.md#incident-lifecycle-and-persistence)

- **Dependency Correlation.** Bound incident grouping windows, correlate related metrics on the same service, and recalculate probable cause as evidence changes. Verify that independent failures produce separate incidents and operator-controlled status transitions are preserved.
- **System validation.** Run the Docker integration checks and SIM-01 through SIM-05. Verify both detection and root-cause attribution for CPU load, memory pressure, database connection failures, traffic surges, and slow database queries. Measure worker cycle duration against the configured interval under representative load.

Each unit follows the same sequence. Record the baseline, confirm the root cause, agree on the fix, implement it, run regression checks, and validate acceptance before starting dependent work.

## MVP implementation baseline

The PRD's eight phases are represented in this MVP implementation:

1. **Observability foundation:** Compose, Grafana, Loki, Prometheus, Alloy, structured demo telemetry.
2. **Data engineering:** bounded Loki/Prometheus/CSV adapters, normalisation, Drain3, features, metric alignment.
3. **Log detection:** robust statistics, Isolation Forest, persistence, evaluation, evidence.
4. **Forecasting:** seasonal naive, ETS, ARIMA, intervals, chronological validation, residual detection.
5. **Continuous processing:** independent worker, scheduled inference, idempotent persistence, self-metrics.
6. **Correlation:** temporal/dependency/cross-signal grouping and probable-cause heuristics.
7. **Incident intelligence/Grafana:** REST lifecycle, history, five dashboards, failure simulation.
8. **Integration/evaluation:** offline tests, smoke test, synthetic and TraceBench evaluation, documentation.

Operational acceptance must still be established on the target host and labelled workload. In particular, PRD F1/latency targets are not automatically guaranteed by code completion.

Post-MVP candidates remain distributed tracing/Tempo, sequence models, deep-learning forecasting, MLflow, advanced drift detection, LLM summaries constrained to structured evidence, and controlled remediation workflows. These are intentionally not part of the MVP.
