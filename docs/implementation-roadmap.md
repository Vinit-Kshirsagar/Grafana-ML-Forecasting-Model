# Implementation Roadmap and Status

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
