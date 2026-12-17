# Product Requirements Document (PRD)
# Predictive Observability & Incident Intelligence Platform

**Document Version:** 1.0  
**Status:** Initial Specification  
**Project Type:** Software Engineering + Applied Machine Learning  
**Deployment Model:** Self-hosted / Local Deployment  
**Target Platform:** Linux and macOS through Docker Compose  
**Primary Language:** Python  
**Visualization Platform:** Grafana OSS

---

# 1. Executive Summary

## 1.1 Product Overview

The Predictive Observability & Incident Intelligence Platform is a locally deployable, machine-learning-powered observability system designed to monitor application behaviour, detect abnormal system activity, forecast potential service degradation, correlate related failures, and provide actionable incident intelligence through Grafana.

Traditional observability platforms primarily rely on manually configured thresholds, dashboards, and individual alert rules. Although these mechanisms are useful, they often struggle to identify unusual patterns that do not exceed predefined thresholds, anticipate degradation, or establish relationships between seemingly independent failures.

This project aims to address these limitations by introducing an independent machine-learning intelligence layer on top of an established observability stack.

The platform will collect application logs and infrastructure metrics, process them through specialised machine-learning pipelines, identify abnormal behaviour, and correlate related anomalies into incidents.

It will provide operators with a consolidated view of system health, historical behaviour, predicted trends, detected anomalies, and probable contributing causes.

The platform will use Grafana as its primary visualisation and investigation interface while maintaining an independent Python-based intelligence engine.

## 1.2 Product Vision

To develop an intelligent, self-hosted observability platform that moves system monitoring beyond reactive threshold-based alerting towards predictive, context-aware, and evidence-backed incident detection.

## 1.3 Product Mission

Provide developers and system operators with the ability to:

- Understand normal application and infrastructure behaviour.
- Identify abnormal patterns in application logs.
- Forecast expected infrastructure and application metrics.
- Detect potential service degradation before it becomes a critical failure.
- Correlate related anomalies across multiple services.
- Identify probable contributing causes of incidents.
- Investigate incidents using supporting logs, metrics, and operational evidence.

## 1.4 Core Value Proposition

The platform combines conventional observability infrastructure with independently developed machine-learning capabilities.

Its primary value lies in connecting four traditionally separate activities:

1. Observing system behaviour.
2. Predicting expected system behaviour.
3. Detecting abnormal behaviour.
4. Connecting related abnormalities into actionable incidents.

The intended result is not simply another monitoring dashboard, but an intelligence layer that helps explain what is happening, what may happen next, and which components may be involved.

---

# 2. Problem Statement

## 2.1 Background

Modern software applications generate substantial amounts of operational telemetry.

This includes:

- Application logs.
- Infrastructure metrics.
- API performance measurements.
- Database activity.
- Service availability information.
- Distributed request traces.

Observability tools collect and visualise this information. However, identifying meaningful problems within large volumes of telemetry remains challenging.

Traditional monitoring approaches commonly depend on static thresholds and independently configured alert rules.

For example:

A monitoring system may generate an alert when CPU utilisation exceeds 90%.

However, it may not identify:

- An unusual CPU increase that is still below the configured threshold.
- A gradual increase in request latency that indicates future degradation.
- An unusual combination of application errors and infrastructure behaviour.
- Multiple failures that originate from the same underlying dependency.
- A new or previously unseen application log pattern.

## 2.2 Identified Problems

### P1. Dependence on static thresholds

Conventional alerting systems often require operators to define fixed thresholds.

These thresholds may not adapt to:

- Changing workloads.
- Daily or weekly traffic patterns.
- Application-specific behaviour.
- Different operating conditions.

Consequently, static thresholds can produce false positives or fail to identify abnormal behaviour early enough.

### P2. Limited understanding of log patterns

Application logs are generally semi-structured text containing timestamps, severity levels, event descriptions, and contextual information.

Traditional log monitoring often focuses on searching for predefined keywords or error levels.

This can miss:

- Unusual event frequencies.
- New log templates.
- Abnormal combinations of events.
- Changes in normal event distributions.
- Unexpected sequences of application events.

### P3. Reactive monitoring

Many monitoring systems identify problems after a metric has already crossed a threshold or a service has started producing errors.

They do not necessarily predict whether the current operating trend is likely to result in service degradation.

### P4. Disconnected alerts

Failures in distributed applications can generate multiple related alerts.

For example:

- Database CPU utilisation increases.
- Database connection failures appear in application logs.
- Payment service response times increase.
- API gateway errors increase.

These may represent one underlying incident rather than four independent incidents.

Without correlation, operators must manually investigate each alert.

### P5. Lack of contextual incident intelligence

An alert generally indicates that something unusual has happened.

However, operators also need to understand:

- Which services are affected?
- When did the problem begin?
- What changed?
- Which other anomalies occurred around the same time?
- What is the probable contributing component?
- What should be investigated next?

The proposed platform addresses these problems through integrated telemetry analysis and incident correlation.

---

# 3. Product Goals and Objectives

## 3.1 Primary Goals

| ID | Goal | Description |
|---|---|---|
| G-01 | Intelligent log monitoring | Detect unusual application log patterns using machine learning and statistical methods. |
| G-02 | Predictive metric monitoring | Forecast expected application and infrastructure metrics. |
| G-03 | Metric anomaly detection | Identify deviations from forecasted behaviour. |
| G-04 | Predictive degradation detection | Identify metric trends that indicate possible future service degradation. |
| G-05 | Cross-signal correlation | Correlate related anomalies across logs and metrics. |
| G-06 | Incident intelligence | Convert related anomalies into structured incidents containing evidence and recommendations. |
| G-07 | Unified visualisation | Present system health, forecasts, anomalies, and incidents through Grafana. |
| G-08 | Local deployment | Allow the complete platform to run locally without depending on proprietary cloud observability or ML services. |
| G-09 | Reproducible evaluation | Provide measurable and reproducible evaluations of the developed ML models. |

## 3.2 Secondary Goals

- Support multiple monitored services.
- Support historical dataset experimentation.
- Support synthetic telemetry generation.
- Maintain versioned model artifacts.
- Provide configurable detection intervals.
- Support model retraining.
- Maintain incident history.
- Provide configurable anomaly severity.
- Support future distributed tracing integration.
- Allow additional anomaly detection algorithms to be integrated without restructuring the platform.

## 3.3 Non-Goals

The following capabilities are explicitly excluded from the initial project scope.

| Feature | Reason |
|---|---|
| Autonomous incident remediation | Introduces operational risks and substantially increases scope. |
| Kubernetes orchestration | Docker Compose is sufficient for the initial deployment. |
| Custom log storage engine | Loki already provides log storage and querying. |
| Custom metrics database | Prometheus already provides time-series storage. |
| Training foundation models | Not required for the project's core objectives. |
| Fully autonomous root-cause analysis | The initial system will provide probable causes supported by evidence, not guaranteed causal conclusions. |
| Multi-tenant SaaS functionality | Initial target is local, single-environment deployment. |
| Cloud-dependent ML inference | Conflicts with the local deployment objective. |
| Automated infrastructure modification | Outside the scope of an observability and investigation platform. |

---

# 4. Target Users and Personas

## 4.1 Primary Persona: Software Developer

**Description:** A developer responsible for maintaining application services and investigating application failures.

**Needs:**
- Understand application errors.
- Identify abnormal log patterns.
- Investigate API performance degradation.
- Understand whether application behaviour is normal.
- Access related operational evidence.

**Expected platform value:**

The developer can inspect an anomaly, identify affected services, and investigate the supporting logs and metrics without manually navigating multiple monitoring systems.

## 4.2 Secondary Persona: DevOps / Site Reliability Engineer

**Description:** An engineer responsible for infrastructure availability, application performance, and system reliability.

**Needs:**
- Monitor CPU, memory, disk, and network behaviour.
- Identify abnormal resource consumption.
- Predict possible resource exhaustion.
- Investigate service dependencies.
- Reduce duplicate alerts.
- Identify incidents before they become severe.

**Expected platform value:**

The engineer receives consolidated incident information instead of having to investigate disconnected monitoring alerts individually.

## 4.3 Secondary Persona: System Administrator

**Description:** A person responsible for maintaining the local observability deployment.

**Needs:**
- Start and stop monitoring infrastructure.
- Configure telemetry sources.
- Monitor collector health.
- Manage persistent storage.
- Inspect model execution status.
- Troubleshoot infrastructure failures.

---

# 5. Product Scope

The platform will be developed incrementally.

## 5.1 MVP Scope

The MVP must demonstrate a complete operational pipeline.

| Module | MVP Requirement |
|---|---|
| Telemetry collection | Collect structured application logs and infrastructure metrics. |
| Log storage | Store and query logs through Grafana Loki. |
| Metric storage | Store and query metrics through Prometheus. |
| Data processing | Retrieve, normalise, and aggregate telemetry. |
| Log parsing | Extract reusable log templates using Drain3. |
| Log anomaly detection | Identify abnormal template frequencies and feature distributions. |
| Metric forecasting | Predict future metric values using statistical forecasting models. |
| Metric anomaly detection | Identify deviations from expected metric behaviour. |
| Correlation | Group related anomalies using temporal and service-dependency information. |
| Incident management | Generate and persist structured incident records. |
| Intelligence API | Expose anomalies, forecasts, and incidents. |
| Visualisation | Present system health, anomalies, and incidents through Grafana. |
| Local deployment | Run the complete MVP through Docker Compose. |
| Evaluation | Compare developed models against appropriate baselines. |

## 5.2 Post-MVP Scope

The following capabilities may be introduced after the MVP is stable.

- Distributed tracing through OpenTelemetry and Grafana Tempo.
- Trace-aware anomaly correlation.
- Sequence-based log anomaly detection.
- Deep-learning forecasting experiments.
- Advanced service dependency graph analysis.
- LLM-assisted incident summarisation.
- Advanced model drift detection.
- Model experiment tracking through MLflow.
- More sophisticated event streaming.
- Multiple deployment environments.
- Automated incident notification integrations.

## 5.3 Future Scope

Potential long-term extensions:

- Kubernetes observability.
- Multi-environment monitoring.
- Advanced topology-aware root-cause analysis.
- Predictive capacity planning.
- Automated incident remediation with approval workflows.
- Historical incident similarity search.
- Natural-language incident investigation.
- Distributed deployment.
- Multi-tenant support.

These are possibilities, not commitments for the initial development cycle.

---

# 6. Functional Requirements

Functional requirements describe what the platform must do.

Priority definitions:

- **P0:** Essential for MVP.
- **P1:** Important for a complete initial implementation.
- **P2:** Post-MVP enhancement.

## 6.1 Telemetry Collection

### FR-001: Application Log Collection

**Priority:** P0

The platform must collect application logs from monitored services.

Requirements:

- Support structured JSON logs.
- Support timestamps.
- Support severity levels.
- Support service identification.
- Support log event descriptions.
- Forward collected logs to Loki.
- Preserve original log messages.
- Handle temporary collector or backend unavailability without silently losing data where supported by the collection pipeline.

**Acceptance criteria:**

- Logs from the demonstration application are available in Loki.
- Logs can be filtered by service and severity.
- Log timestamps are preserved.
- Collection failures are observable.

### FR-002: Infrastructure Metric Collection

**Priority:** P0

The platform must collect numerical infrastructure and application metrics.

Initial metrics:

- CPU utilisation.
- Memory utilisation.
- Disk utilisation.
- Network throughput.
- HTTP request count.
- HTTP response duration.
- HTTP error count.
- Active application connections.

**Acceptance criteria:**

- Metrics are available through Prometheus.
- Metrics have consistent timestamps and labels.
- Individual monitored services can be distinguished.
- Metrics can be queried using PromQL.

### FR-003: Multiple Service Support

**Priority:** P0

The platform must support monitoring multiple independent application services.

Each service should have a consistent identity.

Minimum metadata:

- Service name.
- Environment.
- Service type.
- Dependencies.
- Collection status.

### FR-004: Telemetry Source Abstraction

**Priority:** P1

The intelligence engine must support multiple data sources.

Supported initial sources:

- Loki.
- Prometheus.
- CSV datasets.
- Synthetic telemetry generators.

The processing pipeline must not be tightly coupled to a single source.

---

## 6.2 Data Processing

### FR-005: Log Normalisation

**Priority:** P0

The system must normalise incoming log records into a common internal representation.

Expected fields:

- Timestamp.
- Service.
- Severity.
- Message.
- Event type, when available.
- Trace ID, when available.
- Request ID, when available.
- Original raw log.

Missing optional fields must not cause the entire processing pipeline to fail.

### FR-006: Log Template Extraction

**Priority:** P0

The system must group similar log messages into templates.

Initial implementation:

- Drain3-based template extraction.
- Incremental parsing.
- Template identifier assignment.
- Template occurrence counting.

The system should preserve the relationship between the extracted template and its original log records.

### FR-007: Metric Aggregation

**Priority:** P0

The system must aggregate numerical telemetry into configurable time windows.

Initial default:

- Aggregation interval: 60 seconds.

Supported aggregations:

- Mean.
- Minimum.
- Maximum.
- Sum.
- Count.
- Percentiles, where supported by the source metric.

### FR-008: Data Quality Validation

**Priority:** P0

The system must validate incoming data before ML processing.

It should handle:

- Missing values.
- Invalid timestamps.
- Duplicate records.
- Out-of-order records.
- Unexpected metric formats.
- Insufficient historical observations.

Invalid data should be logged and handled without crashing unrelated processing pipelines.

---

## 6.3 Log Anomaly Detection

### FR-009: Log Feature Extraction

**Priority:** P0

The system must derive numerical features from parsed logs.

Initial features:

- Total log count.
- Error count.
- Warning count.
- Unique template count.
- Template frequency.
- Error-to-total ratio.
- Warning-to-total ratio.
- New template count.
- Rare template count.
- Template frequency variation.

Features should be generated for configurable time windows.

### FR-010: Statistical Log Anomaly Detection

**Priority:** P0

The platform must identify abnormal log activity using statistical techniques.

Examples:

- Sudden increases in error frequency.
- Unusual warning frequency.
- Sudden appearance of previously unseen templates.
- Significant deviations in template occurrence rates.

### FR-011: ML-Based Log Anomaly Detection

**Priority:** P0

The platform must support unsupervised anomaly detection using extracted log features.

Initial candidate:

- Isolation Forest.

The implementation must support:

- Model training.
- Model persistence.
- Model loading.
- Inference.
- Anomaly scoring.
- Configurable decision thresholds.

### FR-012: Log Anomaly Evidence

**Priority:** P0

Each detected log anomaly must contain supporting information.

Expected evidence:

- Service name.
- Detection timestamp.
- Affected time window.
- Relevant log templates.
- Observed frequencies.
- Historical or expected frequencies, where available.
- Detector name.
- Model version.
- Anomaly score.

The platform should not report an unexplained anomaly label without supporting telemetry.

---

## 6.4 Metric Forecasting

### FR-013: Historical Metric Retrieval

**Priority:** P0

The system must retrieve historical metric observations from Prometheus.

It must support:

- Configurable historical windows.
- Time-series alignment.
- Missing observation handling.
- Metric-specific aggregation.
- Chronological ordering.

### FR-014: Forecasting

**Priority:** P0

The system must forecast future values of selected application and infrastructure metrics.

Initial candidate models:

1. Seasonal Naive.
2. Exponential Smoothing / ETS.
3. ARIMA.
4. Prophet, as an optional comparison.

The platform should allow individual metrics to use different forecasting models.

### FR-015: Prediction Intervals

**Priority:** P0

Forecasting models should provide expected ranges where supported.

The platform must retain:

- Forecast timestamp.
- Predicted value.
- Lower prediction bound.
- Upper prediction bound.
- Forecast horizon.
- Model identifier.
- Model version.

Prediction intervals must be evaluated for calibration.

### FR-016: Forecast Visualisation

**Priority:** P0

Forecasts must be available for Grafana visualisation.

The visualisation should distinguish:

- Historical observations.
- Predicted observations.
- Lower prediction bounds.
- Upper prediction bounds.
- Actual deviations.

### FR-017: Forecast Configuration

**Priority:** P1

The platform should allow configurable:

- Historical training window.
- Forecast horizon.
- Forecast interval.
- Model type.
- Retraining interval.
- Prediction confidence level, where supported.

Initial experimental defaults:

| Parameter | Initial value |
|---|---|
| Historical window | 24 hours |
| Aggregation interval | 1 minute |
| Forecast horizon | 15 minutes |
| Inference interval | 1 minute |
| Retraining interval | 24 hours |
| Prediction interval | 95% |

These values must remain configurable.

---

## 6.5 Metric Anomaly Detection

### FR-018: Residual Calculation

**Priority:** P0

The system must compare actual observations against predicted observations.

Residual:

e(t) = Actual(t) - Predicted(t)

The system should maintain residual history for each monitored metric.

### FR-019: Residual-Based Anomaly Detection

**Priority:** P0

The platform must identify observations that significantly deviate from expected model behaviour.

Initial approaches:

- Prediction interval violation.
- Median Absolute Deviation-based residual scoring.
- Configurable anomaly thresholds.

The system should account for the direction of deviations.

For example:

- CPU utilisation unexpectedly increases.
- Available disk space unexpectedly decreases.
- Error rate increases.
- Request throughput unexpectedly collapses.

### FR-020: Predictive Degradation Warning

**Priority:** P0

The system must distinguish current anomalies from predicted future degradation.

Two separate event categories must exist:

**Current anomaly:**

The observed metric has already deviated from expected behaviour.

**Predictive warning:**

The current metric may still be normal, but the forecast indicates a potentially unhealthy future condition.

The system must not classify every forecasted trend as an existing incident.

---

## 6.6 Anomaly Normalisation

### FR-021: Common Anomaly Event Format

**Priority:** P0

All detection modules must produce a common anomaly event representation.

Required fields:

- Event ID.
- Source.
- Detector.
- Service.
- Anomaly type.
- Timestamp.
- Severity.
- Anomaly score.
- Supporting evidence.
- Model version, when applicable.

### FR-022: Severity Classification

**Priority:** P0

The platform must classify anomalies into configurable severity levels.

Initial levels:

- Informational.
- Low.
- Medium.
- High.
- Critical.

Severity should consider:

- Magnitude of deviation.
- Duration.
- Service criticality.
- Affected component.
- Number of related anomalies.

Anomaly score and severity must remain separate concepts. A statistically unusual event is not automatically a critical incident.

---

## 6.7 Failure Correlation

### FR-023: Temporal Correlation

**Priority:** P0

The system must identify anomalies occurring within configurable time windows.

Initial default:

- Two-minute correlation window.

This is a starting configuration, not a fixed assumption for every workload.

### FR-024: Service Dependency Correlation

**Priority:** P0

The system must maintain basic relationships between monitored services.

Example:

API Gateway → Payment Service → Database.

Anomalies affecting dependent services should be evaluated for possible relationships.

### FR-025: Cross-Signal Correlation

**Priority:** P0

The system must correlate events originating from different telemetry types.

Examples:

- Infrastructure CPU anomaly + application timeout errors.
- Database latency anomaly + payment service latency anomaly.
- Memory pressure + service restart events.
- Increased API errors + unusual authentication log activity.

### FR-026: Incident Grouping

**Priority:** P0

The system must group related anomaly events into incidents.

Requirements:

- Assign incident IDs.
- Associate anomaly events with incidents.
- Retain individual anomaly records.
- Update existing incidents when related anomalies occur.
- Avoid unnecessary duplicate incidents.
- Track incident lifecycle.

### FR-027: Probable Cause Ranking

**Priority:** P1

The correlation engine should identify possible contributing components based on:

- Event timing.
- Service dependencies.
- Signal relationships.
- Available trace context.
- Event propagation patterns.

The system must present these as probable causes, not guaranteed root causes.

---

## 6.8 Incident Intelligence

### FR-028: Incident Generation

**Priority:** P0

The platform must generate structured incidents from correlated anomalies.

An incident must include:

- Incident ID.
- Title.
- Severity.
- Status.
- First observed time.
- Last observed time.
- Affected services.
- Associated anomaly IDs.
- Probable causes.
- Supporting evidence.
- Recommended investigation steps.

### FR-029: Incident Lifecycle

**Priority:** P0

Initial incident statuses:

- Open.
- Investigating.
- Resolved.
- Closed.

The system must record status transitions and their timestamps.

### FR-030: Investigation Recommendations

**Priority:** P1

The system should provide investigation recommendations based on detected conditions.

Examples:

- Inspect database connection saturation.
- Investigate slow database queries.
- Check recent service deployments.
- Inspect memory consumption.
- Review the relevant application error logs.

Recommendations must be linked to detected evidence.

### FR-031: Incident History

**Priority:** P0

The system must preserve historical incidents and their associated anomaly records.

Users should be able to inspect:

- Incident creation time.
- Incident updates.
- Affected services.
- Associated anomalies.
- Supporting evidence.
- Resolution status.

---

## 6.9 API and Integration

### FR-032: Intelligence API

**Priority:** P0

The system must expose its intelligence results through a REST API.

Initial endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Health check |
| GET | /api/v1/anomalies | Retrieve anomalies |
| GET | /api/v1/anomalies/{id} | Retrieve anomaly details |
| GET | /api/v1/incidents | Retrieve incidents |
| GET | /api/v1/incidents/{id} | Retrieve incident details |
| PATCH | /api/v1/incidents/{id} | Update incident status |
| GET | /api/v1/forecasts | Retrieve forecasts |
| GET | /api/v1/models | Retrieve model information |
| GET | /metrics | Prometheus-compatible metrics |

Endpoints should support pagination, filtering, and time-range queries where applicable.

### FR-033: Grafana Integration

**Priority:** P0

The platform must integrate with Grafana OSS.

Grafana should display:

- Infrastructure metrics.
- Application metrics.
- Historical forecasts.
- Prediction intervals.
- Anomaly markers.
- Log anomaly information.
- Incident summaries.
- Incident timelines.
- Model execution status.

The initial implementation should use Prometheus for ML-generated numerical metrics and the intelligence API for structured incident information.

---

## 6.10 Model Management

### FR-034: Model Persistence

**Priority:** P0

Trained model artifacts must be persisted locally.

### FR-035: Model Versioning

**Priority:** P1

The platform should track:

- Model name.
- Algorithm.
- Version.
- Training timestamp.
- Training dataset.
- Configuration.
- Evaluation results.
- Artifact location.

### FR-036: Model Retraining

**Priority:** P1

The platform should support scheduled model retraining.

Retraining must not automatically replace a working model without evaluation.

A candidate model should be validated before being promoted to active inference.

### FR-037: Model Monitoring

**Priority:** P1

The platform should track:

- Inference failures.
- Processing latency.
- Model execution time.
- Input data availability.
- Feature distribution changes.
- Model version.

---

# 7. Non-Functional Requirements

Non-functional requirements define the expected quality and operational characteristics of the platform.

## 7.1 Performance

**NFR-001:** The initial platform should support a modest local demonstration workload without requiring specialised hardware.

**NFR-002:** Normal inference operations should not block telemetry collection.

**NFR-003:** ML processing should be asynchronous and separated from API request handling.

**NFR-004:** Data retrieval should use bounded time ranges and pagination or batching.

**NFR-005:** The initial platform should aim for anomaly processing within two minutes of the corresponding telemetry becoming available, under the defined test workload.

This is an initial engineering target, not a guarantee for arbitrary workloads.

## 7.2 Scalability

**NFR-006:** The architecture should support additional monitored services without requiring changes to the core ML pipeline.

**NFR-007:** Additional detection models should be integrable through standard interfaces.

**NFR-008:** The platform should allow individual processing modules to be scaled independently in future versions.

## 7.3 Reliability

**NFR-009:** Failure of an ML model should not interrupt telemetry collection.

**NFR-010:** Failure of one detection pipeline should not stop unrelated detection pipelines.

**NFR-011:** Model artifacts and incident records should survive container restarts through persistent storage.

**NFR-012:** The system should handle temporary backend unavailability and recover processing where possible.

## 7.4 Maintainability

**NFR-013:** Components should have clearly defined responsibilities.

**NFR-014:** ML algorithms should be replaceable without changing the telemetry collection infrastructure.

**NFR-015:** Shared data schemas must be versioned.

**NFR-016:** Configuration should be externalised through environment variables and configuration files.

**NFR-017:** Code should include appropriate documentation, logging and tests.

## 7.5 Security

**NFR-018:** Services should communicate over an internal Docker network wherever possible.

**NFR-019:** Sensitive credentials must not be committed to source control.

**NFR-020:** Database access should use least-privilege credentials.

**NFR-021:** The local deployment should not expose administrative interfaces unnecessarily.

**NFR-022:** Logs should not unnecessarily contain passwords, tokens, personal data, or other sensitive information.

## 7.6 Portability

**NFR-023:** The initial deployment must work through Docker Compose.

**NFR-024:** Application components should avoid dependence on host-specific paths.

**NFR-025:** The platform should support local development on macOS and Linux, subject to documented differences in host-level metric collection.

## 7.7 Observability of the Platform Itself

**NFR-026:** The platform must monitor its own health.

It should expose:

- Telemetry collection status.
- ML worker health.
- Last successful inference timestamp.
- Model execution failures.
- Processing queue or backlog, if applicable.
- API availability.
- Database availability.
- Detection latency.

The observability platform must not become a black box itself.

---

# 8. Data Requirements

## 8.1 Log Data Schema

Expected normalised log representation:

```json
{
  "timestamp": "2026-12-17T10:30:00Z",
  "level": "ERROR",
  "service": "payment-service",
  "event": "database_connection_failed",
  "message": "Unable to connect to database",
  "trace_id": "abc123",
  "request_id": "req456",
  "raw_message": "Original log content"
}
```

Optional fields must be supported.

## 8.2 Metric Data Schema

```json
{
  "timestamp": "2026-12-17T10:30:00Z",
  "service": "payment-service",
  "metric": "cpu_usage_percent",
  "value": 82.5,
  "unit": "percent",
  "labels": {
    "environment": "local"
  }
}
```

## 8.3 Anomaly Event Schema

```json
{
  "event_id": "uuid",
  "source": "metrics",
  "detector": "forecast_residual_detector",
  "service": "payment-service",
  "anomaly_type": "cpu_forecast_deviation",
  "timestamp": "2026-12-17T10:30:00Z",
  "score": 0.94,
  "severity": "high",
  "model_version": "arima-v1",
  "evidence": {
    "actual": 82.5,
    "predicted": 45.0,
    "lower_bound": 38.0,
    "upper_bound": 53.0
  }
}
```

## 8.4 Incident Schema

```json
{
  "incident_id": "uuid",
  "title": "Possible database resource degradation",
  "severity": "critical",
  "status": "open",
  "first_seen": "2026-12-17T10:30:00Z",
  "last_seen": "2026-12-17T10:32:00Z",
  "affected_services": [
    "database",
    "payment-service",
    "api-gateway"
  ],
  "anomaly_ids": [
    "anomaly-001",
    "anomaly-002"
  ],
  "probable_cause": "database_resource_pressure",
  "confidence": 0.87,
  "evidence": [],
  "recommendations": []
}
```

All timestamps should be stored in UTC.

Anomaly scores and incident confidence values must be documented according to their actual scoring methodology. They must not be presented as calibrated probabilities unless calibration has been demonstrated.

---

# 9. ML and Research Requirements

The ML subsystem is the primary research and development contribution of the project.

## 9.1 Log Anomaly Detection Research

Research question:

Can statistical and unsupervised machine-learning approaches identify abnormal application log behaviour more effectively than basic error-count thresholds?

Candidate methods:

- Error frequency thresholds.
- Template frequency analysis.
- Statistical deviation detection.
- Isolation Forest.
- Sequence-based approaches as future experiments.

Primary dataset:

- LogHub HDFS v1.

Secondary dataset:

- LogHub BGL.

Primary evaluation metrics:

- Precision.
- Recall.
- F1-score.
- False-positive rate.
- Detection latency.

## 9.2 Metric Forecasting Research

Research question:

Can time-series forecasting identify expected infrastructure behaviour and provide useful early warnings of potential service degradation?

Candidate models:

- Seasonal Naive.
- ETS.
- ARIMA.
- Prophet.
- LSTM as an optional advanced comparison.

Evaluation metrics:

- MAE.
- RMSE.
- MAPE where mathematically appropriate.
- Prediction interval coverage.
- Prediction interval width.

Forecasting evaluation must use chronological train/validation/test splits.

## 9.3 Metric Anomaly Detection Research

Research question:

Can prediction intervals and residual-based detection identify deviations more effectively than fixed thresholds?

Candidate approaches:

- Static threshold baseline.
- Prediction interval violation.
- Robust residual scoring.
- Isolation Forest on multivariate metric features.

Evaluation:

- Precision.
- Recall.
- F1-score.
- False-positive rate.
- Detection latency.

## 9.4 Failure Correlation Research

Research question:

Can combining temporal information, service dependencies, and signal relationships improve incident grouping?

Candidate approaches:

- Temporal window grouping.
- Dependency-aware correlation.
- Cross-signal correlation.
- Trace-aware correlation in a later phase.

Evaluation:

- Incident grouping precision.
- Incident grouping recall.
- Duplicate alert reduction.
- Probable-cause ranking accuracy.
- Incident detection latency.

## 9.5 Combined System Evaluation

The final research experiment must compare:

**Baseline A:** Static threshold monitoring.

**Baseline B:** Independent anomaly detection without correlation.

**Proposed system:** Forecasting + log anomaly detection + metric anomaly detection + incident correlation.

The objective is to determine whether combining these capabilities improves operational detection and investigation quality.

---

# 10. Dataset Requirements

The project will use two data sources.

## 10.1 Public Datasets

### LogHub

Repository: https://github.com/logpai/loghub

Initial datasets:

- HDFS v1.
- BGL.

Purpose:

- Log parsing experiments.
- Log anomaly detection.
- Model comparison.
- Generalisation testing.

### Numenta Anomaly Benchmark

Repository: https://github.com/numenta/NAB

Purpose:

- Time-series anomaly detection.
- Detection algorithm benchmarking.
- Comparison of streaming anomaly detection approaches.

NAB should not be treated as a substitute for forecasting-accuracy evaluation.

## 10.2 Synthetic Operational Telemetry

The platform must include a demonstration environment that generates realistic application and infrastructure telemetry.

Initial demonstration services:

1. API Gateway.
2. Authentication Service.
3. Payment Service.
4. Background Worker.
5. PostgreSQL Database.

Each service must produce structured logs and relevant metrics.

## 10.3 Failure Simulation Scenarios

The demonstration environment should support controlled failure injection.

Initial scenarios:

| ID | Scenario | Expected observations |
|---|---|---|
| SIM-01 | CPU-intensive workload | Increased CPU utilisation and processing latency |
| SIM-02 | Memory consumption spike | Increased memory utilisation and possible service instability |
| SIM-03 | Database connection failures | Connection errors and failed requests |
| SIM-04 | Sudden traffic increase | Increased request rate and resource consumption |
| SIM-05 | Slow database queries | Increased database and API latency |
| SIM-06 | Repeated authentication failures | Unusual authentication log frequencies |
| SIM-07 | Service downtime | Availability changes and error spikes |
| SIM-08 | Network degradation | Increased latency and possible timeouts |
| SIM-09 | Disk space consumption | Increasing disk utilisation |
| SIM-10 | Background worker backlog | Increased processing delay and queue accumulation |

Each simulation should have:

- Scenario ID.
- Start timestamp.
- End timestamp.
- Affected service.
- Injected condition.
- Expected affected metrics.
- Expected log patterns.
- Ground-truth incident label.

This information is essential for evaluating the detection and correlation systems.

---

# 11. System Architecture Requirements

## 11.1 Architecture Principles

The platform must follow these principles:

**Separation of concerns:** Telemetry collection, storage, ML inference, correlation, persistence, and visualisation must remain logically separate.

**Model independence:** ML algorithms must not depend directly on Grafana or Loki-specific data structures.

**Standardised interfaces:** Detection modules must produce a common anomaly event format.

**Replaceable algorithms:** Forecasting and anomaly detection models must be replaceable through modular interfaces.

**Evidence-backed results:** Every anomaly and incident must retain supporting telemetry information.

**Local-first deployment:** Core functionality must not require external cloud services.

## 11.2 Infrastructure Components

| Component | Technology | Responsibility |
|---|---|---|
| Telemetry collector | Grafana Alloy | Collect and forward telemetry |
| Log storage | Grafana Loki | Store application logs |
| Metric storage | Prometheus | Store numerical metrics |
| Dashboard | Grafana OSS | Visualisation and alerting |
| Backend | FastAPI | Intelligence API |
| ML engine | Python | Data processing and model inference |
| Database | PostgreSQL | Incidents, metadata and history |
| Deployment | Docker Compose | Local service orchestration |

## 11.3 Internal ML Components

The ML engine must contain:

1. Data source adapters.
2. Data normalisation.
3. Log preprocessing.
4. Log feature extraction.
5. Log anomaly detection.
6. Metric preprocessing.
7. Metric forecasting.
8. Metric anomaly detection.
9. Anomaly event normalisation.
10. Correlation engine.
11. Incident generation.
12. Model management.
13. Evaluation pipeline.

## 11.4 Service Communication

Initial communication mechanisms:

- HTTP APIs for Loki and Prometheus queries.
- REST API for intelligence results.
- PostgreSQL for persistent structured records.
- Prometheus-compatible exposition for ML-generated metrics.
- Internal Docker networking for service communication.

Kafka and other streaming infrastructure are not required for the MVP.

---

# 12. Grafana Dashboard Requirements

Grafana is the primary operator-facing interface.

The platform should provide the following dashboards.

## 12.1 System Overview Dashboard

Purpose: Provide a consolidated overview of system health.

Panels:

- Overall monitored service status.
- CPU utilisation.
- Memory utilisation.
- Disk utilisation.
- Network throughput.
- API request rate.
- API error rate.
- Average and percentile response latency.
- Active anomaly count.
- Open incident count.
- ML worker health.

## 12.2 Log Anomaly Dashboard

Purpose: Visualise unusual application log behaviour.

Panels:

- Log volume over time.
- Error and warning frequency.
- Template frequency distribution.
- Newly observed templates.
- Log anomaly score.
- Anomaly event timeline.
- Affected services.
- Relevant log samples.

## 12.3 Metric Forecasting Dashboard

Purpose: Compare expected and actual system behaviour.

Panels:

- Historical metric values.
- Forecasted values.
- Upper prediction bounds.
- Lower prediction bounds.
- Actual deviations.
- Predictive degradation warnings.
- Metric-specific anomaly markers.

## 12.4 Incident Intelligence Dashboard

Purpose: Provide an overview of correlated incidents.

Panels:

- Open incidents.
- Incident severity distribution.
- Affected services.
- Incident creation timeline.
- Correlated anomaly counts.
- Probable contributing causes.
- Incident resolution status.
- Detection latency.

## 12.5 Model Health Dashboard

Purpose: Monitor the ML system itself.

Panels:

- Active model versions.
- Last successful inference.
- Model execution time.
- Inference failures.
- Forecast accuracy.
- Anomaly detection statistics.
- Input data availability.
- Model retraining status.

---

# 13. Incident Management Requirements

## 13.1 Incident Creation

An incident should be created when one or more anomaly events satisfy configured correlation and severity criteria.

Not every anomaly should automatically create a critical incident.

Isolated low-severity anomalies may remain individual events.

## 13.2 Incident Lifecycle

Initial lifecycle:

OPEN → INVESTIGATING → RESOLVED → CLOSED

The system should retain the incident history.

## 13.3 Incident Severity

Severity should consider:

- Anomaly magnitude.
- Duration.
- Affected services.
- Dependency importance.
- Number of correlated signals.
- Service criticality.

Severity classification should be configurable.

## 13.4 Incident Evidence

Every incident should retain:

- Associated anomaly IDs.
- Relevant time range.
- Affected services.
- Relevant log templates.
- Relevant metric observations.
- Forecast deviations.
- Dependency relationships.
- Probable cause information.

## 13.5 Incident Recommendations

Recommendations should initially use deterministic rules.

Examples:

| Detected condition | Recommended investigation |
|---|---|
| Database CPU increase + timeout errors | Inspect database queries and resource utilisation |
| Memory growth + service restarts | Investigate memory pressure and possible leaks |
| API latency + dependency latency | Inspect downstream service performance |
| Authentication failures increase | Investigate authentication activity and application changes |
| Disk utilisation rises continuously | Inspect storage growth and available capacity |

Recommendations are investigative suggestions, not automatic remediation instructions.

---

# 14. Local Deployment Requirements

## 14.1 Deployment Method

The complete MVP must be deployable through Docker Compose.

Expected containers:

- Grafana.
- Loki.
- Prometheus.
- Grafana Alloy.
- PostgreSQL.
- Intelligence API.
- ML worker.
- Demonstration application services.
- Optional exporters.

## 14.2 Persistent Storage

Persistent volumes must be configured for:

- Loki data.
- Prometheus data.
- PostgreSQL data.
- Grafana provisioning and required state.
- Model artifacts.
- ML processing state.

## 14.3 Environment Configuration

Environment-specific settings must be externalised.

The repository must include:

- `.env.example`.
- Docker Compose configuration.
- Service configuration files.
- Database initialization or migration scripts.
- Grafana provisioning files.

Actual credentials must remain outside source control.

## 14.4 Deployment Acceptance Criteria

A developer should be able to:

1. Clone the repository.
2. Configure the environment.
3. Start the platform using Docker Compose.
4. Access Grafana.
5. Inspect collected logs.
6. Query infrastructure metrics.
7. Access the intelligence API.
8. Generate a controlled anomaly.
9. Observe the resulting anomaly and incident.

---

# 15. Testing Requirements

## 15.1 Unit Testing

All independent processing modules should have unit tests.

Required coverage areas:

- Log normalisation.
- Log parsing.
- Feature extraction.
- Forecast generation.
- Residual calculation.
- Anomaly scoring.
- Event normalisation.
- Correlation scoring.
- Incident generation.
- Incident lifecycle transitions.

Testing framework: Pytest.

## 15.2 Integration Testing

Test communication between:

- Application and Alloy.
- Alloy and Loki.
- Exporters and Prometheus.
- ML worker and Loki.
- ML worker and Prometheus.
- ML worker and PostgreSQL.
- Intelligence API and PostgreSQL.
- Grafana and configured data sources.

## 15.3 End-to-End Testing

At least the following scenarios must be tested:

- Normal application workload.
- Increased application error rate.
- Infrastructure resource spike.
- Database degradation.
- Multiple correlated service failures.
- Service restart.
- ML worker restart.
- Temporary telemetry backend unavailability.

## 15.4 ML Evaluation

All model experiments must record:

- Dataset.
- Dataset version.
- Train/validation/test split.
- Model configuration.
- Hyperparameters.
- Evaluation metrics.
- Model artifact version.
- Experiment timestamp.

Time-series experiments must use chronological splits.

Evaluation must include appropriate baselines rather than reporting only the proposed model's performance.

---

# 16. Success Metrics and Acceptance Criteria

The following are initial project targets. They must be validated against the defined local workload and labelled datasets, rather than treated as guaranteed results.

## 16.1 Functional Success

| Metric | Initial target |
|---|---|
| Telemetry collection | Logs and metrics successfully available through their respective backends |
| Log detection | Detect labelled or injected log anomalies |
| Metric forecasting | Produce forecasts and prediction intervals for selected metrics |
| Metric detection | Identify controlled forecast deviations |
| Correlation | Group related anomalies from predefined failure scenarios |
| Incident generation | Produce evidence-backed incident records |
| Grafana integration | Display metrics, forecasts, anomalies and incidents |
| Local deployment | Complete MVP starts through Docker Compose |

## 16.2 ML Success

Proposed initial experimental targets:

| Evaluation | Initial target |
|---|---|
| Log anomaly detection F1 | At least 0.80 on a clearly defined evaluation split |
| Metric anomaly detection F1 | At least 0.80 on labelled controlled scenarios |
| Forecasting | Improve upon the chosen naive baseline on selected test metrics |
| Correlation | At least 0.80 incident grouping precision on controlled scenarios |

These targets are project goals, not established performance claims.

Results must be reported with dataset details and limitations.

## 16.3 Operational Success

| Metric | Initial target |
|---|---|
| Anomaly processing latency | Under 2 minutes after telemetry becomes queryable |
| Continuous processing | No manual inference trigger required during normal operation |
| Restart recovery | Persisted incident history and model artifacts survive restarts |
| Duplicate handling | Repeated processing does not create uncontrolled duplicate events |
| Service isolation | Failure of one ML detector does not stop unrelated detectors |

---

# 17. Development Roadmap

The initial development target is approximately eight weeks.

## Phase 1: Observability Foundation

**Duration:** Week 1

Deliverables:

- Repository setup.
- Docker Compose configuration.
- Grafana.
- Loki.
- Prometheus.
- Alloy.
- Sample FastAPI application.
- Structured logging.
- Basic infrastructure metrics.
- Initial dashboards.

Completion criteria:

The observability infrastructure works independently of the ML engine.

## Phase 2: Data Engineering

**Duration:** Week 2

Deliverables:

- Loki adapter.
- Prometheus adapter.
- Data normalisation.
- Drain3 integration.
- Log feature extraction.
- Metric aggregation.
- Dataset preparation.
- Synthetic telemetry generator.

Completion criteria:

The system can retrieve and process historical logs and metrics.

## Phase 3: Log Anomaly Detection

**Duration:** Week 3

Deliverables:

- Statistical frequency detector.
- Isolation Forest.
- Training pipeline.
- Inference pipeline.
- Evaluation scripts.
- Anomaly event generation.

Completion criteria:

The platform detects controlled and labelled log anomalies with reproducible evaluation results.

## Phase 4: Metric Forecasting

**Duration:** Week 4

Deliverables:

- Time-series preprocessing.
- Seasonal Naive baseline.
- ETS.
- ARIMA.
- Prediction intervals.
- Residual anomaly detector.
- Forecast evaluation.

Completion criteria:

The system generates metric forecasts and detects controlled deviations.

## Phase 5: Continuous ML Processing

**Duration:** Week 5

Deliverables:

- Independent ML worker.
- Scheduled inference.
- Incremental data processing.
- Model persistence.
- Anomaly persistence.
- Prometheus metrics exporter.

Completion criteria:

The ML engine processes new telemetry continuously.

## Phase 6: Failure Correlation

**Duration:** Week 6

Deliverables:

- Service dependency model.
- Temporal correlation.
- Cross-signal correlation.
- Anomaly grouping.
- Incident generation.
- Severity classification.

Completion criteria:

Related anomalies can be grouped into incidents with supporting evidence.

## Phase 7: Incident Intelligence and Grafana

**Duration:** Week 7

Deliverables:

- Incident REST API.
- Incident persistence.
- Incident lifecycle.
- Grafana dashboards.
- Forecast visualisation.
- Anomaly visualisation.
- Incident investigation interface.

Completion criteria:

An operator can inspect an incident and navigate to its supporting telemetry.

## Phase 8: Integration and Evaluation

**Duration:** Week 8

Deliverables:

- Controlled failure experiments.
- Baseline comparison.
- Correlation evaluation.
- Detection latency evaluation.
- Restart and recovery tests.
- Technical documentation.
- Demonstration environment.

Completion criteria:

The complete MVP is reproducible and its results are documented.

---

# 18. Risks and Mitigation

| Risk | Impact | Mitigation |
|---|---|---|
| Insufficient training data | Poor model performance | Combine public datasets and generated telemetry |
| Dataset mismatch | Poor generalisation | Evaluate on multiple log formats and generated logs |
| High false-positive rate | Alert fatigue | Calibrate thresholds and evaluate precision |
| Forecasting instability | Unreliable predictions | Maintain naive and statistical baselines |
| Incorrect correlation | Misleading incidents | Use explainable rules and preserve individual anomalies |
| High local resource usage | Poor development experience | Use bounded workloads and configurable retention |
| Delayed telemetry | Incorrect event ordering | Implement processing watermarks and grace periods |
| Model drift | Declining accuracy | Track feature distributions and evaluation results |
| Excessive project scope | Incomplete implementation | Enforce MVP boundaries |
| Overdependence on LLMs | Unreliable incident conclusions | Keep detection and correlation deterministic |

---

# 19. Assumptions and Constraints

## 19.1 Assumptions

- The initial platform will monitor a small number of services.
- Application logs can be collected through stdout or files.
- Infrastructure metrics can be exposed through exporters or application instrumentation.
- Public datasets are available for research.
- Synthetic workloads can be generated locally.
- The development environment supports Docker.
- Grafana OSS is the primary presentation layer.
- Python is the primary language for the intelligence engine.

## 19.2 Constraints

- Local hardware limits the size of datasets and workloads.
- Public datasets may not represent real production behaviour.
- Unsupervised anomaly scores are not inherently calibrated probabilities.
- Correlation does not establish causation.
- Forecast accuracy depends on data quality and workload stability.
- The initial system will not guarantee detection of every possible failure.
- Local host metrics differ between Linux and macOS environments.

---

# 20. Deliverables

The completed project should contain the following deliverables.

## 20.1 Software Deliverables

- Docker Compose deployment.
- Observability infrastructure.
- Telemetry collection configuration.
- Python ML engine.
- Intelligence API.
- Log anomaly detection models.
- Metric forecasting models.
- Metric anomaly detection.
- Correlation engine.
- Incident management module.
- Demonstration application.
- Failure simulator.
- Grafana dashboards.

## 20.2 Research Deliverables

- Log anomaly detection comparison.
- Forecasting model comparison.
- Metric anomaly detection evaluation.
- Correlation experiment results.
- Baseline monitoring comparison.
- Model evaluation reports.
- Dataset documentation.

## 20.3 Documentation Deliverables

- Product Requirements Document.
- System Architecture Document.
- ML Research Document.
- API Specification.
- Database Schema.
- Implementation Roadmap.
- Deployment Guide.
- Developer Setup Guide.
- Testing and Evaluation Report.
- Final Project Report.

---

# 21. Future Enhancements

After successful completion of the MVP, the platform may be extended with:

### Distributed Tracing

Integrate OpenTelemetry and Grafana Tempo to correlate request-level traces with log and metric anomalies.

### Advanced Log Sequence Detection

Explore DeepLog, LSTM-based sequence modelling, and other sequential anomaly detection methods.

### Advanced Metric Forecasting

Experiment with multivariate forecasting and deep-learning approaches where statistical models are insufficient.

### LLM-Assisted Incident Intelligence

Use an optional local or externally hosted LLM to summarise existing evidence and generate investigation narratives.

The LLM must consume structured evidence from the detection and correlation engine. It must not independently fabricate anomaly findings.

### Advanced Dependency Analysis

Introduce graph-based analysis to improve probable root-cause ranking across larger service environments.

### Automated Remediation

Consider controlled remediation workflows with explicit operator approval.

---

# 22. Definition of Done

The MVP will be considered complete when all of the following conditions are satisfied:

- [ ] The platform can be deployed locally through Docker Compose.
- [ ] Application logs are collected and queryable in Loki.
- [ ] Infrastructure and application metrics are available in Prometheus.
- [ ] Logs can be parsed into templates.
- [ ] Log anomaly detection is implemented and evaluated.
- [ ] Metric forecasting is implemented and evaluated.
- [ ] Metric anomaly detection is implemented and evaluated.
- [ ] Anomaly events use a common schema.
- [ ] Related anomalies can be correlated.
- [ ] Incidents can be generated and persisted.
- [ ] Incidents include supporting evidence.
- [ ] The intelligence API exposes anomalies, forecasts and incidents.
- [ ] Grafana displays system metrics, forecasts, anomalies and incidents.
- [ ] Controlled failure scenarios are reproducible.
- [ ] Model performance is compared against baselines.
- [ ] Integration and end-to-end tests pass.
- [ ] Deployment and developer documentation are complete.

---

# 23. Final Product Definition

The Predictive Observability & Incident Intelligence Platform is a locally deployable, machine-learning-powered observability system that combines application log analysis, infrastructure metric forecasting, anomaly detection, and cross-signal failure correlation.

It uses established observability technologies for telemetry collection, storage, and visualisation while providing an independently developed intelligence engine for detecting abnormal behaviour, forecasting potential degradation, grouping related anomalies, and generating evidence-backed incident information.

The platform aims to demonstrate how conventional monitoring can be extended through applied machine learning and contextual incident analysis.

**Primary engineering contribution:** The development of a modular intelligence engine that transforms raw operational telemetry into forecasts, anomaly events, correlated incidents, and actionable investigation information.

**Primary research contribution:** An empirical evaluation of log anomaly detection, time-series forecasting, metric anomaly detection, and cross-signal correlation against conventional monitoring baselines.

**Primary deployment objective:** A reproducible, locally deployable observability and incident intelligence platform that operates without requiring proprietary cloud-based ML services.

---

**Document End**

**Version:** 1.0  
**Status:** Ready for Technical Architecture Review  
**Next Document:** SYSTEM_ARCHITECTURE.md