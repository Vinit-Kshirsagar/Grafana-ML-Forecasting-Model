# Predictive Observability & Incident Intelligence

> **ML-powered log anomaly detection, metric forecasting, and incident correlation for Grafana OSS.**

Think of this project as a **smart control room for your applications**. It learns what normal behaviour looks like, spots unusual activity, forecasts near-term trends, and groups related symptoms into evidence-backed incidents.

**Evidence before performance claims:** this repository publicly withdrew its earlier favourable F1 0.8061 result because the evaluation protocol was leaky. Its rolling-origin conformal backtest reports **0.98125 ordinary-traffic coverage** at nominal 0.95 versus **0.01042 coverage on injected incidents**—an explicit demonstration that forecast intervals are not guarantees during faults. Numbers are marked provisional until the protocol in `docs/testing.md#claim-protocol` is satisfied.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-OSS-F46800?logo=grafana&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)
![CI](https://github.com/anishsmit23/Grafana-ML-Forecasting-Model/actions/workflows/ci.yml/badge.svg)

---

## Why this project?

| Traditional monitoring | This platform |
|---|---|
| Static thresholds | Learns patterns and detects deviations |
| Independent alerts | Correlates related logs and metrics into incidents |
| Reactive investigation | Adds forecasts and predictive degradation warnings |
| Manual evidence gathering | Keeps logs, forecasts, residuals, and recommendations with each incident |

**Everything runs locally.** No proprietary cloud observability or ML service is required.

## Key capabilities

- **Log intelligence:** Drain3 templates, robust statistical detection, and Isolation Forest.
- **Metric forecasting:** Seasonal Naive, ETS, and ARIMA with prediction intervals.
- **Anomaly detection:** Forecast-interval violations and robust residual scoring.
- **Early warnings:** Separate predictive warnings for expected future degradation.
- **Incident correlation:** Temporal, service-dependency, and cross-signal grouping.
- **Incident management:** Evidence, probable-cause ranking, recommendations, and lifecycle history.
- **Grafana visualisation:** Five pre-provisioned operational dashboards.
- **Real checkout demo:** PostgreSQL-backed gateway/payment services, cyclic load, and request/trace propagation.
- **Failure simulation:** Ten controlled scenarios with ground-truth records and stop/recovery controls.
- **Reproducible research:** Offline tests, synthetic experiments, and TraceBench evaluation.

## Architecture

![Correlated incidents and probable contributing causes in Grafana](docs/images/incident-investigation.png)

The screenshot shows the provisioned **Incident Intelligence** dashboard: incident counts, correlated anomaly volume, probable-cause ranking, affected services, and investigation recommendations. It is an operational view, not a performance benchmark.

```mermaid
flowchart LR
    A[Five demo services] -->|JSON logs| B[Grafana Alloy]
    B --> C[(Loki)]
    A -->|Metrics| D[(Prometheus)]
    C --> E[Python ML worker]
    D --> E
    E -->|Anomalies, forecasts, incidents| F[(PostgreSQL)]
    E -->|Versioned models| G[(Local artifacts)]
    F --> H[FastAPI intelligence API]
    C --> I[Grafana OSS]
    D --> I
    F --> I
    H --> J[REST consumers]
```

The ML worker is independent of telemetry collection and API request handling. One detector or backend failure does not stop unrelated processing.

The gateway and payment service handle real checkout requests backed by PostgreSQL. A cyclic load generator drives the gateway, which propagates request/trace IDs to payment. Both services record their checkout writes in separate PostgreSQL tables. The other three services remain telemetry simulators.

## Quick start

### Prerequisites

- Docker Engine or Docker Desktop with **Compose v2**
- Approximately **4 GB available memory** for the local demonstration
- Python 3.11+ only if running tests or evaluation scripts locally

### 1. Clone and configure

```bash
git clone https://github.com/anishsmit23/Grafana-ML-Forecasting-Model.git
cd Grafana-ML-Forecasting-Model
cp .env.example .env
```

On Windows PowerShell, use `copy .env.example .env` instead of `cp`.

**Edit `.env` and replace the local-only passwords before starting.**

### 2. Start the platform

```bash
docker compose --env-file .env up --build -d
```

### 3. Open the interfaces

| Interface | URL |
|---|---|
| Grafana | http://localhost:3000 |
| Intelligence API documentation | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Loki readiness | http://localhost:3100/ready |

Use the Grafana credentials configured in `.env`. Host ports bind to `127.0.0.1`, and PostgreSQL is not exposed to the host.

> **Warm-up:** Forecasts can start after six completed one-minute windows. Log Isolation Forest inference uses a 200-window warm-up by default; older small-window settings remain loadable for legacy fixtures and offline experiments. Forecasts become more useful as longer history accumulates.

## See detection in action

Inject controlled database connection failures into the payment service:

```bash
curl -X POST http://localhost:8000/api/v1/simulations \
  -H 'Content-Type: application/json' \
  -d '{"scenario_id":"SIM-03","service":"payment-service","duration_seconds":300}'
```

What happens next:

1. The payment service emits connection-error logs.
2. Its error rate and active connections increase.
3. The ML worker detects the abnormal log and metric behaviour.
4. Related anomalies are correlated into an incident with supporting evidence.
5. The incident appears in Grafana and through the REST API.

For an automated end-to-end check after warm-up:

```bash
python scripts/validate_detection.py
```

Scenarios `SIM-01` through `SIM-10` cover CPU, memory, database connections, traffic, slow queries, authentication, downtime, network, disk, and worker backlog. View recorded runs at `GET /api/v1/simulations`.

## Grafana dashboards

| Dashboard | What you can inspect |
|---|---|
| **System Overview** | Service health, resource usage, request behaviour, anomalies, and incidents |
| **Log Anomalies** | Log volume, errors, templates, anomaly scores, and raw evidence |
| **Metric Forecasting** | Actual values, forecasts, intervals, residuals, and predictive warnings |
| **Incident Intelligence** | Incident timelines, affected services, probable causes, and status history |
| **Model Health** | Active versions, validation results, inference latency, failures, and input availability |

## How the ML works—in simple terms

1. **Learn:** Build a picture of normal log and metric behaviour.
2. **Forecast:** Estimate what the next metric observations should look like.
3. **Compare:** Measure how far reality differs from expectations.
4. **Explain:** Preserve the logs, templates, residuals, and model versions behind each anomaly.
5. **Correlate:** Combine related symptoms into one incident instead of many disconnected alerts.

Anomaly scores and probable-cause confidence are **heuristics, not calibrated probabilities**. Correlation does not prove causation, and the platform never performs autonomous remediation.

## REST API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API, database, and worker health |
| GET | `/api/v1/anomalies` | Filter and paginate anomalies |
| GET | `/api/v1/anomalies/{id}` | Retrieve anomaly evidence |
| GET | `/api/v1/incidents` | List and filter incidents |
| GET | `/api/v1/incidents/{id}` | Incident details, anomalies, and history |
| PATCH | `/api/v1/incidents/{id}` | Update incident lifecycle |
| GET | `/api/v1/forecasts` | Forecast values and prediction intervals |
| GET | `/api/v1/models` | Model versions, configuration, and validation |
| GET/POST | `/api/v1/simulations` | List or create ground-truth failure runs |
| DELETE | `/api/v1/simulations/active` | Stop an active scenario and close its ground-truth run |
| GET | `/metrics` | Prometheus-compatible API metrics |

Incident lifecycle: `open → investigating → resolved → closed`.

## Project structure

```text
.
├── config/
│   ├── services.yaml              # Services, dependencies, metrics, and ML settings
│   └── grafana/                   # Datasources and five dashboards
├── deploy/                        # Docker, Alloy, Loki, and Prometheus configuration
├── docs/                          # Architecture, deployment, API, research, and testing
├── scripts/                       # Evaluation and verification utilities
├── src/predictive_observability/  # API, worker, ML, storage, gateway, payment, and simulator
├── tests/                         # Offline unit and integration-style tests
├── docker-compose.yaml
└── pyproject.toml
```

## Development and verification

Create an isolated Python environment:

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
```

Run the checks:

```bash
pytest
ruff check .
python -m compileall -q src tests scripts
```

Verify a running deployment:

```bash
python scripts/smoke_test.py
python scripts/smoke_test.py --require-ml --timeout 600
```

For local API development, use `DATABASE_URL=sqlite:///./state/intelligence.db`. The continuous worker requires Loki and Prometheus; the API can start independently.

## Evaluation results

### TraceBench anomaly detection — provisional

**The earlier F1 0.8061 result has been withdrawn.** It used message-derived labels, a normal-only threshold, and overlapping duplicate vectors, so it is not valid evidence for the PRD target. The protocol-v2 report uses collection labels (`AN_`/`COM_` = failure, `NM_` = normal), identical-vector hash-group splits, and thresholds calibrated on validation normal tasks plus one failure family. Final test families never participate in threshold selection.

Five seeds (`20261221`–`20261225`) sampled six failure families and six normal scenarios per run, with at most 100 tasks per scenario. The table reports mean ± standard deviation for the calibrated threshold. **Metrics below are weighted to the collection task prior** (143,556 failures / 370,323 total tasks = 0.38765); each report also includes a separate `sampled` row with the actual sampled prior. These are bounded task-level experiments, not production claims.

| Model and features | Average precision | F1 | Recall | FPR | Recall @ 1% FPR | Recall @ 5% FPR |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest, event distribution | 0.5946 ± 0.1518 | 0.6299 ± 0.0671 | 0.8826 ± 0.0801 | 0.5872 ± 0.1060 | 0.1191 ± 0.1920 | 0.2003 ± 0.1634 |
| PCA reconstruction, log-scaled counts | 0.6112 ± 0.1908 | 0.5367 ± 0.1113 | 0.7688 ± 0.1378 | 0.7240 ± 0.2649 | 0.3414 ± 0.1806 | 0.3548 ± 0.1935 |
| Isolation Forest, log-scaled counts | 0.5000 ± 0.1361 | 0.5894 ± 0.0503 | 0.8129 ± 0.1076 | 0.6102 ± 0.2038 | 0.0323 ± 0.0457 | 0.1137 ± 0.1807 |
| PCA reconstruction, event distribution | 0.5483 ± 0.1700 | 0.5338 ± 0.0788 | 0.8414 ± 0.0991 | 0.8467 ± 0.1913 | 0.2690 ± 0.1658 | 0.3228 ± 0.1735 |

The committed report includes the normal-only 95th-percentile baseline, threshold rule and values, duplicate-vector diagnostics, per-collection error-description shares, and all five individual runs. **The PRD's experimental log F1 target is not established by these results.**

### BGL window evaluation — provisional

Five seeds on a bounded 1,000,000-line BGL prefix use 100-line windows, a chronological 40/20/40 split, and a train-only Drain3 snapshot. The test block contains 3,898 normal and 102 failure windows; the sampled failure prior is 0.0255 and the bounded prefix prior is 0.2673. The table below is weighted to that prefix prior and includes AP, F1, and recall-budget metrics.

| Model and features | Average precision | F1 | Recall @ 1% FPR | Recall @ 5% FPR |
|---|---:|---:|---:|---:|
| Static error-count baseline | 0.7131 ± 0.0000 | 0.6184 ± 0.0000 | 0.3039 ± 0.0000 | 0.7157 ± 0.0000 |
| PCA reconstruction, base + transitions | 0.7092 ± 0.0000 | 0.5390 ± 0.0000 | 0.5098 ± 0.0000 | 0.5392 ± 0.0000 |
| PCA reconstruction, base | 0.5996 ± 0.0000 | 0.6058 ± 0.0000 | 0.2157 ± 0.0000 | 0.2157 ± 0.0000 |
| Isolation Forest, base | 0.3631 ± 0.0048 | 0.5035 ± 0.0038 | 0.2098 ± 0.0159 | 0.2098 ± 0.0159 |
| Isolation Forest, base + transitions | 0.4491 ± 0.0524 | 0.5691 ± 0.0113 | 0.1941 ± 0.0096 | 0.2039 ± 0.0096 |

The chronological BGL distribution is non-stationary; this split is not i.i.d. Results do not establish the PRD log F1 target. Full protocol fields, hashes, and per-seed runs are committed under `docs/reports/`.

### Forecast intervals and threshold provenance

The rolling-origin split-conformal backtest (15-step horizon, 16 test origins) reported **0.98125 marginal coverage** at nominal 0.95 and mean interval width **10.1419**; per-horizon coverage is committed in the report. Injected incidents left the band almost always (coverage **0.01042**), as expected because conformal coverage applies to ordinary exchangeable traffic, not injected faults. The longer 144-point holdout coverage was **0.92361** for Seasonal Naive and ETS.

### Synthetic experiments and config replay

The metric threshold was calibrated on a **synthetic** calibration block: **0.7330804636538342**, with held-out F1 **0.8889**. This is a reproducibility experiment, not an operational performance result. Its source and split are recorded in `config/services.yaml` and the model records.

The correlation benchmark is a **config replay**, not a live stack reset/injection benchmark. Events are synthesized from the same scenario configuration used by the ranker, so its baseline top-1 accuracy of **1.0** is not independent evidence. The replay reported configured-signal recall **0.9333**, duplicate-incident rate **0.30**, and exactly-one-target-incident rate **0.70**. One-at-a-time ±0.15 weight perturbations reduced top-1 accuracy to **0.80** for timing −0.15, dependency +0.15, and signal-diversity −0.15; duplicate rate stayed at **0.30**. The weights are not claimed to be universally robust, and the PRD grouping target remains unproven.

### Verification status

- Offline pytest, Ruff, Python compilation, and `ty check src tests` passed in the final verification run
- Three live Prometheus integration tests are opt-in and require a running Compose deployment
- Compose validation and rebuilt deployment smoke checks passed, including `--require-ml`
- All three live Prometheus integration tests passed against the rebuilt stack
- A controlled SIM-03 run produced expected log anomalies first and expected metric anomalies one minute later; the incident formed before the metrics arrived, so grouping remains provisional and is recorded in `docs/reports/live-verification.json`

### Reproduce the evaluation

Run the synthetic baselines and the protocol-v2 evaluations:

```bash
# Synthetic forecasting, detection, conformal intervals, and correlation
python -m predictive_observability.evaluation \
  --output docs/reports/synthetic-evaluation.json

# Clean-clone, offline compact-subset run (no full dataset required)
python scripts/evaluate_tracebench_scenarios.py --seeds 5 \
  --output docs/reports/tracebench-subset-evaluation.json

# Full-data run, when the supplied TraceBench files are available
python scripts/evaluate_tracebench_scenarios.py \
  --data-dir data/tracebench --event-keys data/preprocessed/eventId.json \
  --scenarios 6 --normal-scenarios 6 --max-tasks 100 --seeds 5 \
  --output docs/reports/tracebench-protocol-v2.json

# Checksum-verified BGL acquisition, then five model seeds
python scripts/fetch_datasets.py bgl-full --data-dir data
python scripts/evaluate_bgl.py --max-lines 1000000 --seeds 5 \
  --output docs/reports/bgl-evaluation.json

# Ten scenarios x five repeats, plus +/-0.15 weight sensitivity
python scripts/benchmark_correlation.py --repeats 5 \
  --output docs/reports/correlation-benchmark.json \
  --sensitivity-output docs/reports/correlation-sensitivity.json
```

The machine-readable reports are committed under `docs/reports/`. The TraceBench event dictionary and task-ID collections are required for the task-level run; the local raw scenario CSVs are excluded from Git because of their size. BGL can be fetched with one checksum-verified command. See [dataset management](docs/datasets.md) and the [claim protocol](docs/testing.md#claim-protocol) for acquisition and interpretation.

Detailed methods and historical results are in [evaluation results](docs/evaluation-results.md) and [ML research](docs/ml-research.md). No production F1, forecast-accuracy, or incident-grouping target is claimed from the provisional experiments above.

## Configuration and operations

- `config/services.yaml`: topology, criticality, PromQL, model selection, thresholds, history, horizon, retraining, and correlation.
- `.env`: credentials, backend URLs, directories, worker interval, logging, and checkout load settings.
- `GRAFANA_PORT`, `INTELLIGENCE_API_PORT`, `GATEWAY_PORT`, `PROMETHEUS_PORT`, and `LOKI_PORT` optionally override host ports for parallel test deployments; internal container networking and default ports are unchanged.
- Persistent Docker volumes retain telemetry, incidents, model artifacts, and worker state.

```bash
docker compose ps
docker compose logs -f ml-worker intelligence-api alloy
docker compose down                  # Preserve persistent data
# docker compose down -v             # Destructive: deletes all local demo state
```

## Documentation

- [System architecture](docs/architecture.md)
- [Deployment guide](docs/deployment.md)
- [API reference](docs/api.md)
- [ML methods and research](docs/ml-research.md)
- [Initial evaluation results](docs/evaluation-results.md)
- [Testing guide](docs/testing.md)
- [Dataset management](docs/datasets.md)
- [Database schema](docs/database-schema.md)
- [Product requirements](docs/prd.md)

## Scope and limitations

This is an **end-to-end MVP**, not an autonomous incident-resolution system. It requires warm-up history, can produce false positives or miss anomalies, and needs further evaluation on independent operational workloads. Kubernetes, distributed tracing, cloud-dependent inference, LLM-generated findings, and automatic remediation are intentionally outside the current scope.

## License

Apache License 2.0.
