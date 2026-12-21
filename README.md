# Predictive Observability & Incident Intelligence

> **ML-powered log anomaly detection, metric forecasting, and incident correlation for Grafana OSS.**

Think of this project as a **smart control room for your applications**. It learns what normal behaviour looks like, spots unusual activity, forecasts near-term trends, and groups related symptoms into evidence-backed incidents.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-OSS-F46800?logo=grafana&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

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

> **Warm-up:** Allow at least six completed one-minute windows for initial ML inference. Forecasts become more useful as longer history accumulates.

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

### TraceBench anomaly detection

Evaluated on **21 December 2026** using the supplied **HDFS TraceBench** dataset:

- **226,767 normal traces** and **29,817 failure traces** available locally
- **2,155 event features**
- 12 normal scenarios and all 16 failure families sampled
- 1,440 normal training tasks, 480 validation tasks, and 480 normal test tasks
- 239 failure tasks from two completely unseen failure families: `AN_Sys_panicDN` and `COM_Mul_AA`
- Thresholds selected only from normal validation scores, never from failure labels

The raw event vectors were also verified against the supplied preprocessed vectors, including an unquoted-comma message case.

| Model and features | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|
| **Isolation Forest, log-scaled counts** | **0.8409** | **0.7741** | **0.8061** | **0.0729** |
| PCA reconstruction, log-scaled counts | 0.8444 | 0.4770 | 0.6096 | 0.0438 |
| Isolation Forest, event distribution | 0.1364 | 0.0126 | 0.0230 | 0.0396 |
| PCA reconstruction, event distribution | 0.4468 | 0.0879 | 0.1469 | 0.0542 |

**Best split result: F1 0.8061.** This exceeds the experimental 0.80 target on this particular held-out split, but is **not a general production-performance claim**.

Detection varied substantially by family:

| Held-out family | Tasks | Detection rate with log-scaled Isolation Forest |
|---|---:|---:|
| `AN_Sys_panicDN` | 39 | 2.56% |
| `COM_Mul_AA` | 200 | 92.00% |

Other evaluation splits produced lower scores, including **F1 0.753** on one four-family run and near-zero scores on some unseen failure families. Model and feature choices therefore need evaluation across multiple failure families—not selection from a single favorable result. The older bounded **F1 0.0** result is also retained as a negative finding rather than hidden.

### Verification status

- **167 offline tests passed**, with three optional integration skips
- **All three live Prometheus integration tests passed separately**
- Ruff, Python compilation, Compose validation, and deployment smoke checks passed
- Real PostgreSQL checkout persistence, failure recovery, and incident detection verified

### Reproduce the evaluation

Run the synthetic baselines and the scenario-aware TraceBench evaluation:

```bash
# Synthetic forecasting, detection, and correlation
python -m predictive_observability.evaluation \
  --output reports/synthetic-evaluation.json

# All-family held-out TraceBench evaluation
python scripts/evaluate_tracebench_scenarios.py \
  --scenarios 16 \
  --normal-scenarios 12 \
  --max-tasks 200 \
  --output reports/tracebench-all-families-evaluation.json
```

The generated report is saved to:

```text
reports/tracebench-all-families-evaluation.json
```

Detailed methods, additional splits, and limitations are in [evaluation results](docs/evaluation-results.md) and [ML research](docs/ml-research.md).

The approximately **5 GB local dataset is intentionally excluded from Git**. See [dataset management](docs/datasets.md) for acquisition and evaluation guidance. JSON reports are ignored by Git and should be preserved with any published evaluation claims.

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
