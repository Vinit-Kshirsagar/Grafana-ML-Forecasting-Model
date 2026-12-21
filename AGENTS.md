# Project Guide

## Purpose

Local-first predictive observability MVP based on `docs/prd.md`: Grafana + Loki + Prometheus + Alloy, Python ML worker, FastAPI, PostgreSQL, and five synthetic services.

## Commands

- Install: `python -m venv .venv && .venv/bin/pip install -e '.[dev]'` (Windows: `.venv\Scripts\pip`)
- Unit tests: `pytest`
- Lint: `ruff check .`
- Type check: `ty check src tests`
- Compile: `python -m compileall -q src tests scripts`
- Start: `docker compose --env-file .env up --build -d`
- Compose validation: `docker compose --env-file .env.example config --quiet`
- Smoke test: `python scripts/smoke_test.py` (add `--require-ml` after warm-up)
- Live metric pipeline tests: set `PHASE1_PROMETHEUS_URL` to the warmed Compose Prometheus URL and run `pytest -m integration tests/test_metric_pipeline_integration.py`
- End-to-end detection check: `python scripts/validate_detection.py`
- Synthetic evaluation: `python -m predictive_observability.evaluation --output reports/synthetic-evaluation.json`
- Scenario-aware TraceBench evaluation: `python scripts/evaluate_tracebench_scenarios.py --scenarios 16 --normal-scenarios 12 --max-tasks 200 --output reports/tracebench-all-families-evaluation.json`
- Regenerate dashboards: `python scripts/generate_dashboards.py`

## Layout

- `src/predictive_observability/`: API, worker, ML, adapters, storage, correlation, simulator, gateway, payment service, and load generator.
- `config/services.yaml`: service topology, metric queries, model and detector configuration.
- `config/grafana/`: five generated dashboards and provisioning.
- `deploy/`: container, Alloy, Loki, Prometheus configuration.
- `scripts/`: dashboard generation, TraceBench evaluation, deployment smoke test.
- `tests/`: offline tests; no Docker or external telemetry required.
- `data/`: supplied TraceBench data; do not rewrite or regenerate source datasets.
- `docs/prd.md`: authoritative product requirements.

## Conventions

- Python 3.11/3.12, type hints, Pydantic v2, SQLAlchemy 2, Pytest, Ruff (100 columns).
- Keep ML independent of Loki/Prometheus/Grafana response formats; adapters own translation.
- All timestamps are UTC. Use `ensure_utc`/`utc_now` for SQLite compatibility.
- Anomaly scores and probable-cause confidence are not calibrated probabilities.
- Preserve evidence and idempotency keys for every anomaly; never claim causal certainty.
- Keep pipelines isolated: one service/metric failure must not stop unrelated detectors.
- Do not hard-code credentials. `.env` and model/state artifacts are ignored.
- Use only local virtual environments for Python dependencies.
- Update generated dashboard JSON after changing `scripts/generate_dashboards.py`.
- Update this file if project commands, architecture, or conventions change.
