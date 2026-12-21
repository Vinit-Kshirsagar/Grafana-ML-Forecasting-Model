# ML Methods and Evaluation

## Log anomaly detection

Drain3 performs incremental template mining. Features are generated per service per complete one-minute window: total/error/warning counts, unique templates, error/warning ratios, new/rare templates, frequency variation, normalised entropy, and maximum template ratio. Evidence retains template IDs/text/counts and representative messages.

The statistical baseline uses per-feature median and median absolute deviation (MAD), with a scale floor for stable series. Its score is `1-exp(-max_robust_z/4)` with a separate new-template adjustment. Isolation Forest uses 150 trees, a fixed feature schema, deterministic random state, configurable contamination, and p01/p99 training-score scaling. Neither output is a probability. Both have independent events and model metadata; thresholds are configured in `config/services.yaml`.

## Forecasting

- **Seasonal naive:** repeats the last complete configured season; falls back to the latest observation before one full season exists.
- **ETS:** exponential smoothing with a damped trend once enough points exist.
- **ARIMA:** configurable implementation using order (1,1,1), non-enforced stationarity/invertibility, and native forecast intervals.

Naive/ETS intervals use residual standard deviation and a normal critical value, widening by square root of horizon. These are model-based intervals and require coverage evaluation. Model selection uses chronological train/validation data without shuffling; the requested candidate must achieve RMSE no worse than seasonal naive before promotion. Metadata includes MAE, RMSE, MAPE where defined, interval coverage, and width.

## Current anomalies versus predictive warnings

Current detection compares actual with the prior forecast or one-step warm-up backtest. It combines interval violation and robust residual scoring and respects configured unhealthy direction. Residual history is persisted. Predictive warnings require a future point forecast to cross a configured degradation limit while the latest actual has not crossed it. They use `predictive_*` types and explicit evidence; they are not current failures.

## Correlation and probable cause

Events are connected when they fall within the time window and affect the same/directly dependent service; duplicate same-detector events are not linked merely for duplication. Grouping supports cross-signal evidence. Probable-cause rank = 45% relative earliness + 35% dependent-service reach + 20% service signal diversity. Displayed confidence is an explainable heuristic bounded at 0.90, not causal proof or calibrated probability.

## Reproduce experiments

```bash
python -m predictive_observability.evaluation --output reports/synthetic-evaluation.json
python -m predictive_observability.evaluation --include-arima --output reports/synthetic-evaluation-arima.json
python scripts/evaluate_tracebench.py \
  --normal data/preprocessed/normal_trace.csv \
  --failure data/preprocessed/failure_trace.csv \
  --max-rows 3000 --output reports/tracebench-evaluation.json

# Scenario-aware sampling and held-out failure-family evaluation
python scripts/evaluate_tracebench_scenarios.py \
  --scenarios 16 --normal-scenarios 12 --max-tasks 200 \
  --output reports/tracebench-all-families-evaluation.json
```

Synthetic evaluation includes static error-count and metric threshold baselines, robust statistics, Isolation Forest, forecasting, residual detection, and temporal-only versus dependency-aware grouping. The fixed seed is recorded. The original TraceBench evaluation preserves file order, hashes full input files, selects its threshold only on normal validation vectors, and reports precision/recall/F1/FPR and split sizes.

The scenario-aware evaluator reconstructs the same vectors from raw scenario CSVs using positional Python CSV parsing, including unquoted message commas. It samples tasks across normal scenarios and 16 failure families, fits only on normal data, selects thresholds from normal validation scores, and evaluates two completely unseen families per split. It compares log-scaled and event-distribution features using Isolation Forest and PCA reconstruction. Reports include the random seed, scenario IDs, sample caps, split sizes, model settings, overall metrics, and per-family detection rates.

## Datasets and limitations

The supplied `data/` directory contains HDFS TraceBench event-count vectors and raw scenario CSVs. TraceBench is a trace/log-oriented benchmark, not a substitute for live Grafana telemetry or time-series forecast accuracy. LogHub HDFS/BGL and NAB can be added through CSV adapters without changing detector code. Reports must include dataset hashes/version, row limits, splits, configuration, and timestamp.

PRD targets (0.80 detection F1/grouping precision, improvement over naive forecasts, under two-minute processing) are hypotheses to validate on labelled controlled workloads—not claims established by this implementation. Public datasets and synthetic telemetry may not represent production. Unsupervised training can be contaminated by incidents, seasonality needs enough history, and correlation does not establish causation.
