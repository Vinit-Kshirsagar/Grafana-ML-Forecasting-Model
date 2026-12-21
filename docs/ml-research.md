# ML Methods and Evaluation

## Log anomaly detection

Drain3 performs incremental template mining. Volatile block IDs, IP endpoints, hexadecimal values, and long digit runs are masked before mining; raw messages remain in evidence. Live features are generated per service per complete one-minute window: total/error/warning counts, unique templates, error/warning ratios, new/rare templates, frequency variation, normalised entropy, and maximum template ratio. Session-key grouping and a train-fitted transition vocabulary are opt-in for dataset evaluation and do not change the live feature schema.

The statistical baseline uses per-feature median and median absolute deviation (MAD), with a scale floor for stable series. Its score is `1-exp(-max_robust_z/4)` with a separate new-template adjustment. Isolation Forest uses 150 trees, a fixed feature schema, deterministic random state, configurable contamination, and p01/p99 fit-prefix score scaling. Neither output is a probability. The live forest fits on a prefix, calibrates its threshold on the most recent held-out normal suffix, and records the calibration quantile, exceedance rates, and provenance. The default live warm-up is 200 historical windows; legacy smaller configurations remain loadable.

Evaluation fits Drain3 only on training records, saves a snapshot, restores it in another process, and parses held-out records with `learn=False`. Template IDs are therefore stable and test data never creates or updates a template. Cycle logs include cluster count and cap-hit nodes; the fan-out cap is 1024. BGL severity uses the dataset's Level field, with documented keyword inference only when that field is absent.

## Forecasting

- **Seasonal naive:** repeats the last complete configured season; falls back to the latest observation before one full season exists.
- **ETS:** exponential smoothing with a damped trend once enough points exist.
- **ARIMA:** configurable orders and native statsmodels confidence intervals.

Seasonal naive and ETS use rolling-origin split-conformal intervals. Up to 24 origins in the recent calibration suffix provide true h-step residuals for each requested horizon. The half-width is the `ceil((n+1)*confidence)` order statistic, saturated at the largest residual. Calibration and deployed models use a bounded trailing fit window so their training regimes are comparable. Short histories retain an explicitly labelled heuristic fallback. Model records include the calibration interval, score counts, widths, and the exchangeability limitation: coverage applies to ordinary traffic, not injected incidents.

Candidate selection uses chronological train/validation/test blocks without shuffling. Candidates are ranked on validation RMSE only, and the selected model's separate test score is stored alongside its validation score. Repeated inputs reuse checksum-verified artifacts.

## Current anomalies versus predictive warnings

Current detection compares actual with the prior forecast or one-step warm-up backtest. It combines interval violation and robust residual scoring and respects configured unhealthy direction. Residual history is persisted. Predictive warnings require a future point forecast to cross a configured degradation limit while the latest actual has not crossed it. They use `predictive_*` types and explicit evidence; they are not current failures.

The configured metric threshold is selected by max F1 on a labelled synthetic calibration block and evaluated on a separate block. Its source, date, split, and held-out score are recorded in `config/services.yaml` and forecast model records. This is a synthetic operating point, not a production-calibrated probability threshold.

## Correlation and probable cause

Events are connected when they fall within the time window and affect the same/directly dependent service; duplicate same-detector events are not linked merely for duplication. Grouping supports cross-signal evidence. The default probable-cause weights are 45% relative earliness, 35% dependent-service reach, and 20% service signal diversity. Displayed confidence is an explainable heuristic bounded at 0.90, not causal proof or calibrated probability.

The benchmark replays ten configured scenarios five times each, with jittered timestamps, and reports top-1 accuracy, configured-signal recall, duplicate incidents, and exactly-one-target-incident rate. The sensitivity report perturbs each weight by ±0.15. These are offline correlation replays, not live reset/injection experiments; sensitivity results must be reported rather than assumed robust.

## Reproduce experiments

```bash
python -m predictive_observability.evaluation \
  --output docs/reports/synthetic-evaluation.json
python -m predictive_observability.evaluation --include-arima \
  --output docs/reports/synthetic-evaluation-arima.json

python scripts/evaluate_tracebench_scenarios.py \
  --scenarios 6 --normal-scenarios 6 --max-tasks 100 --seeds 5 \
  --output docs/reports/tracebench-protocol-v2.json

python scripts/fetch_datasets.py bgl-full --data-dir data
python scripts/evaluate_bgl.py --max-lines 1000000 --seeds 5 \
  --output docs/reports/bgl-evaluation.json

python scripts/benchmark_correlation.py --repeats 5 \
  --output docs/reports/correlation-benchmark.json \
  --sensitivity-output docs/reports/correlation-sensitivity.json
```

The old TraceBench evaluator is retained only as `scripts/archive/evaluate_tracebench_legacy.py` for reproducing a historical negative result. It must not be used for new claims.

TraceBench protocol v2 labels tasks only from collection names (`AN_`/`COM_` = failure, `NM_` = normal), keeps identical normal vectors in one hash-group split, uses one failure family for threshold calibration and all remaining families for testing, and includes a normal-only threshold baseline. Reports include AP, F1, recall at 1%/5% FPR, sampled and natural-prior metrics, duplicate diagnostics, collection error-description shares, hashes, seeds, family assignments, and thresholds.

BGL uses the supplied Label field, 100-line windows, a chronological 40/20/40 split, and train-only template fitting. The bounded 1M-line prefix is non-stationary; the split is not i.i.d. and metrics are provisional. Transition ablation compares base features with the same split plus transition features.

## Datasets and limitations

The supplied `data/` directory contains HDFS TraceBench event-count vectors and raw scenario CSVs. TraceBench is a trace/log-oriented benchmark, not a substitute for live Grafana telemetry or time-series forecast accuracy. LogHub BGL provides a second, window-level dataset. Reports are committed under `docs/reports/`; source datasets remain excluded from Git and are acquired with checksum verification.

PRD targets (0.80 detection F1/grouping precision, improvement over naive forecasts, under two-minute processing) are hypotheses to validate on labelled controlled workloads—not claims established by this implementation. Public datasets and synthetic telemetry may not represent production. Unsupervised training can be contaminated by incidents, seasonality needs enough history, conformal exchangeability fails during faults, and correlation does not establish causation.