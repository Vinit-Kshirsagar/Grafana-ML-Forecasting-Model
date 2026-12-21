# Initial Evaluation Results

Generated on 2026-12-17 with the commands in `docs/ml-research.md`. Full machine-readable reports are `reports/synthetic-evaluation.json` and `reports/tracebench-evaluation.json` (ignored by Git and must be retained separately when publishing results).

## Synthetic workload

Fixed seed: `20261218`.

| Experiment | Result |
|---|---|
| Static error-count baseline | Precision 0.9804, recall 1.0, F1 0.9901, FPR 0.01 |
| Robust log statistics | Precision 0.5155, recall 1.0, F1 0.6803, FPR 0.47 |
| Log Isolation Forest | Precision 0.7692, recall 1.0, F1 0.8696, FPR 0.15 |
| Seasonal-naive forecast | MAE 2.6662, RMSE 2.9083, interval coverage 1.0 |
| ETS fixed-origin forecast | MAE 24.8176, RMSE 26.4870, interval coverage 0.0556 |
| Static metric anomaly threshold | F1 0.0 (missed three injected seasonal deviations) |
| Prediction interval + MAD | Precision/recall/F1 1.0 on three injected deviations |
| Temporal-only correlation | Pair precision 0.75, pair recall 1.0 |
| Dependency/cross-signal correlation | Pair precision/recall 1.0; duplicate alert reduction 0.60 |

The static log baseline outperformed the ML candidates on this simple synthetic error-spike workload. This is a useful baseline result, not a reason to claim ML superiority. ETS performed poorly on the fixed-origin seasonal test, supporting the requirement to validate candidates against seasonal naive rather than automatically promoting them. Small anomaly counts and synthetic separability make these F1 values unrepresentative of production.

## Bounded TraceBench workload

Inputs: supplied `data/preprocessed/normal_trace.csv` and `failure_trace.csv`; first 1,000 rows per file; 2,155 shared event-count features. Normal vectors were split 600/200/200 into train/validation/test in file order. Two hundred failure vectors were evaluated against the held-out normal vectors. The Isolation Forest threshold was the 95th percentile of normal validation scores.

- SHA-256 normal: `6bb7462867793c1550da2ffa9db8cabe16bd4dfa8bf6986118d1aef6129e17b3`
- SHA-256 failure: `ca4a51e8f9c76c0f28461a432cbbd64e541b7bf0c1743717d3119707595feacd`
- TP 0, TN 176, FP 24, FN 200
- Precision 0.0, recall 0.0, F1 0.0, FPR 0.12

This split **fails** the PRD's experimental 0.80 F1 target. Failure traces received lower Isolation Forest anomaly scores than normal traces under the current raw event-count representation; more normal/dense vectors can be easier for an isolation model to separate than sparse normal vectors. This negative result must be retained. Future research should evaluate template-frequency normalisation, reconstruction/distance baselines, label-free validation strategies, alternative features, and different operational splits before claiming generalisation.

## Scenario-aware TraceBench evaluation

On 2026-12-21, the new scenario-aware evaluator reconstructed vectors from the raw event CSVs and verified exact equality with the supplied preprocessed vectors for a checked failure scenario. The larger run used 12 normal scenarios and all 16 failure families, capped at 200 tasks per scenario. Normal data supplied 1,440 training, 480 validation, and 480 test tasks. Two entirely held-out families supplied 239 labelled failure tasks: `AN_Sys_panicDN` and `COM_Mul_AA`.

| Model and features | Precision | Recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest, log-scaled counts | 0.8409 | 0.7741 | 0.8061 | 0.0729 |
| PCA reconstruction, log-scaled counts | 0.8444 | 0.4770 | 0.6096 | 0.0438 |
| Isolation Forest, event distribution | 0.1364 | 0.0126 | 0.0230 | 0.0396 |
| PCA reconstruction, event distribution | 0.4468 | 0.0879 | 0.1469 | 0.0542 |

The best result exceeds the experimental 0.80 F1 target on this particular held-out split, but does not establish production performance. Detection varied sharply by family: the combined failure scenario had a 92% detection rate, while the system-panic scenario had a 2.56% detection rate under log-scaled Isolation Forest. Other splits had much lower F1 scores, including 0.753 on one four-family run and near-zero scores on some unseen failure families. Model and feature choices must therefore be evaluated across multiple held-out families, not selected from a single favorable result.

Reproduce with:

```bash
.venv/Scripts/python scripts/evaluate_tracebench_scenarios.py --scenarios 16 --normal-scenarios 12 --max-tasks 200 --output reports/tracebench-all-families-evaluation.json
```

The original bounded zero-F1 result above is retained as a warning against relying on one row subset or feature representation. JSON reports are ignored by Git; preserve them with published evaluation claims.

## Acceptance interpretation

These experiments verify reproducibility and expose model limitations; they do not establish the PRD's production F1, latency, or forecast-improvement targets. Controlled live-stack scenarios and independent labelled workloads are still required. Scores and probable-cause confidence remain non-calibrated heuristics.
## Phase 2 forecasting reliability

Candidate selection uses chronological training and validation on the latest contiguous observed suffix. It requires 30 observations by default. Seasonal Naive supplies forecasts during initial warm-up, and the selected algorithm refits as the training input advances. A successful reselection resets the selection clock. Repeated inputs use the matching local artifact after checksum verification. Forecast training excludes recorded simulation windows for the affected service and metric and preserves cadence. Automated residual flags are detector outputs, so they are insufficient ground truth for exclusion.

To evaluate ARIMA in the worker, set a metric's `model` to `arima` and optionally set `arima_orders` to a list of `[p, d, q]` triples. The worker evaluates those orders against Seasonal Naive and ETS on the same holdout, ranks successful fits by RMSE, and prefers the simpler baseline on a tie. Orders that fail to converge are ineligible for promotion.

### Synthetic benchmark

Run `.venv/bin/python -m predictive_observability.evaluation --include-arima --output reports/synthetic-evaluation.json`. The run on 2026-12-21 used 576 training observations and a 144-observation chronological holdout.

| Candidate | MAE | RMSE | MAPE | 95% interval coverage |
| --- | ---: | ---: | ---: | ---: |
| Seasonal Naive | 2.666 | 2.908 | 7.07% | 100% |
| ETS | 24.818 | 26.487 | 64.20% | 5.56% |
| ARIMA (1, 0, 1) | 4.867 | 5.535 | 13.09% | 98.61% |
| ARIMA (0, 1, 1) | 4.775 | 5.661 | 12.15% | 100% |
| ARIMA (1, 1, 1) | 13.369 | 14.878 | 33.60% | 100% |

The augmented Dickey–Fuller p-values were below 0.001 for both the synthetic training levels and the first differences. The undifferenced candidate had the best ARIMA RMSE on this holdout, while Seasonal Naive had the lowest overall RMSE.

### Local Prometheus holdouts

Read-only evaluation on 2026-12-21 used the contiguous observed metric span from 08:08 to 09:41 UTC after excluding recorded simulation windows. Each result uses three consecutive 15-minute holdouts with expanding chronological training prefixes. The numbers below are RMSE in each metric's configured units.

| Service and metric | Seasonal Naive | ETS | Best ARIMA order and RMSE |
| --- | ---: | ---: | --- |
| Payment CPU percent | 1.2972 | 0.1563 | (1, 1, 1), 0.0158 |
| Payment request duration in seconds | 0.03980 | 0.00134 | (1, 1, 1), 0.00111 |
| Database CPU percent | 5.0003 | 4.8576 | (1, 0, 1), 4.8533 |

The local comparisons cover 45 out-of-sample points per series in one workload. ARIMA remains opt-in. This keeps baseline preferences in the nine default metric configurations while retaining evidence for evaluating an individual metric on additional workloads.

### Forecasting deployment verification

On 2026-12-21, 117 offline tests and all three live Prometheus integration tests passed, along with Ruff, compilation, and Compose configuration validation. The rebuilt worker processed 45 metric pairs and five log services in each of two verified cycles, taking 3.036 and 2.538 seconds. Both cycles published 15 fresh, minute-aligned payment CPU forecasts. The model's training timestamp advanced on the second cycle while its selection timestamp stayed fixed.

## Phase 2 Isolation Forest reliability

The log worker verifies the persisted artifact against its training fingerprint and checksum before reuse. A corrupt or incompatible artifact is rebuilt. The configuration accepts older three- or four-window settings and applies a minimum of five historical windows. Forest fit, scoring, or artifact errors are recorded separately and leave statistical results available. Forest training still uses the existing features, contamination setting, threshold, and historical window policy.

The worker stores Drain3 state and record-to-template assignments in one checkpoint per service. It reuses assignments within the lookback and mines unseen records, including late arrivals. The first run with the new format initializes from the existing Loki lookback because the older miner-only snapshots lack record assignments.

The 123 offline tests and three live Prometheus integration tests passed. Worker regressions cover repeated inputs, restart, late arrivals, warm-up, damaged artifacts, and fit, score, and save failures. An isolated worker processed 22,515 records across all five services against live Loki in 2.68 seconds. A fresh worker repeated the same closed window in 1.96 seconds, with identical model versions and training timestamps and unchanged template checkpoints. The probe used temporary storage and an isolated model registry.

The three detectors' synthetic results above remain the baseline. The archived TraceBench result still lacks its source CSVs for reproduction. Threshold, feature, and training changes require labelled evidence before promotion.

## Phase 2 metric anomaly reliability

Residual interval scores now start at zero at the bound and rise with the excess relative to the directional forecast span. MAD evidence requires five comparable residuals, agrees with the unhealthy direction, and is capped by both the departure from the forecast and the departure from the historical residual median. During warm-up, a large interval breach can still emit an alert, with severity capped at medium.

Scoring uses at most the previous 60 aggregation buckets. It stops at a change in forecast family, a material forecast level change, or a gap of more than two buckets. Recorded simulation failures and affected interpolations stay out of forecast fits and the residual reference distribution. Their observed values remain available for scoring. Predictive degradation warnings require a future prediction interval to reach the configured threshold on its conservative bound.

The controlled regression cases cover both unhealthy directions. The previous implementation alerted on all four tiny-breach cases across empty and flat residual histories. The revised detector alerted on none and retained detection of the large high and low deviations. The labelled synthetic benchmark detected three of three injected metric deviations with zero false positives across 141 normal windows. This small synthetic sample does not estimate a production false-positive rate.

### Final Phase 2 validation

On 2026-12-21, 141 offline tests and all three live Prometheus integration tests passed, along with Ruff, Python compilation, Compose configuration validation, and the warm smoke test. The deployed worker processed all 45 metric pairs and five log services in 4.28 seconds at the pre-injection baseline. It published 15 fresh, aligned forecasts for each metric used in the regression simulations.

| Live simulation | Service and metric | Actual | Forecast | Score | Severity |
| --- | --- | ---: | ---: | ---: | --- |
| SIM-01 | Payment CPU | 94.00% | 25.00% | 1.000 | Critical |
| SIM-02 | Database memory | 83.12% | 46.24% | 0.977 | Critical |

Both anomalies came from the fully contained 11:13–11:14 UTC bucket. Both forecast fits ended at 11:11 UTC, before the simulations started. The verification ended both simulations successfully. Phase 3 covers broader scenario testing and incident attribution.

## Phase 3 incident span validation

The archived SIM-01, SIM-02, and SIM-03 injections each ran for 180 seconds. The earliest labelled SIM-01 and SIM-02 anomalies were 240 seconds apart. The initial total-span setting of 180 seconds covers a full recorded injection while separating those two observations. The labelled anomalies within each archived scenario shared a timestamp, so the archive offers limited evidence for selecting a maximum span for longer incidents. The individual proximity window remains 120 seconds.

Each replay started with its archived baseline incident in a temporary database and submitted the explicitly labelled anomalies using the current correlation engine. SIM-01 and SIM-02 each created a fresh incident for their one labelled anomaly. The four concurrent SIM-03 anomalies formed one new group. All three replays retained the baseline incident's time bounds and anomaly links. SIM-03 had two injected services, so this replay tests grouping boundaries. Regression cases independently cover a single-batch chain and an incident receiving follow-ups across worker cycles.

### Same-service metric grouping

The worker requires close event timestamps and observed increases for two supported same-service pairs. CPU utilisation can corroborate HTTP response duration, and active connections can corroborate HTTP error rate. Group compatibility prevents unrelated metrics from joining through a shared log or dependency edge. Repeated observations can extend an eligible incident. Exact duplicates use the persisted event key, and repeated observations of a single signal do not count as independent evidence for incident creation.

A replay grouped the archived SIM-01 payment CPU and request-duration anomalies and separated the simultaneous SIM-02 payment memory and disk anomalies. The worker tests exercise the same rules for initial grouping and later attachment, including matching-detector inputs, missing evidence, and duplicate events.

### Incident lifecycle and persistence

Before the fix, a resolved incident could acquire an anomaly if the operator changed its status after the worker matched it. A separate anomaly-attachment failure could also leave a committed incident with no linked anomaly. The worker now checks the incident status and update timestamp when saving and claims unassigned anomalies in the same transaction as the incident and service-index updates. Existing associations and operator status history are preserved. If the match changed or another worker already claimed part of the group, the transaction leaves pending anomalies available for the next cycle.

Repository regressions cover all four lifecycle states, resolution and closure during an in-flight match, rollback when attachment fails, and a competing worker claiming the same anomaly. The tests use SQLite and controlled interleavings.
