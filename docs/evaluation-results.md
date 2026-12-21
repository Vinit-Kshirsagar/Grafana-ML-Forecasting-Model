# Evaluation Results

This page records the current protocol-v2 experiments. All performance claims below are **provisional** until the complete claim protocol in `docs/testing.md#claim-protocol` is satisfied. Machine-readable reports are committed under `docs/reports/`.

## TraceBench task-level evaluation

Five seeds (`20261221`–`20261225`) evaluated bounded samples from six failure families and six normal scenarios per run, capped at 100 tasks per scenario. Labels come only from collection names: `AN_`/`COM_` = failure and `NM_` = normal. Normal tasks are partitioned by identical-vector hash group. One failure family calibrates the threshold with validation normal tasks; all remaining families form the final test set.

The following metrics are weighted to the collection task prior: **143,556 failures / 370,323 total tasks = 0.38765**. Sampled-prior metrics are retained separately in each detector's `sampled` field. Values are mean ± standard deviation over five runs.

| Detector | AP | F1 | Recall | FPR | Recall @ 1% FPR | Recall @ 5% FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest, event distribution | 0.5946 ± 0.1518 | 0.6299 ± 0.0671 | 0.8826 ± 0.0801 | 0.5872 ± 0.1060 | 0.1191 ± 0.1920 | 0.2003 ± 0.1634 |
| PCA reconstruction, log-scaled counts | 0.6112 ± 0.1908 | 0.5367 ± 0.1113 | 0.7688 ± 0.1378 | 0.7240 ± 0.2649 | 0.3414 ± 0.1806 | 0.3548 ± 0.1935 |
| Isolation Forest, log-scaled counts | 0.5000 ± 0.1361 | 0.5894 ± 0.0503 | 0.8129 ± 0.1076 | 0.6102 ± 0.2038 | 0.0323 ± 0.0457 | 0.1137 ± 0.1807 |
| PCA reconstruction, event distribution | 0.5483 ± 0.1700 | 0.5338 ± 0.0788 | 0.8414 ± 0.0991 | 0.8467 ± 0.1913 | 0.2690 ± 0.1658 | 0.3228 ± 0.1735 |

The normal-only 95th-percentile baseline is included in the same report. Thresholds use max F1 on validation normal plus one calibration family; the threshold never sees final test failures. Reports include duplicate-vector counts, largest hash groups, per-collection task counts and error-description shares, event-dictionary hash, and every individual seed.

**Interpretation:** calibrated F1 is below 0.80 and FPR is high. The PRD experimental log F1 target is not established. The earlier F1 0.8061 result was biased by message-derived labels and duplicate/task overlap and has been withdrawn. The old bounded zero-F1 experiment remains a historical negative finding, not a current model result.

## BGL window-level evaluation

BGL was acquired with `scripts/fetch_datasets.py bgl-full` and verified against the published archive MD5. The evaluator uses a bounded 1,000,000-line prefix, 100-line windows, a chronological 40/20/40 split, and a train-only Drain3 snapshot restored for non-mutating calibration/test parsing. Five model seeds share the same preparation pass.

The test block contains **3,898 normal** and **102 failure** windows (sampled prior **0.0255**). The bounded prefix contains **2,673 / 10,000** failure windows (natural prefix prior **0.2673**). The table below is weighted to that prefix prior.

| Detector | AP | F1 | Recall @ 1% FPR | Recall @ 5% FPR |
| --- | ---: | ---: | ---: | ---: |
| Static error-count baseline | 0.7131 ± 0.0000 | 0.6184 ± 0.0000 | 0.3039 ± 0.0000 | 0.7157 ± 0.0000 |
| PCA reconstruction, base + transitions | 0.7092 ± 0.0000 | 0.5390 ± 0.0000 | 0.5098 ± 0.0000 | 0.5392 ± 0.0000 |
| PCA reconstruction, base | 0.5996 ± 0.0000 | 0.6058 ± 0.0000 | 0.2157 ± 0.0000 | 0.2157 ± 0.0000 |
| Isolation Forest, base | 0.3631 ± 0.0048 | 0.5035 ± 0.0038 | 0.2098 ± 0.0159 | 0.2098 ± 0.0159 |
| Isolation Forest, base + transitions | 0.4491 ± 0.0524 | 0.5691 ± 0.0113 | 0.1941 ± 0.0096 | 0.2039 ± 0.0096 |

BGL alert regimes are highly non-stationary, so the chronological split is not i.i.d. The train/calibration/test prior differences are part of the result, not a reason to discard them. The transition ablation is reported on the same split. These results do not establish the PRD log F1 target.

## Synthetic workload

Fixed seed `20261218`. The synthetic workload is reproducible but deliberately simple; it is not production evidence.

| Experiment | Result |
| --- | --- |
| Static error-count baseline | Precision 0.9804, recall 1.0, F1 0.9901, FPR 0.01 |
| Robust log statistics | Precision 0.5155, recall 1.0, F1 0.6803, FPR 0.47 |
| Log Isolation Forest | Precision 0.7692, recall 1.0, F1 0.8696, FPR 0.15 |
| Seasonal-naive forecast (144-point holdout) | MAE 2.6662, RMSE 2.9083, conformal coverage 0.92361, mean width 8.3024 |
| ETS forecast (144-point holdout) | MAE 25.0453, RMSE 26.7224, conformal coverage 0.92361, mean width 56.3050 |
| Static metric anomaly threshold | F1 0.0 (missed injected deviations) |
| Fixed 0.72 residual threshold | F1 0.9412 on the synthetic injected set |
| Calibrated 0.7330804636538342 threshold | Held-out F1 0.8889, calibration F1 1.0 |
| Temporal-only correlation | Pair precision 0.75, pair recall 1.0 |
| Dependency/cross-signal correlation | Pair precision/recall 1.0; duplicate alert reduction 0.60 |

The static log baseline outperformed the ML candidates on this simple error-spike workload. This is a useful baseline result, not evidence of ML superiority. Small synthetic counts and separability make these F1 values unrepresentative of production.

## Forecast intervals

Seasonal Naive and ETS use rolling-origin, horizon-specific split-conformal calibration. Calibration uses up to 24 origins, only out-of-sample h-step residuals, and a bounded trailing fit window. The 15-step backtest has 16 test origins:

- Marginal coverage: **0.98125** at nominal 0.95
- Mean interval width: **10.1419**
- Per-horizon coverage ranges from **0.90625** to **1.0**; the complete vector is committed in `docs/reports/synthetic-evaluation.json`
- Injected-incident coverage: **0.01042**

The incident result is expected: conformal exchangeability does not hold for injected faults. Coverage is an ordinary-traffic property, not a promise that incident values stay inside the band. Longer 144-point holdouts are reported separately and are not substituted for per-horizon coverage.

## Correlation and probable cause

The offline benchmark replays all ten configured scenarios five times each with jittered timestamps:

- Top-1 probable-cause accuracy: **1.0**
- Configured-signal anomaly recall: **0.9333**
- Duplicate-incident rate: **0.30**
- Exactly-one-target-incident rate: **0.70**

The one-at-a-time ±0.15 sensitivity table reduces top-1 accuracy to **0.80** for timing −0.15, dependency +0.15, and signal-diversity −0.15. Duplicate rate stays **0.30**. Therefore the hand-set weights are not claimed to be universally robust. This is an offline replay, not the live reset/injection benchmark required for a PRD grouping claim.

## Verification and remaining work

Offline pytest, Ruff, Python compilation, and `ty check src tests` pass in the final verification run. Three live Prometheus integration tests are opt-in and require a running Compose deployment. The stack must be rebuilt and smoke-tested after these changes before any new live claim.

The remaining acceptance gap is a full live ten-scenario, five-repeat reset/injection benchmark with stored ground truth, plus independent operational workloads. Until that evidence exists, the PRD log F1, metric F1, and incident-grouping targets remain unproven.

## Historical archive

The earlier bounded TraceBench result used first-row subsets and a normal-only threshold: TP 0, TN 176, FP 24, FN 200, F1 0.0, FPR 0.12. Its source hashes are recorded in `reports/tracebench-evaluation.json` where retained locally. The old evaluator is now `scripts/archive/evaluate_tracebench_legacy.py` and must not be used for new claims.