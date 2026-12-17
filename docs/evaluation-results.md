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

## Acceptance interpretation

These experiments verify reproducibility and expose model limitations; they do not establish the PRD's production F1, latency, or forecast-improvement targets. Controlled live-stack scenarios and independent labelled workloads are still required. Scores and probable-cause confidence remain non-calibrated heuristics.
