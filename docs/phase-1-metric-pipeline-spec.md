# Phase 1 Metric Pipeline Reliability Specification

**Implemented and validated for metric ingestion.** The local evidence below includes the deployed worker and its forecast output.

This specification covers the current unit in Phase 1 — Data & Pipeline Reliability. [Developer B reliability roadmap](implementation-roadmap.md#developer-b-reliability-roadmap)

## Scope and baseline

The first implementation unit covers UTC query alignment, missing windows, and duplicate, out-of-order, or multi-series Prometheus results. These changes give forecasting and anomaly detection a validated time series. [PRD FR-008](prd.md#fr-008-data-quality-validation), [PRD FR-013](prd.md#fr-013-historical-metric-retrieval)

| Path and entry point | Behavior before Unit 1 |
| --- | --- |
| [pipeline.py](../src/predictive_observability/pipeline.py), `IntelligencePipeline._run_one_metric` | Subtracts one microsecond from the completed-window boundary, then uses that shifted time to calculate both query bounds. The first evaluation can fall in the preceding bucket. |
| [adapters.py](../src/predictive_observability/adapters.py), `PrometheusAdapter.query_metrics` | Flattens all returned series and sorts the points. This hides response ordering problems, preserves duplicate timestamps, and lets multiple label sets reach the same aggregate. Invalid samples are skipped silently. |
| [forecasting.py](../src/predictive_observability/forecasting.py), `preprocess_metric_points` | Groups by floored timestamp, limits interpolation to the first three positions of each internal gap, then drops remaining missing rows. A local fixture with observations at 00:00 and 00:05 produced values at 00:01–00:03 and omitted 00:04. |
| [pipeline.py](../src/predictive_observability/pipeline.py), `_run_one_metric`, `_backtest_latest`, and `run_metric_pipeline` | Uses row count and the last available row for inference. It can pass a compressed series to the models or score an older bucket when the latest bucket is absent. The per-service/metric loop already isolates exceptions. |

The baseline was **65 tests passed** with one Starlette TestClient deprecation warning. Ruff, Python compilation, and Compose configuration validation passed. The baseline covered offline checks and Compose configuration.

## Expected behavior

### 1. Use a stable UTC evaluation grid

- Normalize the cycle timestamp with `ensure_utc`. Let `B` be that timestamp floored to the configured aggregation interval `A`, using the Unix epoch as the origin. Use only complete buckets in `[H, B)`, where `H = B - floor(history_hours × 3600 / A) × A`.
- Let `S` be `query_step_seconds`. Send the first epoch-aligned multiple of `S` at or after `H` and the last multiple strictly before `B` as the inclusive query start and end. Use whole Unix seconds. This keeps overlapping evaluations stable when `S` and `A` do not divide evenly. If there is no evaluation instant, use an empty response locally. [Prometheus 3.1 range-query API](https://prometheus.io/docs/prometheus/3.1/querying/api/#range-queries)
- Take the left edge as the bucket timestamp. With 60-second buckets, a 15-second query step, a 24-hour lookback, and cycle time `2026-01-02 12:00:37Z`, query from `2026-01-01 12:00:00Z` through `2026-01-02 11:59:45Z`. The latest complete bucket is labelled `11:59:00Z`, and an eligible series' first forecast is for `12:00:00Z`. A cycle exactly at `12:00:00Z` uses the same bounds.
- “Observed” means a finite scalar value that Prometheus returned at an evaluation instant. A selector can reuse a recent scrape within its lookback period. The unit tests ingestion gaps in the returned evaluations and leaves scrape-freshness policy to the Prometheus resilience follow-up. [Prometheus 3.1 staleness behavior](https://prometheus.io/docs/prometheus/3.1/querying/basics/#staleness)

### 2. Validate Prometheus results before aggregation

Apply the following in `PrometheusAdapter.query_metrics`. Keep its `list[MetricPoint]` return contract and the existing `MetricSource` signature.

| Response or sample condition | Required behavior |
| --- | --- |
| Valid matrix with zero entries | Return an empty list. The worker still builds the expected bucket grid. |
| Valid matrix with two or more entries | Reject the response for that service/metric before inspecting individual values. This includes disjoint timestamps, entries with identical labels, and entries with no valid samples. Fix an intentional fan-out by expressing the reduction in PromQL. |
| Invalid response envelope, unexpected result type, or failed HTTP request | Fail the current service/metric through the existing exception path. |
| Malformed scalar pair, unsupported sample type, invalid or non-finite value/timestamp, timestamp outside the requested bounds, or timestamp off the requested step | Drop the sample and count it as invalid. A Prometheus sample timestamp must be usable as Unix seconds on the requested grid. |
| Valid timestamps move backwards in response order | Count each strict regression against the previous valid row before sorting. Return accepted samples in ascending UTC order. |
| Same exact UTC timestamp within a series | Retain one row if all valid numeric values agree. If valid values disagree, discard every row at that timestamp and keep the rest of the series. Count surplus rows and conflicting timestamps separately. |
| Distinct query instants inside the same bucket | Keep each accepted instant and aggregate their values using the existing mean. |

Log one summary per affected query with the service, metric, and nonzero counts for invalid samples, order regressions, surplus duplicate rows, or conflicting timestamps. On collision, include the returned series count in the exception reported by `run_metric_pipeline`. Use the existing failure counter for rejected responses and keep unrelated service/metric pairs running.

### 3. Preserve gaps and gate inference on usable history

- Give `preprocess_metric_points` explicit aligned bounds from the worker. For a bounded call, return one row per bucket in `[H, B)`, including leading and trailing gaps and an entirely empty response. Preserve the `timestamp`, `value`, and `imputed` columns and the existing call form for unbounded callers. Unbounded calls use the first through last observed buckets, or return an empty frame for empty input.
- Use three row states. Observed rows have a finite value and `imputed=False`. Linearly interpolate an entire internal run of **one to three** empty buckets when observed values bound both ends, and mark filled rows `imputed=True`. Longer runs and unbounded gaps stay `NaN` with `imputed=False`. For example, observations of 10 at 00:00 and 20 at 00:05 leave all four intervening buckets missing.
- In `_run_one_metric`, require the bucket at `B - A` to be observed. Use the contiguous finite suffix ending at that bucket, starting after the last unfilled gap if there is one. Require at least `min_metric_samples` observed buckets within the suffix and at least five total rows. Five gives the existing model-selection split at least three training rows and two validation rows. Short fills may supply context within the suffix, while the observed count controls eligibility.
- If the gate fails, skip residual lookup and scoring, model fitting and selection, forecast writes, and predictive degradation for that pair on that cycle. Keep prior stored results. When eligible, give the existing backtest and model manager equal-length, finite, cadence-aligned arrays. The holdout and residual actual use the observed latest bucket.
- Record observed, imputed, and missing bucket counts and an eligibility reason when inference is skipped. Continue feeding the existing `DATA_AVAILABILITY` gauge the count of finite aligned rows so materialized missing buckets do not inflate it. The per-metric label change is a follow-up. `PROCESSED` continues to count points returned by the adapter.

## Implementation boundaries

| Change | Location |
| --- | --- |
| Query bounds, quality and eligibility logging, and model input selection | `pipeline.py`, within `_load_metric_history`, `_run_one_metric`, and the existing `run_metric_pipeline` failure handling |
| Response cardinality, scalar parsing, ordering, and duplicates | `adapters.py`, within `PrometheusAdapter.query_metrics` |
| Dense index and whole-run interpolation | `forecasting.py`, within `preprocess_metric_points` |
| Regression tests and the opt-in live entry point | `tests/test_adapters.py`, `tests/test_forecasting.py`, `tests/test_pipeline.py`, and `tests/test_metric_pipeline_integration.py` |

Use the existing `aggregation_seconds`, `history_hours`, `query_step_seconds`, and `min_metric_samples` settings. [config.py](../src/predictive_observability/config.py), [services.yaml](../config/services.yaml)

## Verification

| ID | Target | Pass condition |
| --- | --- | --- |
| P1-01 | Pipeline and adapter | Assert the exact HTTP bounds and step in the example. Cover an exact boundary, a partial minute, UTC-equivalent input with a non-UTC offset, and 30-second buckets with an 11-second step across adjacent cycles. Assert stable evaluation instants in the overlap and bounds inside the completed history. |
| P1-02 | Adapter | Feed a shuffled single series with repeated equal values, conflicting values in both orders, malformed rows, NaN/Inf, and off-grid or out-of-range timestamps. Assert the sorted unique output, equal-value deduplication, conflict removal, and diagnostic counts. Use in-range timestamps in the existing non-finite fixture. |
| P1-03 | Adapter and pipeline | Test zero series, overlapping and disjoint multi-series results, repeated label sets, a second invalid-only entry, malformed envelopes, HTTP 503, and HTTP timeout. A rejected pair writes no residual, forecast, or model, increments its failure counter once, and leaves a healthy neighboring metric able to finish. |
| P1-04 | Preprocessing | Check mean for distinct instants in one bucket, exact row count and cadence across the requested span, linear fills for runs of lengths 1 and 3, and all-NaN values for lengths 4 and above. Cover leading, trailing, empty, and unbounded input. |
| P1-05 | Pipeline and repository | With a missing latest bucket, preseed a stored forecast and verify zero new residuals, forecasts, or model updates. A 1,440-row frame with five observations fails the default observed minimum. After a long gap, five observed rows in the current suffix skip inference and six resume it. Check that the backtest and model inputs contain only the contiguous suffix, that eligibility excludes imputed rows from the observed count, and that the first forecast follows the latest bucket by exactly one interval. |
| P1-06 | Live Docker Prometheus | Run the real adapter and pipeline against the running Compose endpoint with temporary SQLite/model paths. Confirm alignment and persistence for a configured single-series metric, preserve a controlled gap, and reject a real multi-series query while a healthy metric completes. |
| P1-07 | Deployed worker and regression suite | Pass the full offline suite, Ruff, compilation, Compose config, and the warm smoke test. Confirm fresh aligned forecasts from the deployed worker. Three consecutive warmed worker cycles each finish within `PROCESSING_INTERVAL_SECONDS` (60 seconds by default) under the default five-service, nine-metric load. |

Use HTTPX mock transport for malformed responses and duplicates. For P1-06, use the existing `integration` marker and require an opt-in `PHASE1_PROMETHEUS_URL`. Wait for at least 11 complete buckets with the selected metric available. Apply `and on() (vector(time()) < gap_start or vector(time()) >= gap_end)` to the selector in a test configuration copy, substituting epoch seconds four bucket intervals apart. Leave at least one observed bucket before the gap and six after it. Verify the four missing rows and assert recovery using the observed suffix. For the collision, use a selector matching two healthy demo services in the same configuration copy.

For P1-07, check that deployed forecasts were generated after the test started. Sample the worker's internal `/health` endpoint on port 8001 from the Compose network to capture distinct `started_at` and `finished_at` pairs.

Verification commands after rebuilding the local worker.

```bash
.venv/bin/python -m pytest -m 'not integration'
.venv/bin/ruff check .
.venv/bin/python -m compileall -q src tests scripts
docker compose --env-file .env.example config --quiet
PHASE1_PROMETHEUS_URL=http://127.0.0.1:9090 .venv/bin/python -m pytest -m integration tests/test_metric_pipeline_integration.py
.venv/bin/python scripts/smoke_test.py --require-ml --timeout 600
```

Developer B owns fixtures and the offline run. A peer reviews the query and gating decisions and reproduces the live run on a warmed stack. Run the focused unit cases first to catch data corruption before spending time on live checks. Estimate three hours for P1-01 through P1-05, two hours for Docker setup and P1-06 through P1-07, one hour for independent review, and a two-hour buffer for fixes and reruns. Stack warm-up can overlap the offline checks. The unit is accepted when P1-01 through P1-07 pass, timing and integration evidence are captured, and no open defect can shift, fabricate, merge, or silently drop time-series observations.

### Local validation results

On 2026-12-21, 94 offline tests and both live Prometheus tests passed, along with Ruff, Python compilation, Compose configuration validation, and the warm smoke test. The rebuilt worker processed 45 service/metric pairs per cycle. The forecast API returned 15 new payment-service CPU forecasts at one-minute intervals beginning at 08:56 UTC, the completed-history boundary for the third cycle.

| Cycle start (UTC) | Elapsed time | Metric pairs processed |
| --- | --- | --- |
| 08:54:03 | 21.121 s | 45 |
| 08:55:24 | 21.168 s | 45 |
| 08:56:45 | 21.229 s | 45 |

The 60-second processing budget was met on all three cycles. Loki range queries timed out during this run. The previous application image reproduced the same 24-hour Loki query timeout after 20.02 seconds. These timings therefore cover metric processing with a log query timeout. Healthy combined log and metric throughput still needs validation.

## Phase 1 follow-up units

### Unit 2 — Per-metric aggregation and request duration

Set `aggregation` on a metric to `mean`, `min`, `max`, `sum`, `count`, `last`, `p50`, `p90`, `p95`, or `p99`. Omitted settings default to `mean`. Count and percentile operations use the scalar evaluation samples in each bucket. Use a histogram query when the desired percentile is across individual requests.

The worker and the system overview use the ratio of the one-minute rates of the duration histogram's sum and count, combined by service. With zero requests the query emits no latency sample. The worker selects the latest available rolling estimate in each completed bucket and applies Unit 1's gap rules. Synthetic services record one histogram observation per simulated request, so the histogram count follows the simulated request count. [Prometheus histogram guidance](https://prometheus.io/docs/practices/histograms/#count-and-sum-of-observations)

Validation passed with 108 offline tests, three live Prometheus integration tests, Ruff, Python compilation, and Compose configuration validation. Promtool returned 1.2 seconds for two instances with unequal request rates and no sample for a service with zero requests.

### Units 3 and 4 — Resilience and telemetry

Prometheus retries transient network failures, timeouts, and HTTP 500, 502, 503, and 504. It uses exponential backoff, at most three attempts by default, and a per-query budget capped at half the worker interval divided by the number of configured service/metric pairs. The budget limits retry scheduling and caps HTTPX I/O timeouts and the Prometheus server's evaluation timeout. The offline failure test simulated 44 timed-out metric pairs and verified that the final healthy pair still completed.

Model Health exposes separate log windows and per-metric availability, invalid and duplicate samples, order regressions, observed/missing/imputed buckets, and inference eligibility and skip reasons. Sample issue counters count occurrences in each query result, so overlapping queries can count an issue again. Bucket gauges show the current queried history.

### Final Phase 1 validation

On 2026-12-21, 113 offline tests, three live Prometheus integration tests, Ruff, Python compilation, Compose configuration validation, and the warmed smoke test passed. The deployed worker used the `last` latency aggregation and generated 15 fresh one-minute forecasts each for payment-service CPU and request duration. Running Grafana showed the matching latency query and the updated Model Health panels.

Broad Loki queries with 10,000-entry pages timed out in local probes. With 3,000-entry pages, the existing adapter returned 16,949 records across the unchanged 24-hour query range in 1.24 seconds. The deployed configuration uses the smaller page size.

| Start (UTC) | Elapsed time | Metric pairs | Log services |
| --- | --- | --- | --- |
| 09:29:15 | 3.034 s | 45 | 5 |
| 09:30:18 | 2.976 s | 45 | 5 |
| 09:31:21 | 3.005 s | 45 | 5 |

These three consecutive healthy cycles met the 60-second budget. Use the verified metric inputs as the baseline for Phase 2 — ML & Anomaly Detection. [Phase 2 roadmap](implementation-roadmap.md#phase-2--ml--anomaly-detection-reliability)
