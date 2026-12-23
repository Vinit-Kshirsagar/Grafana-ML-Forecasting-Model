# Dataset Management

The `data/` directory is intentionally excluded from Git because the supplied TraceBench files occupy approximately 5 GB. The Docker image excludes it as well. No dataset is required for the live synthetic demonstration or offline unit tests; dataset-dependent tests skip when the required files are absent.

## Supplied local TraceBench data

This development workspace contains HDFS TraceBench raw scenario CSVs and preprocessed normal/failure event-count vectors. Preserve these files; do not run the legacy `data/preprocessed/data_process.py` unless you intentionally need to regenerate them. It has hard-coded relative paths and overwrites preprocessed outputs.

Dataset background and citation: https://mtracer.github.io/TraceBench

The protocol-v2 evaluator reconstructs event-count vectors from raw scenario CSVs and labels tasks only from collection names:

- `NM_`: normal
- `AN_` and `COM_`: failure

The `Description` column contributes only to the event-count feature vector. Error-description share is retained as a diagnostic, never as the class label. Natural prior metadata comes from `normal_taskId.json` and `failure_taskId.json`, which contain unique task IDs rather than message-filtered subsets.

Required paths for the full task-level report:

- `data/tracebench/*/event.csv`
- `data/preprocessed/eventId.json`
- `data/preprocessed/normal_taskId.json`
- `data/preprocessed/failure_taskId.json`

Run the full experiment when those supplied files are available:

```bash
python scripts/evaluate_tracebench_scenarios.py \
  --data-dir data/tracebench \
  --event-keys data/preprocessed/eventId.json \
  --scenarios 6 --normal-scenarios 6 --max-tasks 100 --seeds 5 \
  --output docs/reports/tracebench-protocol-v2.json
```

For a clean clone with no supplied data, run the committed compact subset instead. It is approximately 26 MB and includes 22 scenario collections plus the required event dictionary and task-ID metadata:

```bash
python scripts/evaluate_tracebench_scenarios.py --seeds 5 \
  --output docs/reports/tracebench-subset-evaluation.json
```

The defaults point to `data/tracebench-subset/`. The compact subset is a deterministic derived artifact for reproducibility and smoke testing; its metrics are a separate provisional experiment and do not replace the full-data report. Its manifest records source and subset hashes and the regeneration command.

The old bounded evaluator is retained only as `scripts/archive/evaluate_tracebench_legacy.py` for reproducing a historical negative result. It has a documented deprecation warning and must not be used for new claims.

## BGL acquisition and evaluation

BGL comes from LogHub via Zenodo. The acquisition command downloads the archive, verifies its published MD5 checksum, and extracts `BGL.log` into the ignored `data/bgl/` directory:

```bash
python scripts/fetch_datasets.py bgl-full --data-dir data
```

The full source archive is approximately 57.5 MB. A manifest records the URL, checksum, byte count, and extraction path. The raw log and archive are never rewritten or regenerated.

Evaluate a bounded, chronological 1,000,000-line prefix in 100-line windows:

```bash
python scripts/evaluate_bgl.py --max-lines 1000000 --seeds 5 \
  --output docs/reports/bgl-evaluation.json
```

The evaluator uses the supplied BGL `Label` field, with any alert-labelled line making its window a failure. The `Level` field supplies severity; keyword inference is only a fallback when no explicit level exists. Templates are fitted on training windows only and parsed without learning on calibration/test windows. The 40/20/40 chronological split is intentionally non-i.i.d. because BGL alert regimes change substantially over time; this limitation is part of the report.

## Additional PRD datasets

- LogHub (HDFS, BGL): https://github.com/logpai/loghub
- Numenta Anomaly Benchmark: https://github.com/numenta/NAB

Download public datasets into ignored `data/` subdirectories and convert them to the documented CSV schemas using the CSV adapters. Forecast evaluation requires chronological timestamps and chronological train/validation/test splits. NAB is useful for streaming anomaly benchmarks but is not a substitute for forecast-accuracy evaluation.

Keep reports with dataset name/version/hash, split, row limits, configuration, metrics, artifact version, experiment timestamp, and limitations. Published claim artifacts belong under `docs/reports/`; do not commit credentials, production logs, or sensitive telemetry under `data/`.