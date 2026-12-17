# Dataset Management

The `data/` directory is intentionally excluded from Git because the supplied TraceBench files occupy approximately 5 GB. The Docker image excludes it as well. No dataset is required for the live synthetic demonstration or offline unit tests.

## Supplied local data

This development workspace contains HDFS TraceBench raw scenario CSVs and preprocessed normal/failure event-count vectors. Preserve these files; do not run the legacy `data/preprocessed/data_process.py` unless you intentionally need to regenerate them. It has hard-coded relative paths and overwrites preprocessed outputs.

Dataset background and citation: https://mtracer.github.io/TraceBench

## Reproduce the bounded evaluation

Place files at these paths (or pass different `--normal`/`--failure` paths):

- `data/preprocessed/normal_trace.csv`
- `data/preprocessed/failure_trace.csv`

Then run:

```bash
python scripts/evaluate_tracebench.py \
  --normal data/preprocessed/normal_trace.csv \
  --failure data/preprocessed/failure_trace.csv \
  --max-rows 3000 --output reports/tracebench-evaluation.json
```

The report hashes the complete input files even when only a bounded row subset is evaluated, making the exact source data identifiable without committing it.

## Additional PRD datasets

- LogHub (HDFS, BGL): https://github.com/logpai/loghub
- Numenta Anomaly Benchmark: https://github.com/numenta/NAB

Download public datasets into ignored `data/` subdirectories and convert them to the documented CSV schemas using the CSV adapters. Forecast evaluation requires chronological timestamps and chronological train/validation/test splits. NAB is useful for streaming anomaly benchmarks but is not a substitute for forecast-accuracy evaluation.

Keep reports with dataset name/version/hash, split, row limits, configuration, metrics, artifact version, experiment timestamp, and limitations. Do not commit credentials, production logs, or sensitive telemetry under `data/`.
