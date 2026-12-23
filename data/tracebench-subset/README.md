# TraceBench protocol-v2 compact subset

This is a derived, deterministic subset of the supplied TraceBench scenario CSVs. It contains 22 scenario collections and approximately 26 MB of source-derived event rows, plus the event dictionary and collection task-ID files needed for the protocol report. It is not a replacement for the full approximately 5 GB dataset.

The committed `docs/reports/tracebench-subset-evaluation.json` contains five runs, one for each seed `20261221`–`20261225`, using four failure families and four normal scenarios per run. `normal_scenarios_selected` is reported after truncation. The subset builder is `scripts/make_tracebench_subset.py`; the evaluator defaults to this directory.

## Run

From the repository root, with the project environment installed:

```bash
python scripts/evaluate_tracebench_scenarios.py \
  --scenarios 4 --normal-scenarios 4 --max-tasks 30 --seeds 5 \
  --output docs/reports/tracebench-subset-evaluation.json
```

The command defaults to this directory. It runs entirely offline and does not download or rewrite the original dataset.

## Provenance and labels

- Scenario rows were copied without rewriting from the supplied TraceBench `event.csv` files.
- Labels are determined only by collection names: `AN_` and `COM_` are failures; `NM_` is normal.
- `Description` contributes to event-count features, not to the class label.
- Selection and task caps are deterministic for the five protocol seeds `20261221`–`20261225`.
- `manifest.json` records source and subset SHA-256 hashes, source paths, and the protocol command.
- The compact subset is for reproducibility and smoke verification. Headline full-data results are in `docs/reports/tracebench-protocol-v2.json`; compact-subset metrics are a separate provisional experiment and must not be substituted for the full-data table.

Regenerate only when the source files are available:

```bash
python scripts/make_tracebench_subset.py --output data/tracebench-subset
```

The source TraceBench data and LogHub BGL are research datasets with their own attribution and usage terms. Cite TraceBench and LogHub as described in `docs/datasets.md`.