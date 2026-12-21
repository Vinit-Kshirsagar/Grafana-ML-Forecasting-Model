"""DEPRECATED: retained only to reproduce the repository's historical negative result.

Do not use this script for new claims. Its nrows cap, file-order split, and
message-derived failure labels do not meet the current evaluation protocol.
Use scripts/evaluate_tracebench_scenarios.py instead.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from predictive_observability.domain import utc_now
from predictive_observability.evaluation import classification_metrics

warnings.warn(
    "This legacy evaluator is retained for historical reproduction only; "
    "its protocol is biased and must not be used for new claims.",
    DeprecationWarning,
    stacklevel=2,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_vectors(path: Path, max_rows: int) -> pd.DataFrame:
    frame = pd.read_csv(path, nrows=max_rows, low_memory=False)
    features = frame.drop(columns=frame.columns[0]).apply(pd.to_numeric, errors="coerce").fillna(0)
    if len(features) < 20:
        raise ValueError(f"At least 20 vectors are required in {path}")
    return features.astype(float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--failure", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=Path("reports/tracebench-evaluation.json"))
    args = parser.parse_args()

    normal = load_vectors(args.normal, args.max_rows)
    failure = load_vectors(args.failure, args.max_rows)
    shared_columns = [column for column in normal.columns if column in failure.columns]
    normal = normal[shared_columns]
    failure = failure[shared_columns]
    train_end = int(len(normal) * 0.60)
    validation_end = int(len(normal) * 0.80)
    train = normal.iloc[:train_end]
    validation = normal.iloc[train_end:validation_end]
    normal_test = normal.iloc[validation_end:]
    failure = failure.iloc[: len(normal_test)]
    test = pd.concat([normal_test, failure], ignore_index=True)
    labels = [0] * len(normal_test) + [1] * len(failure)

    model = IsolationForest(n_estimators=150, contamination=0.05, random_state=42, n_jobs=1)
    model.fit(train.to_numpy())
    validation_scores = -model.score_samples(validation.to_numpy())
    threshold = float(np.quantile(validation_scores, 0.95))
    test_scores = -model.score_samples(test.to_numpy())
    predictions = (test_scores >= threshold).astype(int).tolist()
    report = {
        "experiment_timestamp": utc_now().isoformat(),
        "dataset": {
            "name": "HDFS TraceBench preprocessed event-count vectors",
            "normal_file": str(args.normal),
            "failure_file": str(args.failure),
            "normal_sha256": file_sha256(args.normal),
            "failure_sha256": file_sha256(args.failure),
            "max_rows_per_file": args.max_rows,
            "features": len(shared_columns),
        },
        "split": {
            "order": "input file order preserved; no shuffling",
            "train_normal": len(train),
            "validation_normal": len(validation),
            "test_normal": len(normal_test),
            "test_failure": len(failure),
        },
        "model": {
            "algorithm": "IsolationForest",
            "version": "tracebench-isolation-forest-v1",
            "n_estimators": 150,
            "contamination": 0.05,
            "random_state": 42,
            "decision_threshold": threshold,
            "threshold_method": "95th percentile of normal validation anomaly scores",
        },
        "metrics": classification_metrics(labels, predictions),
        "limitations": [
            "Only rows permitted by --max-rows are evaluated.",
            "Failure labels come from the dataset and are not independently re-labelled.",
            "File-order splits are not chronological claims; this is not forecast evaluation.",
            "Results must not be compared directly with production Grafana log-window F1 targets.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
