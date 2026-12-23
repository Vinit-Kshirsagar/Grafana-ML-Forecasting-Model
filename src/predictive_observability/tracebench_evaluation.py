"""Protocol-v2 scenario-aware evaluation for HDFS TraceBench event-count vectors."""

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from predictive_observability.domain import utc_now
from predictive_observability.evaluation import classification_metrics, classification_report

EventKey = tuple[str, str]

_DIGITS = re.compile(r"[0-9][^a-z^/]*")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def event_key(operation: str, description: str) -> EventKey:
    return operation, _DIGITS.sub("", description.lower())


def failure_family(scenario: str) -> str:
    """Group parameter variations while preserving distinct failure mechanisms."""
    if scenario.startswith("COM_"):
        return "COM_Mul_AA"
    parts = scenario.split("_")
    if len(parts) < 3 or parts[0] != "AN" or parts[1] not in {"Data", "Net", "Proc", "Sys"}:
        raise ValueError(f"Unrecognised failure scenario: {scenario}")
    family = "_".join(parts[:3])
    if family == "AN_Net_slowHDFS":
        return "AN_Net_slowHDFS_rpc" if parts[3].startswith("rpc") else "AN_Net_slowHDFS"
    return family


def load_event_keys(path: Path) -> list[EventKey]:
    """Read the supplied [(operation+description, event_id), ...] dictionary."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    keys = []
    for entry in entries:
        if len(entry) != 2:
            raise ValueError(f"Unexpected event dictionary entry in {path}: {entry}")
        event_name, _event_id = entry
        operation, separator, description = event_name.partition("+")
        if not separator:
            raise ValueError(f"Event name has no operation/description separator: {event_name}")
        keys.append((operation, description))
    return keys


def load_trace_vector(
    path: Path,
    key_to_index: dict[EventKey, int],
    *,
    scenario: str,
    label: Literal["normal", "failure"],
) -> dict[str, Any]:
    """Build event counts and label only from the collection name, not message text."""
    task_names: list[str] = []
    task_index: dict[str, int] = {}
    vectors: list[np.ndarray] = []
    error_task_ids: set[str] = set()
    event_rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        expected_header = [
            "TaskID",
            "TID",
            "OpName",
            "StartTime",
            "EndTime",
            "HostAddress",
            "HostName",
            "Agent",
            "Description",
        ]
        if header != expected_header:
            raise ValueError(f"Unexpected TraceBench event header in {path}: {header}")
        for row in reader:
            if len(row) < 9:
                raise ValueError(f"Unexpected TraceBench event row in {path}: {row}")
            task, operation, description = row[0], row[2], row[8]
            if not task or not operation or not description:
                raise ValueError(f"Missing required TraceBench field in {path}: {row}")
            if task not in task_index:
                task_index[task] = len(task_names)
                task_names.append(task)
                vectors.append(np.zeros(len(key_to_index), dtype=np.float32))
            index = key_to_index.get(event_key(operation, description))
            if index is None:
                raise ValueError(f"Event from {path} is absent from the supplied dictionary")
            vectors[task_index[task]][index] += 1
            event_rows += 1
            if "success:" not in description.lower() and "a user task" not in description.lower():
                error_task_ids.add(task)
    if not task_names:
        raise ValueError(f"No tasks found in {path}")
    matrix = np.asarray(vectors, dtype=np.float32).reshape(len(task_names), len(key_to_index))
    return {
        "scenario": scenario,
        "label": label,
        "vectors": matrix,
        "task_ids": task_names,
        "event_rows": event_rows,
        "error_description_task_share": len(error_task_ids) / len(task_names),
        "label_source": "collection_name",
    }


def natural_collection_prior(event_keys_path: Path) -> dict[str, Any]:
    """Read collection-level task counts without using message-derived labels."""
    directory = event_keys_path.parent
    normal_path = directory / "normal_taskId.json"
    failure_path = directory / "failure_taskId.json"
    if not normal_path.exists() or not failure_path.exists():
        return {}
    normal = json.loads(normal_path.read_text(encoding="utf-8"))
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    normal_count = len({entry[0] for entry in normal})
    failure_count = len({entry[0] for entry in failure})
    return {
        "natural_normal_tasks": normal_count,
        "natural_failure_tasks": failure_count,
        "natural_positive_prior": failure_count / (normal_count + failure_count),
        "natural_prior_source": "TraceBench collection taskId files",
    }


def collect_tracebench(
    dataset_dir: Path,
    event_keys_path: Path,
    *,
    seed: int,
    max_scenarios: int,
    max_normal_scenarios: int | None = None,
    max_tasks_per_scenario: int = 100,
    failure_families: set[str] | None = None,
    normal_scenarios: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    keys = load_event_keys(event_keys_path)
    key_to_index = {key: index for index, key in enumerate(keys)}
    rng = np.random.default_rng(seed)
    candidates = sorted(
        path.parent
        for path in dataset_dir.glob("*/event.csv")
        if path.parent.name.startswith(("AN_", "COM_"))
    )
    families = sorted({failure_family(path.name) for path in candidates})
    if failure_families:
        unknown = failure_families - set(families)
        if unknown:
            raise ValueError(f"Unknown failure families: {sorted(unknown)}")
        families = [family for family in families if family in failure_families]
    rng.shuffle(families)
    families = families[:max_scenarios]
    groups = []
    for family in families:
        scenarios = [path for path in candidates if failure_family(path.name) == family]
        scenario = scenarios[rng.integers(len(scenarios))]
        group = load_trace_vector(
            scenario / "event.csv", key_to_index, scenario=scenario.name, label="failure"
        )
        if len(group["vectors"]) > max_tasks_per_scenario:
            indices = rng.choice(len(group["vectors"]), size=max_tasks_per_scenario, replace=False)
            group["vectors"] = group["vectors"][indices]
            group["task_ids"] = [group["task_ids"][index] for index in indices]
        groups.append(group)

    normal_candidates = sorted(path.parent for path in dataset_dir.glob("NM_*/event.csv"))
    if max_normal_scenarios is not None:
        normal_candidates = normal_candidates[:max_normal_scenarios]
    if normal_scenarios:
        unknown = normal_scenarios - {path.name for path in normal_candidates}
        if unknown:
            raise ValueError(f"Unknown normal scenarios: {sorted(unknown)}")
        normal_candidates = [path for path in normal_candidates if path.name in normal_scenarios]
    normal_groups = []
    for scenario in normal_candidates:
        group = load_trace_vector(
            scenario / "event.csv", key_to_index, scenario=scenario.name, label="normal"
        )
        if len(group["vectors"]) >= 20:
            if len(group["vectors"]) > max_tasks_per_scenario:
                indices = rng.choice(
                    len(group["vectors"]), size=max_tasks_per_scenario, replace=False
                )
                group["vectors"] = group["vectors"][indices]
                group["task_ids"] = [group["task_ids"][index] for index in indices]
            normal_groups.append(group)
    metadata = {
        "failure_families_available": len({failure_family(path.name) for path in candidates}),
        "normal_scenarios_available": len(normal_candidates),
        "failure_families_selected": families,
        "normal_scenarios_selected": len(normal_groups),
        "max_tasks_per_scenario": max_tasks_per_scenario,
        "event_features": len(keys),
        "event_dictionary_sha256": file_sha256(event_keys_path),
        **natural_collection_prior(event_keys_path),
    }
    return normal_groups + groups, metadata


def split_normal_tasks(
    groups: list[dict[str, Any]], seed: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Keep every identical vector in one partition, regardless of its collection."""
    grouped: dict[bytes, list[tuple[str, np.ndarray]]] = {}
    for group in groups:
        if group["label"] != "normal":
            continue
        for vector in group["vectors"]:
            key = np.ascontiguousarray(vector, dtype=np.float32).tobytes()
            grouped.setdefault(key, []).append((group["scenario"], vector))
    rng = np.random.default_rng(seed)
    keys = sorted(grouped, key=lambda key: hashlib.sha256(key).hexdigest())
    rng.shuffle(keys)
    train, validation, test = [], [], []
    total = sum(len(grouped[key]) for key in keys)
    for index, key in enumerate(keys):
        destination = train if index % 5 < 3 else validation if index % 5 == 3 else test
        destination.extend(vector for _scenario, vector in grouped[key])
    if len(train) < 3 or not validation or not test:
        raise ValueError("Hash-group split leaves an empty or undersized partition")
    diagnostics = {
        "unique_normal_vectors": len(keys),
        "duplicate_normal_vectors": total - len(keys),
        "largest_hash_group": max((len(grouped[key]) for key in keys), default=0),
        "normal_task_count": total,
        "split_unit": "identical_vector_hash_group",
    }
    for first_name, first in (("train", train), ("validation", validation), ("test", test)):
        for second_name, second in (("train", train), ("validation", validation), ("test", test)):
            if first_name >= second_name:
                continue
            overlap = {
                np.ascontiguousarray(vector, dtype=np.float32).tobytes() for vector in first
            } & {np.ascontiguousarray(vector, dtype=np.float32).tobytes() for vector in second}
            if overlap:
                raise AssertionError(f"Identical vectors leaked from {first_name} to {second_name}")
    return {
        name: np.stack(parts) if parts else np.empty((0, 0), dtype=np.float32)
        for name, parts in (("train", train), ("validation", validation), ("test", test))
    }, diagnostics


def scenario_aware_split(
    groups: list[dict[str, Any]], seed: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Keep one family for calibration and all other families for final testing."""
    rng = np.random.default_rng(seed)
    failure_groups = [group for group in groups if group["label"] == "failure"]
    families = sorted({failure_family(group["scenario"]) for group in failure_groups})
    if len(families) < 2:
        raise ValueError("At least two distinct failure families are required for evaluation")
    calibration_family = rng.choice(families)
    normal_splits, split_diagnostics = split_normal_tasks(groups, seed)
    calibration = [
        group for group in failure_groups if failure_family(group["scenario"]) == calibration_family
    ]
    test = [
        group for group in failure_groups if failure_family(group["scenario"]) != calibration_family
    ]
    metadata = {
        "failure_families_calibration": [calibration_family],
        "failure_families_test": sorted(set(families) - {calibration_family}),
        "failure_scenarios_calibration": [group["scenario"] for group in calibration],
        "failure_scenarios_test": [group["scenario"] for group in test],
        "normal_scenarios_used": sorted(
            {group["scenario"] for group in groups if group["label"] == "normal"}
        ),
        **split_diagnostics,
    }
    return (
        normal_splits["train"],
        normal_splits["validation"],
        normal_splits["test"],
        calibration,
        test,
        metadata,
    )


def feature_matrix(vectors: np.ndarray, method: str) -> np.ndarray:
    if method == "raw":
        return vectors
    if method == "log1p":
        return np.log1p(vectors)
    if method == "distribution":
        totals = vectors.sum(axis=1, keepdims=True)
        return vectors / np.maximum(totals, 1)
    raise ValueError(f"Unsupported feature transform: {method}")


def choose_f1_threshold(normal: np.ndarray, failures: np.ndarray) -> dict[str, Any]:
    """Choose a threshold using only validation normal and calibration failures."""
    if not len(normal) or not len(failures):
        raise ValueError("Threshold calibration needs both normal and failure scores")
    actual = [0] * len(normal) + [1] * len(failures)
    scores = np.concatenate([normal, failures])
    candidates = np.unique(scores)
    best = None
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int).tolist()
        metrics = classification_metrics(actual, predictions)
        key = (metrics["f1"], metrics["precision"], metrics["recall"], -float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    if best is None:
        raise ValueError("No viable threshold found")
    return {
        "rule": "max_f1_on_validation_normal_plus_calibration_failures",
        "threshold": best[1],
        "calibration_metrics": best[2],
        "calibration_normal_count": len(normal),
        "calibration_failure_count": len(failures),
    }


def normal_quantile_threshold(validation: np.ndarray) -> dict[str, Any]:
    return {
        "rule": "normal_only_95th_percentile_baseline",
        "threshold": float(np.quantile(validation, 0.95)),
        "calibration_normal_count": len(validation),
        "calibration_failure_count": 0,
    }


def pca_errors(model: PCA, scaler: StandardScaler, vectors: np.ndarray) -> np.ndarray:
    scaled = scaler.transform(vectors)
    reconstructed = model.inverse_transform(model.transform(scaled))
    return np.mean((scaled - reconstructed) ** 2, axis=1)


def fit_pca(train: np.ndarray, validation: np.ndarray) -> tuple[PCA, StandardScaler, float]:
    scaler = StandardScaler()
    model = PCA(n_components=0.95, random_state=42)
    model.fit(scaler.fit_transform(train))
    validation_errors = pca_errors(model, scaler, validation)
    return model, scaler, float(np.quantile(validation_errors, 0.95))


def evaluate_detector(
    name: str,
    fit_scores: np.ndarray,
    validation_normal: np.ndarray,
    calibration_normal: np.ndarray,
    calibration_failures: np.ndarray,
    test_normal: np.ndarray,
    test_failures: np.ndarray,
    *,
    natural_prior: float | None = None,
    baseline_strict: bool = False,
) -> dict[str, Any]:
    actual = [0] * len(test_normal) + [1] * len(test_failures)
    scores = np.concatenate([test_normal, test_failures])
    calibrated = choose_f1_threshold(validation_normal, calibration_failures)
    baseline = normal_quantile_threshold(validation_normal)
    calibrated_predictions = (scores >= calibrated["threshold"]).astype(int).tolist()
    if baseline_strict:
        baseline_predictions = (scores > baseline["threshold"]).astype(int).tolist()
    else:
        baseline_predictions = (scores >= baseline["threshold"]).astype(int).tolist()
    sampled_calibrated = classification_report(actual, calibrated_predictions, scores.tolist())
    sampled_baseline = classification_report(actual, baseline_predictions, scores.tolist())
    return {
        "detector": name,
        "calibrated": {
            **classification_report(
                actual,
                calibrated_predictions,
                scores.tolist(),
                positive_prior=natural_prior,
            ),
            "sampled": sampled_calibrated,
            **calibrated,
        },
        "normal_only_baseline": {
            **classification_report(
                actual,
                baseline_predictions,
                scores.tolist(),
                positive_prior=natural_prior,
            ),
            "sampled": sampled_baseline,
            **baseline,
        },
    }


def run_bounded_evaluation(
    dataset_dir: Path,
    event_keys_path: Path,
    *,
    seed: int = 20261221,
    max_scenarios: int = 6,
    max_normal_scenarios: int = 6,
    max_tasks_per_scenario: int = 100,
    failure_families: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one family-calibrated split without using test labels for tuning."""
    groups, metadata = collect_tracebench(
        dataset_dir,
        event_keys_path,
        seed=seed,
        max_scenarios=max_scenarios,
        max_normal_scenarios=max_normal_scenarios,
        max_tasks_per_scenario=max_tasks_per_scenario,
        failure_families=failure_families,
    )
    normal_groups = sorted(
        (group for group in groups if group["label"] == "normal"),
        key=lambda group: group["scenario"],
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(normal_groups)
    normal_groups = normal_groups[:max_normal_scenarios]
    failure_groups = [group for group in groups if group["label"] == "failure"]
    groups = normal_groups + failure_groups
    train, validation, normal_test, calibration, test, split_metadata = scenario_aware_split(
        groups, seed
    )
    if not calibration or not test:
        raise ValueError("Both calibration and test failure families are required")
    calibration_vectors = np.concatenate([group["vectors"] for group in calibration])
    failure_vectors = np.concatenate([group["vectors"] for group in test])
    results = {}
    natural_prior = metadata.get("natural_positive_prior")
    for transform in ("log1p", "distribution"):
        transformed_train = feature_matrix(train, transform)
        transformed_validation = feature_matrix(validation, transform)
        transformed_calibration = feature_matrix(calibration_vectors, transform)
        transformed_normal_test = feature_matrix(normal_test, transform)
        transformed_failure_test = feature_matrix(failure_vectors, transform)
        isolation = IsolationForest(n_estimators=150, contamination=0.05, random_state=42, n_jobs=1)
        isolation.fit(transformed_train)
        validation_scores = -isolation.score_samples(transformed_validation)
        calibration_scores = -isolation.score_samples(transformed_calibration)
        normal_scores = -isolation.score_samples(transformed_normal_test)
        failure_scores = -isolation.score_samples(transformed_failure_test)
        results[f"isolation_forest_{transform}"] = evaluate_detector(
            f"isolation_forest_{transform}",
            validation_scores,
            validation_scores,
            validation_scores,
            calibration_scores,
            normal_scores,
            failure_scores,
            natural_prior=natural_prior,
        )
        pca_model, pca_scaler, _threshold = fit_pca(transformed_train, transformed_validation)
        pca_validation = pca_errors(pca_model, pca_scaler, transformed_validation)
        pca_calibration = pca_errors(pca_model, pca_scaler, transformed_calibration)
        pca_normal = pca_errors(pca_model, pca_scaler, transformed_normal_test)
        pca_failure = pca_errors(pca_model, pca_scaler, transformed_failure_test)
        results[f"pca_reconstruction_{transform}"] = evaluate_detector(
            f"pca_reconstruction_{transform}",
            pca_validation,
            pca_validation,
            pca_validation,
            pca_calibration,
            pca_normal,
            pca_failure,
            natural_prior=natural_prior,
        )
    scenario_results = []
    for group in test:
        scenario_result = {
            "family": failure_family(group["scenario"]),
            "scenario": group["scenario"],
            "tasks": len(group["vectors"]),
            "error_description_task_share": group["error_description_task_share"],
            "models": {},
        }
        for transform in ("log1p", "distribution"):
            isolation = IsolationForest(
                n_estimators=150, contamination=0.05, random_state=42, n_jobs=1
            )
            isolation.fit(feature_matrix(train, transform))
            validation_scores = -isolation.score_samples(feature_matrix(validation, transform))
            calibration_scores = -isolation.score_samples(
                feature_matrix(calibration_vectors, transform)
            )
            threshold = choose_f1_threshold(validation_scores, calibration_scores)["threshold"]
            scores = -isolation.score_samples(feature_matrix(group["vectors"], transform))
            scenario_result["models"][f"isolation_forest_{transform}"] = {
                "detection_rate": float(np.mean(scores >= threshold)),
                "median_score": float(np.median(scores)),
            }
        scenario_results.append(scenario_result)
    collection_diagnostics = [
        {
            "scenario": group["scenario"],
            "label": group["label"],
            "task_count": len(group["vectors"]),
            "error_description_task_share": group["error_description_task_share"],
        }
        for group in [*normal_groups, *calibration, *test]
    ]
    return {
        "experiment_timestamp": utc_now().isoformat(),
        "random_seed": seed,
        "protocol": {
            "version": 2,
            "label_source": "collection_name_not_message_text",
            "normal_split_unit": "identical_vector_hash_group",
            "calibration": "normal validation plus one calibration family",
            "test": "all families excluded from threshold calibration",
            "threshold_rule": "max_f1_on_validation_normal_plus_calibration_failures",
            "baseline_rule": "normal_only_95th_percentile",
            "metrics": [
                "average_precision",
                "f1",
                "recall_at_1_percent_fpr",
                "recall_at_5_percent_fpr",
            ],
            "provisional": True,
        },
        "dataset": {
            "name": "HDFS TraceBench preprocessed event-count vectors",
            "directory": str(dataset_dir),
            "event_dictionary": str(event_keys_path),
            **metadata,
            "normal_scenarios_evaluated": [group["scenario"] for group in normal_groups],
            "failure_scenarios_evaluated": [group["scenario"] for group in failure_groups],
        },
        "split": {
            "train_normal": len(train),
            "validation_normal": len(validation),
            "test_normal": len(normal_test),
            "calibration_failure": len(calibration_vectors),
            "test_failure": len(failure_vectors),
            **split_metadata,
        },
        "model": {
            "isolation_forest": {"n_estimators": 150, "contamination": 0.05, "random_state": 42},
            "pca": {"variance_retained": 0.95, "random_state": 42, "scaling": "StandardScaler"},
        },
        "metrics": results,
        "per_failure_family": scenario_results,
        "collection_diagnostics": collection_diagnostics,
        "limitations": [
            "Evaluation uses bounded scenario subsets, not every trace in the supplied dataset.",
            "Failure labels come from collection names, not message text.",
            "Normal task splits are grouped by identical vectors, not chronological time.",
            "Held-out family results are provisional until the full claim protocol is met.",
        ],
    }


def aggregate_seed_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate independent family assignments without hiding variance."""
    if not reports:
        raise ValueError("At least one seed report is required")
    names = sorted(reports[0]["metrics"])
    summary = {}
    for name in names:
        for method in ("calibrated", "normal_only_baseline"):
            metrics = [report["metrics"][name][method] for report in reports]
            summary[f"{name}.{method}"] = {
                key: {
                    "mean": float(np.mean([metric[key] for metric in metrics])),
                    "std": float(np.std([metric[key] for metric in metrics])),
                    "values": [metric[key] for metric in metrics],
                }
                for key in (
                    "average_precision",
                    "precision",
                    "recall",
                    "f1",
                    "false_positive_rate",
                    "recall_at_1_percent_fpr",
                    "recall_at_5_percent_fpr",
                    "positive_prior",
                    "sampled_positive_prior",
                    "threshold",
                )
            }
    return {
        "seed_count": len(reports),
        "seeds": [report["random_seed"] for report in reports],
        "metrics": summary,
    }
