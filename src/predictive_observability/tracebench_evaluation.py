"""Reproducible, scenario-aware evaluation for preprocessed HDFS TraceBench vectors."""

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
from predictive_observability.evaluation import classification_metrics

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
    task_names: list[str] = []
    task_index: dict[str, int] = {}
    vectors: list[np.ndarray] = []
    failing: set[str] = set()
    event_rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != [
            "TaskID",
            "TID",
            "OpName",
            "StartTime",
            "EndTime",
            "HostAddress",
            "HostName",
            "Agent",
            "Description",
        ]:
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
            description = description.lower()
            if "success:" not in description and "a user task" not in description:
                failing.add(task)
    matrix = np.asarray(vectors, dtype=np.float32).reshape(len(task_names), len(key_to_index))
    if label == "failure":
        keep = np.asarray([task in failing for task in task_names])
        matrix = matrix[keep]
        task_names = [task for task in task_names if task in failing]
    return {
        "scenario": scenario,
        "label": label,
        "vectors": matrix,
        "task_ids": task_names,
        "event_rows": event_rows,
    }


def collect_tracebench(
    dataset_dir: Path,
    event_keys_path: Path,
    *,
    seed: int,
    max_scenarios: int,
    max_tasks_per_scenario: int = 100,
    failure_families: set[str] | None = None,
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
    }
    return normal_groups + groups, metadata


def split_normal_tasks(
    groups: list[dict[str, Any]], seed: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    train, validation, test = [], [], []
    for group in groups:
        if group["label"] != "normal":
            continue
        indices = rng.permutation(len(group["vectors"]))
        train_end = int(len(indices) * 0.60)
        validation_end = int(len(indices) * 0.80)
        for destination, selected in (
            (train, indices[:train_end]),
            (validation, indices[train_end:validation_end]),
            (test, indices[validation_end:]),
        ):
            if len(selected):
                destination.append(group["vectors"][selected])
    return {
        name: np.concatenate(parts) if parts else np.empty((0, 0), dtype=np.float32)
        for name, parts in (("train", train), ("validation", validation), ("test", test))
    }


def scenario_aware_split(
    groups: list[dict[str, Any]], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Select complete failure families only after fitting thresholds on normal data."""
    rng = np.random.default_rng(seed)
    failure_groups = [group for group in groups if group["label"] == "failure"]
    families = sorted({failure_family(group["scenario"]) for group in failure_groups})
    if len(families) < 2:
        raise ValueError(
            "At least two distinct failure families are required for held-out evaluation"
        )
    holdout = set(rng.choice(families, size=2, replace=False))
    normal_splits = split_normal_tasks(groups, seed)
    failures = [group for group in failure_groups if failure_family(group["scenario"]) in holdout]
    metadata = {
        "failure_families_held_out": sorted(holdout),
        "failure_families_not_evaluated": sorted(set(families) - holdout),
        "failure_scenarios_evaluated": [group["scenario"] for group in failures],
        "normal_scenarios_used": sorted(
            {group["scenario"] for group in groups if group["label"] == "normal"}
        ),
    }
    return (
        normal_splits["train"],
        normal_splits["validation"],
        normal_splits["test"],
        failures,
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
    if max_scenarios < 2 or max_normal_scenarios < 1 or max_tasks_per_scenario < 20:
        raise ValueError("Use at least one normal scenario and 20 tasks per scenario")
    if max_scenarios < 2:
        raise ValueError("At least two failure families are required for held-out evaluation")
    groups, metadata = collect_tracebench(
        dataset_dir,
        event_keys_path,
        seed=seed,
        max_scenarios=max_scenarios,
        max_tasks_per_scenario=max_tasks_per_scenario,
        failure_families=failure_families,
    )
    normal_groups = [group for group in groups if group["label"] == "normal"]
    normal_groups = sorted(normal_groups, key=lambda group: group["scenario"])
    rng = np.random.default_rng(seed)
    rng.shuffle(normal_groups)
    normal_groups = normal_groups[:max_normal_scenarios]
    failure_groups = [group for group in groups if group["label"] == "failure"]
    groups = normal_groups + failure_groups
    train, validation, normal_test, failures, split_metadata = scenario_aware_split(groups, seed)
    if not failures:
        raise ValueError("No failure groups selected for evaluation")
    failure_vectors = np.concatenate([group["vectors"] for group in failures])
    test = np.concatenate([normal_test, failure_vectors])
    labels = [0] * len(normal_test) + [1] * len(failure_vectors)
    results = {}
    for transform in ("log1p", "distribution"):
        transformed_train = feature_matrix(train, transform)
        transformed_validation = feature_matrix(validation, transform)
        transformed_test = feature_matrix(test, transform)
        isolation = IsolationForest(n_estimators=150, contamination=0.05, random_state=42, n_jobs=1)
        isolation.fit(transformed_train)
        validation_scores = -isolation.score_samples(transformed_validation)
        threshold = float(np.quantile(validation_scores, 0.95))
        scores = -isolation.score_samples(transformed_test)
        predictions = (scores >= threshold).astype(int).tolist()
        results[f"isolation_forest_{transform}"] = {
            **classification_metrics(labels, predictions),
            "decision_threshold": threshold,
        }
        pca_model, pca_scaler, threshold = fit_pca(transformed_train, transformed_validation)
        scores = pca_errors(pca_model, pca_scaler, transformed_test)
        predictions = (scores >= threshold).astype(int).tolist()
        results[f"pca_reconstruction_{transform}"] = {
            **classification_metrics(labels, predictions),
            "decision_threshold": threshold,
        }
    scenario_results = []
    for group in failures:
        scenario_result = {
            "family": failure_family(group["scenario"]),
            "scenario": group["scenario"],
            "tasks": len(group["vectors"]),
            "models": {},
        }
        for transform in ("log1p", "distribution"):
            isolation = IsolationForest(
                n_estimators=150, contamination=0.05, random_state=42, n_jobs=1
            )
            isolation.fit(feature_matrix(train, transform))
            threshold = float(
                np.quantile(-isolation.score_samples(feature_matrix(validation, transform)), 0.95)
            )
            scores = -isolation.score_samples(feature_matrix(group["vectors"], transform))
            scenario_result["models"][f"isolation_forest_{transform}"] = {
                "detection_rate": float(np.mean(scores >= threshold)),
                "median_score": float(np.median(scores)),
            }
        scenario_results.append(scenario_result)
    return {
        "experiment_timestamp": utc_now().isoformat(),
        "random_seed": seed,
        "dataset": {
            "name": "HDFS TraceBench preprocessed event-count vectors",
            "directory": str(dataset_dir),
            "event_dictionary": str(event_keys_path),
            **metadata,
            "normal_scenarios_evaluated": [group["scenario"] for group in normal_groups],
            "failure_scenarios_evaluated": [group["scenario"] for group in failure_groups],
        },
        "split": {
            "strategy": (
                "random task split within normal scenarios; "
                "complete failure families held out for evaluation"
            ),
            "train_normal": len(train),
            "validation_normal": len(validation),
            "test_normal": len(normal_test),
            "test_failure": len(failure_vectors),
            **split_metadata,
        },
        "model": {
            "isolation_forest": {"n_estimators": 150, "contamination": 0.05, "random_state": 42},
            "pca": {"variance_retained": 0.95, "random_state": 42, "scaling": "StandardScaler"},
            "threshold": (
                "95th percentile of normal validation anomaly scores; "
                "test labels never used for selection"
            ),
        },
        "metrics": results,
        "per_failure_family": scenario_results,
        "limitations": [
            "Evaluation uses bounded scenario subsets, not every trace in the supplied dataset.",
            "Failure labels come from the event-labeling rule, not independent re-labelling.",
            "Normal task splits are randomized and are not chronological claims.",
            "Held-out family results measure generalization, not production Grafana F1.",
        ],
    }
