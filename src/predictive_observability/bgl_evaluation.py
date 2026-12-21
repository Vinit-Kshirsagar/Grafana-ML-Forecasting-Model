"""Chronological BGL window-level evaluation with train-only Drain3 fitting."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from predictive_observability.domain import LogRecord, utc_now
from predictive_observability.log_anomaly import (
    EVALUATION_FEATURE_NAMES,
    FEATURE_NAMES,
    IsolationForestLogDetector,
    LogFeatureExtractor,
    LogFeatureWindow,
    LogTemplateExtractor,
    fit_transition_vocabulary,
)
from predictive_observability.normalisation import infer_level
from predictive_observability.tracebench_evaluation import (
    evaluate_detector,
    file_sha256,
)

BGL_LEVELS = {
    "INFO": "INFO",
    "WARNING": "WARNING",
    "WARN": "WARNING",
    "ERROR": "ERROR",
    "SEVERE": "ERROR",
    "FATAL": "CRITICAL",
    "CRITICAL": "CRITICAL",
}


def parse_bgl_line(line: str, line_number: int, window_size: int) -> LogRecord | None:
    """Parse a raw BGL line; the label field is never used as a feature."""
    parts = line.rstrip("\n").split(maxsplit=9)
    if len(parts) < 10:
        return None
    label, timestamp, _date, _node, _time, _repeat, _kind, _component, raw_level, message = parts
    try:
        event_time = datetime.fromtimestamp(int(timestamp), tz=UTC)
    except (ValueError, OverflowError, OSError):
        return None
    level = BGL_LEVELS.get(raw_level.upper(), infer_level(message))
    level = cast(Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], level)
    window_start = line_number // window_size * window_size
    return LogRecord(
        timestamp=event_time,
        service="bgl",
        level=level,
        message=message,
        raw_message=line.rstrip("\n"),
        session_key=f"bgl-{window_start}",
        labels={"bgl_label": label},
    )


def load_bgl_windows(
    path: Path, *, window_size: int = 100, max_lines: int = 200_000
) -> list[dict[str, Any]]:
    windows: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if max_lines and line_number >= max_lines:
                break
            record = parse_bgl_line(line, line_number, window_size)
            if record is None:
                continue
            index = line_number // window_size
            window = windows.setdefault(
                index,
                {
                    "window_index": index,
                    "start_line": index * window_size,
                    "end_line": min((index + 1) * window_size, max_lines) - 1,
                    "records": [],
                    "failure_line_count": 0,
                    "line_count": 0,
                },
            )
            window["records"].append(record)
            window["line_count"] += 1
            window["failure_line_count"] += record.labels["bgl_label"] != "-"
    ordered = [windows[index] for index in sorted(windows)]
    for window in ordered:
        window["label"] = "failure" if window["failure_line_count"] else "normal"
    return ordered


def _feature_frame(windows: list[dict[str, Any]], names: list[str]) -> pd.DataFrame:
    return pd.DataFrame([window["features"] for window in windows], columns=pd.Index(names))


def _pca_scores(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    model = PCA(n_components=0.95, random_state=42)
    train_scaled = scaler.fit_transform(train)
    model.fit(train_scaled)
    validation_scaled = scaler.transform(validation)
    test_scaled = scaler.transform(test)
    validation_errors = np.mean(
        (validation_scaled - model.inverse_transform(model.transform(validation_scaled))) ** 2,
        axis=1,
    )
    test_errors = np.mean(
        (test_scaled - model.inverse_transform(model.transform(test_scaled))) ** 2, axis=1
    )
    return validation_errors, test_errors


def prepare_bgl(
    path: Path,
    *,
    window_size: int = 100,
    max_lines: int = 200_000,
    snapshot_path: Path | None = None,
) -> dict[str, Any]:
    windows = load_bgl_windows(path, window_size=window_size, max_lines=max_lines)
    if len(windows) < 10:
        raise ValueError("BGL evaluation needs at least ten complete windows")
    train_end = int(len(windows) * 0.40)
    calibration_end = int(len(windows) * 0.60)
    train_windows = windows[:train_end]
    calibration_windows = windows[train_end:calibration_end]
    test_windows = windows[calibration_end:]
    normal_train = [window for window in train_windows if window["label"] == "normal"]
    calibration_normal = [window for window in calibration_windows if window["label"] == "normal"]
    calibration_failures = [
        window for window in calibration_windows if window["label"] == "failure"
    ]
    test_normal = [window for window in test_windows if window["label"] == "normal"]
    test_failures = [window for window in test_windows if window["label"] == "failure"]
    if not normal_train or not calibration_normal or not calibration_failures:
        raise ValueError("BGL split lacks normal training, calibration normal, or failures")
    if not test_normal or not test_failures:
        raise ValueError("BGL test split lacks normal or failure windows")

    train_records = [record for window in train_windows for record in window["records"]]
    snapshot = snapshot_path or Path("state/bgl-drain3.json")
    extractor = LogTemplateExtractor(snapshot)
    parsed_train = extractor.parse(train_records)
    extractor.save_snapshot()
    restored = LogTemplateExtractor(snapshot, restore=True)
    parsed_calibration = restored.parse(
        [record for window in calibration_windows for record in window["records"]],
        learn=False,
    )
    parsed_test = restored.parse(
        [record for window in test_windows for record in window["records"]], learn=False
    )

    feature_extractor = LogFeatureExtractor()
    raw_train = feature_extractor.extract(parsed_train, include_transitions=True)
    transition_vocabulary = fit_transition_vocabulary(raw_train, top_n=10)
    train_with_transitions = feature_extractor.extract(
        parsed_train,
        include_transitions=True,
        transition_vocabulary=transition_vocabulary,
    )
    calibration_with_transitions = feature_extractor.extract(
        parsed_calibration,
        include_transitions=True,
        transition_vocabulary=transition_vocabulary,
    )
    test_with_transitions = feature_extractor.extract(
        parsed_test,
        include_transitions=True,
        transition_vocabulary=transition_vocabulary,
    )

    def by_session(windows: list[LogFeatureWindow]) -> dict[str, LogFeatureWindow]:
        return {window.session_key: window for window in windows if window.session_key}

    train_map = by_session(train_with_transitions)
    calibration_map = by_session(calibration_with_transitions)
    test_map = by_session(test_with_transitions)
    for window in train_windows:
        key = window["records"][0].session_key
        window["features"] = train_map[key].features
    for window in calibration_windows:
        key = window["records"][0].session_key
        window["features"] = calibration_map[key].features
    for window in test_windows:
        key = window["records"][0].session_key
        window["features"] = test_map[key].features

    normal_train = [window for window in train_windows if window["label"] == "normal"]
    calibration_normal = [window for window in calibration_windows if window["label"] == "normal"]
    calibration_failures = [
        window for window in calibration_windows if window["label"] == "failure"
    ]
    test_normal = [window for window in test_windows if window["label"] == "normal"]
    test_failures = [window for window in test_windows if window["label"] == "failure"]
    natural_failure_windows = sum(window["label"] == "failure" for window in windows)
    return {
        "path": path,
        "window_size": window_size,
        "max_lines": max_lines,
        "windows": windows,
        "train_windows": train_windows,
        "calibration_windows": calibration_windows,
        "test_windows": test_windows,
        "normal_train": normal_train,
        "calibration_normal": calibration_normal,
        "calibration_failures": calibration_failures,
        "test_normal": test_normal,
        "test_failures": test_failures,
        "natural_failure_windows": natural_failure_windows,
        "natural_prior": natural_failure_windows / len(windows),
        "snapshot": snapshot,
        "transition_vocabulary": transition_vocabulary,
        "template_stats": restored.stats(),
    }


def run_bgl_evaluation(
    path: Path,
    *,
    seed: int = 20261221,
    window_size: int = 100,
    max_lines: int = 200_000,
    snapshot_path: Path | None = None,
    prepared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = prepared or prepare_bgl(
        path,
        window_size=window_size,
        max_lines=max_lines,
        snapshot_path=snapshot_path,
    )
    windows = data["windows"]
    train_windows = data["train_windows"]
    calibration_windows = data["calibration_windows"]
    test_windows = data["test_windows"]
    normal_train = data["normal_train"]
    calibration_normal = data["calibration_normal"]
    calibration_failures = data["calibration_failures"]
    test_normal = data["test_normal"]
    test_failures = data["test_failures"]
    natural_prior = data["natural_prior"]
    snapshot = data["snapshot"]
    transition_vocabulary = data["transition_vocabulary"]
    results: dict[str, Any] = {}
    for feature_set, names in (
        ("base", FEATURE_NAMES),
        ("base_plus_transitions", EVALUATION_FEATURE_NAMES),
    ):
        train_frame = _feature_frame(normal_train, names)
        calibration_normal_frame = _feature_frame(calibration_normal, names)
        calibration_failure_frame = _feature_frame(calibration_failures, names)
        test_normal_frame = _feature_frame(test_normal, names)
        test_failure_frame = _feature_frame(test_failures, names)
        detector = IsolationForestLogDetector(
            contamination=0.05,
            random_state=seed,
            include_transitions=feature_set == "base_plus_transitions",
        ).fit(train_frame)
        validation_scores = detector.score_many(calibration_normal_frame)
        calibration_scores = detector.score_many(calibration_failure_frame)
        normal_scores = detector.score_many(test_normal_frame)
        failure_scores = detector.score_many(test_failure_frame)
        results[f"isolation_forest_{feature_set}"] = evaluate_detector(
            f"isolation_forest_{feature_set}",
            validation_scores,
            validation_scores,
            calibration_normal_frame["error_count"].to_numpy(),
            calibration_scores,
            normal_scores,
            failure_scores,
            natural_prior=natural_prior,
        )
        validation_pca, test_pca = _pca_scores(
            train_frame,
            pd.concat([calibration_normal_frame, calibration_failure_frame]),
            pd.concat([test_normal_frame, test_failure_frame]),
        )
        calibration_pca = validation_pca[len(calibration_normal_frame) :]
        validation_pca_normal = validation_pca[: len(calibration_normal_frame)]
        results[f"pca_reconstruction_{feature_set}"] = evaluate_detector(
            f"pca_reconstruction_{feature_set}",
            validation_pca_normal,
            validation_pca_normal,
            calibration_pca,
            calibration_pca,
            test_pca[: len(test_normal_frame)],
            test_pca[len(test_normal_frame) :],
            natural_prior=natural_prior,
        )
        static = evaluate_detector(
            "static_error_count",
            calibration_normal_frame["error_count"].to_numpy(),
            calibration_normal_frame["error_count"].to_numpy(),
            calibration_failure_frame["error_count"].to_numpy(),
            calibration_failure_frame["error_count"].to_numpy(),
            test_normal_frame["error_count"].to_numpy(),
            test_failure_frame["error_count"].to_numpy(),
            natural_prior=natural_prior,
            baseline_strict=True,
        )
        if feature_set == "base":
            results["static_error_count"] = static

    return {
        "experiment_timestamp": utc_now().isoformat(),
        "random_seed": seed,
        "protocol": {
            "version": 2,
            "dataset": "LogHub BGL",
            "label_source": "BGL Label field; window failure if any alert line",
            "label_unit": "100-line chronological window",
            "split": "chronological 40/20/40; no shuffling",
            "template_fit": "training windows only; test parsed with learn=False",
            "threshold_rule": "max_f1_on_validation_normal_plus_calibration_failures",
            "baseline_rule": "normal_only_95th_percentile",
            "level_rule": "BGL Level mapped to standard levels; infer_level fallback",
            "provisional": True,
        },
        "dataset": {
            "path": str(path),
            "sha256": file_sha256(path),
            "window_size": window_size,
            "max_lines": max_lines,
            "windows": len(windows),
            "train_windows": len(train_windows),
            "calibration_windows": len(calibration_windows),
            "test_windows": len(test_windows),
            "natural_failure_windows": data["natural_failure_windows"],
            "natural_positive_prior": natural_prior,
            "template_snapshot": str(snapshot),
            "transition_vocabulary_size": len(transition_vocabulary),
            "template_stats": data["template_stats"],
        },
        "split": {
            "train_normal": len(normal_train),
            "calibration_normal": len(calibration_normal),
            "calibration_failure": len(calibration_failures),
            "test_normal": len(test_normal),
            "test_failure": len(test_failures),
            "sampled_positive_prior": len(test_failures) / (len(test_failures) + len(test_normal)),
        },
        "metrics": results,
        "limitations": [
            "Bounded line prefix, not the full BGL file unless max_lines=0.",
            "Window labels use any alert line; the natural prior is reported explicitly.",
            "Chronological split; no family assignment exists for BGL.",
            "Results are provisional until the complete claim protocol is satisfied.",
        ],
    }
