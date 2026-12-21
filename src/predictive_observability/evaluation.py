import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from statsmodels.tsa.stattools import adfuller

from predictive_observability.config import DEFAULT_ARIMA_ORDERS
from predictive_observability.correlation import correlate_events
from predictive_observability.domain import AnomalyEvent, utc_now
from predictive_observability.forecasting import (
    SeasonalNaiveForecaster,
    create_forecaster,
    finite_forecast,
    regression_metrics,
    with_split_conformal,
)
from predictive_observability.log_anomaly import (
    FEATURE_NAMES,
    IsolationForestLogDetector,
    StatisticalLogDetector,
)
from predictive_observability.metric_anomaly import score_residual


def classification_metrics(actual: list[int], predicted: list[int]) -> dict[str, float | int]:
    truth = np.asarray(actual, dtype=int)
    predictions = np.asarray(predicted, dtype=int)
    tp = int(np.sum((truth == 1) & (predictions == 1)))
    tn = int(np.sum((truth == 0) & (predictions == 0)))
    fp = int(np.sum((truth == 0) & (predictions == 1)))
    fn = int(np.sum((truth == 1) & (predictions == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def recall_at_false_positive_budget(
    actual: list[int], scores: Sequence[float] | np.ndarray, budget: float
) -> dict[str, float]:
    """Return recall at a false-positive budget without selecting on the test set."""
    if not 0 <= budget <= 1:
        raise ValueError("False-positive budget must be between zero and one")
    negatives = [score for truth, score in zip(actual, scores, strict=True) if truth == 0]
    positives = [score for truth, score in zip(actual, scores, strict=True) if truth == 1]
    if not negatives or not positives:
        raise ValueError("Both normal and anomalous scores are required")
    ordered = sorted(negatives, reverse=True)
    allowed = min(len(ordered), int(np.floor(budget * len(ordered))))
    cutoff = ordered[allowed] if allowed < len(ordered) else ordered[-1]
    return {
        "false_positive_budget": budget,
        "score_cutoff": cutoff,
        "recall": float(np.mean(np.asarray(positives) >= cutoff)),
    }


def classification_report(
    actual: list[int],
    predicted: list[int],
    scores: list[float],
    *,
    positive_prior: float | None = None,
) -> dict[str, Any]:
    truth = np.asarray(actual, dtype=int)
    sampled_prior = float(np.mean(truth)) if len(truth) else 0.0
    weights = None
    if positive_prior is not None:
        if not 0 < positive_prior < 1:
            raise ValueError("Natural positive prior must be between zero and one")
        if sampled_prior in {0.0, 1.0}:
            raise ValueError("Both classes are required for natural-prior weighting")
        weights = np.where(
            truth == 1,
            positive_prior / sampled_prior,
            (1 - positive_prior) / (1 - sampled_prior),
        )
        weighted_tp = float(np.sum(weights * (truth == 1) * (np.asarray(predicted) == 1)))
        weighted_fp = float(np.sum(weights * (truth == 0) * (np.asarray(predicted) == 1)))
        weighted_fn = float(np.sum(weights * (truth == 1) * (np.asarray(predicted) == 0)))
        precision = weighted_tp / (weighted_tp + weighted_fp) if weighted_tp + weighted_fp else 0.0
        recall = weighted_tp / (weighted_tp + weighted_fn) if weighted_tp + weighted_fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    else:
        precision = None
        recall = None
        f1 = None
    base = classification_metrics(actual, predicted)
    report = {
        **base,
        "average_precision": float(average_precision_score(truth, scores, sample_weight=weights)),
        "positive_prior": positive_prior if positive_prior is not None else sampled_prior,
        "sampled_positive_prior": sampled_prior,
        "recall_at_1_percent_fpr": recall_at_false_positive_budget(actual, scores, 0.01)["recall"],
        "recall_at_5_percent_fpr": recall_at_false_positive_budget(actual, scores, 0.05)["recall"],
    }
    if positive_prior is not None:
        report["precision"] = precision
        report["recall"] = recall
        report["f1"] = f1
        report["prior_weighting"] = "natural_prior"
    return report


def _log_experiment(rng: np.random.Generator) -> dict[str, Any]:
    def normal_rows(count: int) -> pd.DataFrame:
        totals = rng.integers(25, 45, count)
        errors = rng.binomial(totals, 0.015)
        warnings = rng.binomial(totals, 0.05)
        rows = []
        for total, error, warning in zip(totals, errors, warnings, strict=True):
            rows.append(
                {
                    "total_count": float(total),
                    "error_count": float(error),
                    "warning_count": float(warning),
                    "unique_template_count": float(rng.integers(5, 9)),
                    "error_ratio": error / total,
                    "warning_ratio": warning / total,
                    "new_template_count": 0.0,
                    "rare_template_count": float(rng.integers(0, 3)),
                    "template_frequency_variation": float(rng.uniform(0.2, 0.6)),
                    "template_entropy": float(rng.uniform(0.65, 0.9)),
                    "max_template_ratio": float(rng.uniform(0.45, 0.7)),
                }
            )
        return pd.DataFrame(rows, columns=pd.Index(FEATURE_NAMES))

    train = normal_rows(350)
    normal_test = normal_rows(100)
    anomalies = normal_rows(50)
    anomalies["error_count"] = rng.integers(15, 30, len(anomalies))
    anomalies["error_ratio"] = anomalies["error_count"] / anomalies["total_count"]
    anomalies["new_template_count"] = rng.integers(2, 6, len(anomalies))
    test = pd.concat([normal_test, anomalies], ignore_index=True)
    labels = [0] * len(normal_test) + [1] * len(anomalies)

    model = IsolationForestLogDetector(contamination=0.02).fit(train)
    isolation_predictions = [int(model.score(row) >= 0.68) for _, row in test.iterrows()]
    statistical = StatisticalLogDetector()
    statistical_predictions = [
        int(statistical.detect(train, row)["score"] >= 0.68) for _, row in test.iterrows()
    ]
    threshold = float(train["error_count"].mean() + 3 * train["error_count"].std())
    baseline_predictions = [int(row["error_count"] > threshold) for _, row in test.iterrows()]
    return {
        "dataset": "synthetic-log-windows-v1",
        "train_normal_windows": len(train),
        "test_normal_windows": len(normal_test),
        "test_anomalous_windows": len(anomalies),
        "threshold": 0.68,
        "error_count_static_threshold": threshold,
        "static_error_count_baseline": classification_metrics(labels, baseline_predictions),
        "robust_statistical_detector": classification_metrics(labels, statistical_predictions),
        "isolation_forest": classification_metrics(labels, isolation_predictions),
    }


def _choose_f1_threshold(actual: list[int], scores: list[float]) -> dict[str, Any]:
    """Choose an operating point on calibration data only."""
    truth = np.asarray(actual, dtype=int)
    values = np.asarray(scores, dtype=float)
    if len(np.unique(truth)) < 2:
        raise ValueError("Threshold calibration requires both classes")
    best = None
    for threshold in np.unique(values):
        metrics = classification_metrics(truth.tolist(), (values >= threshold).astype(int).tolist())
        key = (metrics["f1"], metrics["precision"], metrics["recall"], -float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    if best is None:
        raise ValueError("No threshold candidates")
    return {
        "rule": "max_f1_on_calibration_scores",
        "threshold": best[1],
        "calibration_metrics": best[2],
    }


def _conformal_experiment(rng: np.random.Generator) -> dict[str, Any]:
    """Rolling-origin backtest of horizon-specific split-conformal intervals."""
    observations = 1200
    horizon = 15
    timestamps = [
        datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=i) for i in range(observations)
    ]
    index = np.arange(observations)
    values = 40 + 8 * np.sin(2 * np.pi * index / 60) + 2 * np.sin(2 * np.pi * index / 240)
    values += rng.normal(0, 0.5, observations)
    calibration_origins = list(range(720, observations - horizon, 30))
    per_horizon_hits = {step: [] for step in range(1, horizon + 1)}
    per_horizon_widths = {step: [] for step in range(1, horizon + 1)}
    injected_hits = []
    models = {}
    for algorithm in ("seasonal_naive", "ets"):
        for origin in calibration_origins:
            train = values[:origin]
            test = values[origin : origin + horizon]
            base = create_forecaster(algorithm, seasonal_period=60, confidence=0.95).fit(
                train, timestamps[:origin]
            )
            model = with_split_conformal(
                base,
                train,
                timestamps[:origin],
                calibration_size=120,
                horizon=horizon,
                confidence=0.95,
            )
            predicted, lower, upper = model.predict(horizon)
            for step in range(1, horizon + 1):
                hit = bool(lower[step - 1] <= test[step - 1] <= upper[step - 1])
                per_horizon_hits[step].append(hit)
                per_horizon_widths[step].append(float(upper[step - 1] - lower[step - 1]))
            for step in (2, 7, 12):
                injected = test[step - 1] + 12
                injected_hits.append(bool(lower[step - 1] <= injected <= upper[step - 1]))
        models[algorithm] = {
            "interval_method": getattr(model, "calibration", {"method": "heuristic"})["method"],
            "calibration_origins": len(calibration_origins),
        }
    coverage = {str(step): float(np.mean(per_horizon_hits[step])) for step in range(1, horizon + 1)}
    widths = {str(step): float(np.mean(per_horizon_widths[step])) for step in range(1, horizon + 1)}
    all_hits = [hit for hits in per_horizon_hits.values() for hit in hits]
    return {
        "method": "split_conformal",
        "confidence": 0.95,
        "calibration_observations": 120,
        "calibration_origins_per_test_origin": "up to 24 rolling origins",
        "test_origins": len(calibration_origins),
        "horizon": horizon,
        "models": models,
        "coverage": float(np.mean(all_hits)),
        "per_horizon_coverage": coverage,
        "mean_interval_width": float(
            np.mean([width for values in per_horizon_widths.values() for width in values])
        ),
        "per_horizon_mean_width": widths,
        "injected_incident_coverage": float(np.mean(injected_hits)),
        "limit": "Exchangeability is expected on ordinary traffic, not injected incidents",
    }


def _forecast_experiment(rng: np.random.Generator, include_arima: bool) -> dict[str, Any]:
    observations = 720
    timestamps = [
        datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=i) for i in range(observations)
    ]
    index = np.arange(observations)
    values = 40 + 8 * np.sin(2 * np.pi * index / 60) + 2 * np.sin(2 * np.pi * index / 240)
    values += rng.normal(0, 0.5, observations)
    split = 576
    train, test = values[:split], values[split:]
    results = {}
    for algorithm in ("seasonal_naive", "ets"):
        model = create_forecaster(algorithm, seasonal_period=60, confidence=0.95).fit(
            train, timestamps[:split]
        )
        model = with_split_conformal(
            model,
            train,
            timestamps[:split],
            calibration_size=max(120, len(test) + 20),
            horizon=len(test),
            confidence=0.95,
        )
        predicted, lower, upper = model.predict(len(test))
        results[algorithm] = {
            **regression_metrics(test, predicted, lower, upper),
            "interval_method": getattr(model, "calibration", {"method": "heuristic"})["method"],
        }
    arima_analysis = {}
    if include_arima:
        orders = {}
        for order in DEFAULT_ARIMA_ORDERS:
            model = create_forecaster("arima", arima_order=order).fit(train, timestamps[:split])
            predicted, lower, upper = finite_forecast(model, len(test))
            orders[str(order)] = regression_metrics(test, predicted, lower, upper)
        results["arima"] = orders["(1, 1, 1)"]
        arima_analysis = {
            "arima_order_comparison": orders,
            "training_adf_p_values": {
                "level": float(adfuller(train)[1]),
                "first_difference": float(adfuller(np.diff(train))[1]),
            },
        }

    anomaly_indices = set(range(15, len(test), 15))
    labelled_test = test.copy()
    for position in anomaly_indices:
        labelled_test[position] += 12
    labels = [int(position in anomaly_indices) for position in range(len(test))]
    seasonal = SeasonalNaiveForecaster(60).fit(train, timestamps[:split])
    training_predicted, training_lower, training_upper = seasonal.predict(60)
    del training_predicted, training_lower, training_upper
    fitted_residuals = train[60:] - train[:-60]
    residual_sigma = max(float(np.std(fitted_residuals)), 0.1)
    static_limit = float(np.mean(train) + 3 * np.std(train))
    static_predictions = [int(value > static_limit) for value in labelled_test]
    model_predictions = []
    scores = []
    history_residuals = list(fitted_residuals[-100:])
    for position, value in enumerate(labelled_test):
        lag = position - 60
        while lag in anomaly_indices:
            lag -= 60
        expected = labelled_test[lag] if lag >= 0 else train[lag]
        residual = score_residual(
            timestamp=timestamps[split + position],
            service="synthetic",
            metric="cpu_usage_percent",
            actual=float(value),
            predicted=float(expected),
            lower_bound=float(expected - 1.96 * residual_sigma),
            upper_bound=float(expected + 1.96 * residual_sigma),
            historical_residuals=history_residuals[-60:],
            model_version="evaluation-seasonal-naive",
            threshold=0.72,
            unhealthy_direction="high",
        )
        model_predictions.append(int(residual.is_anomaly))
        scores.append(float(residual.score))
        if position not in anomaly_indices:
            history_residuals.append(residual.residual)
    calibration_end = len(test) // 2
    calibration_indices = list(range(calibration_end))
    test_indices = list(range(calibration_end, len(test)))
    calibration = _choose_f1_threshold(
        [labels[index] for index in calibration_indices],
        [scores[index] for index in calibration_indices],
    )
    calibrated_predictions = (np.asarray(scores) >= calibration["threshold"]).astype(int)
    calibration["test_metrics"] = classification_metrics(
        [labels[index] for index in test_indices],
        calibrated_predictions[test_indices].tolist(),
    )
    calibration["calibration_positions"] = calibration_indices
    calibration["test_positions"] = test_indices
    calibration["score_quantiles"] = {
        "normal": {
            str(q): float(np.quantile(np.asarray(scores)[np.asarray(labels) == 0], q))
            for q in (0.5, 0.9, 0.95, 0.99)
        },
        "anomalous": {
            str(q): float(np.quantile(np.asarray(scores)[np.asarray(labels) == 1], q))
            for q in (0.0, 0.1, 0.5, 0.9, 1.0)
        },
    }
    calibration["source"] = "synthetic-seasonal-metrics-v1"
    calibration["selected_at"] = "2026-12-22"
    return {
        "dataset": "synthetic-seasonal-metrics-v1",
        "split": {"train": [0, split - 1], "test": [split, observations - 1], "shuffle": False},
        "forecasting": results,
        **arima_analysis,
        "anomaly_detection": {
            "injected_anomalies": len(anomaly_indices),
            "static_threshold_baseline": classification_metrics(labels, static_predictions),
            "prediction_interval_and_mad": classification_metrics(labels, model_predictions),
            "fixed_threshold": 0.72,
            "threshold_calibration": calibration,
        },
    }


def _pair_metrics(groups: list[list[AnomalyEvent]], truth: dict[str, str]) -> dict[str, float]:
    predicted_pairs = set()
    truth_pairs = set()
    event_ids = sorted(truth)
    for group in groups:
        ids = sorted(item.event_id for item in group)
        for index, first in enumerate(ids):
            for second in ids[index + 1 :]:
                predicted_pairs.add((first, second))
    for index, first in enumerate(event_ids):
        for second in event_ids[index + 1 :]:
            if truth[first] == truth[second]:
                truth_pairs.add((first, second))
    true_positive = len(predicted_pairs & truth_pairs)
    precision = true_positive / len(predicted_pairs) if predicted_pairs else 0.0
    recall = true_positive / len(truth_pairs) if truth_pairs else 0.0
    return {"pair_precision": precision, "pair_recall": recall}


def _correlation_experiment() -> dict[str, Any]:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = []
    truth = {}
    for incident_number in range(3):
        for offset, (service, source) in enumerate(
            [("database", "metrics"), ("payment-service", "logs"), ("api-gateway", "metrics")]
        ):
            timestamp = base + timedelta(hours=incident_number, seconds=offset * 20)
            event = AnomalyEvent(
                event_id=f"incident-{incident_number}-{service}",
                source=cast(Literal["logs", "metrics"], source),
                detector="evaluation",
                service=service,
                anomaly_type="evaluation_anomaly",
                timestamp=timestamp,
                window_start=timestamp,
                window_end=timestamp + timedelta(minutes=1),
                severity="high",
                score=0.85,
            )
            events.append(event)
            truth[event.event_id] = f"incident-{incident_number}"
    unrelated = AnomalyEvent(
        event_id="unrelated",
        source="metrics",
        detector="evaluation",
        service="unrelated",
        anomaly_type="evaluation_anomaly",
        timestamp=base + timedelta(seconds=10),
        window_start=base,
        window_end=base + timedelta(minutes=1),
        severity="high",
        score=0.85,
    )
    events.append(unrelated)
    truth[unrelated.event_id] = "unrelated"
    temporal = correlate_events(events, {name: set() for name in truth}, 120)
    # Force the baseline to use time only, rather than the event ID-based service graph above.
    temporal = []
    ordered = sorted(events, key=lambda item: item.timestamp)
    current = []
    for event in ordered:
        if current and (event.timestamp - current[-1].timestamp).total_seconds() > 120:
            temporal.append(current)
            current = []
        current.append(event)
    if current:
        temporal.append(current)
    graph = {
        "api-gateway": {"payment-service"},
        "payment-service": {"api-gateway", "database"},
        "database": {"payment-service"},
        "unrelated": set(),
    }
    proposed = correlate_events(events, graph, 120)
    return {
        "dataset": "synthetic-correlated-incidents-v1",
        "temporal_only": _pair_metrics(temporal, truth),
        "temporal_dependency_cross_signal": _pair_metrics(proposed, truth),
        "independent_detection_incident_count": len(events),
        "correlated_incident_count": len(proposed),
        "duplicate_alert_reduction": 1 - len(proposed) / len(events),
    }


def run_evaluation(include_arima: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(20261218)
    return {
        "experiment_timestamp": utc_now().isoformat(),
        "random_seed": 20261218,
        "log_anomaly_detection": _log_experiment(rng),
        "metric_forecasting_and_detection": _forecast_experiment(rng, include_arima),
        "forecast_interval_calibration": _conformal_experiment(rng),
        "failure_correlation": _correlation_experiment(),
        "limitations": [
            "Synthetic results demonstrate reproducibility, not production performance.",
            "Forecast tests use fixed origins; online detection uses rolling expectations.",
            "Anomaly scores and probable-cause confidence are not calibrated probabilities.",
            "PRD F1 targets require independent validation on labelled operational workloads.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible synthetic ML evaluation")
    parser.add_argument("--output", default="reports/synthetic-evaluation.json")
    parser.add_argument("--include-arima", action="store_true")
    args = parser.parse_args()
    report = run_evaluation(args.include_arima)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
