import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from predictive_observability.config import DEFAULT_ARIMA_ORDERS
from predictive_observability.correlation import correlate_events
from predictive_observability.domain import AnomalyEvent, utc_now
from predictive_observability.forecasting import (
    SeasonalNaiveForecaster,
    create_forecaster,
    finite_forecast,
    regression_metrics,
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
        return pd.DataFrame(rows, columns=FEATURE_NAMES)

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
        predicted, lower, upper = model.predict(len(test))
        results[algorithm] = regression_metrics(test, predicted, lower, upper)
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

    anomaly_indices = set(range(30, len(test), 45))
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
        if position not in anomaly_indices:
            history_residuals.append(residual.residual)
    return {
        "dataset": "synthetic-seasonal-metrics-v1",
        "split": {"train": [0, split - 1], "test": [split, observations - 1], "shuffle": False},
        "forecasting": results,
        **arima_analysis,
        "anomaly_detection": {
            "injected_anomalies": len(anomaly_indices),
            "static_threshold_baseline": classification_metrics(labels, static_predictions),
            "prediction_interval_and_mad": classification_metrics(labels, model_predictions),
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
                source=source,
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
