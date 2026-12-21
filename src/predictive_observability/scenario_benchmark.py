"""Offline scenario-correlation benchmark and probable-cause weight sensitivity."""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np

from predictive_observability.config import PlatformConfig
from predictive_observability.correlation import correlate_events, rank_probable_cause
from predictive_observability.domain import AnomalyEvent, utc_now

BASE_WEIGHTS = (0.45, 0.35, 0.20)
SCENARIO_TARGETS = {
    "SIM-01": "payment-service",
    "SIM-02": "payment-service",
    "SIM-03": "payment-service",
    "SIM-04": "api-gateway",
    "SIM-05": "database",
    "SIM-06": "auth-service",
    "SIM-07": "payment-service",
    "SIM-08": "api-gateway",
    "SIM-09": "database",
    "SIM-10": "background-worker",
}


def _event(
    event_id: str,
    *,
    service: str,
    source: Literal["logs", "metrics"],
    anomaly_type: str,
    timestamp: datetime,
    score: float = 0.9,
) -> AnomalyEvent:
    return AnomalyEvent(
        event_id=event_id,
        source=source,
        detector=f"scenario-{source}",
        service=service,
        anomaly_type=anomaly_type,
        timestamp=timestamp,
        window_start=timestamp - timedelta(seconds=30),
        window_end=timestamp,
        severity="high",
        score=score,
        evidence={"scenario_event": True, "actual": 90, "predicted": 40},
    )


def _pair_metrics(groups: list[list[AnomalyEvent]], expected_ids: set[str]) -> dict[str, float]:
    predicted_pairs = set()
    for group in groups:
        ids = sorted(event.event_id for event in group)
        for index, first in enumerate(ids):
            for second in ids[index + 1 :]:
                predicted_pairs.add((first, second))
    expected = sorted(expected_ids)
    truth_pairs = {
        (first, second) for index, first in enumerate(expected) for second in expected[index + 1 :]
    }
    true_positive = len(predicted_pairs & truth_pairs)
    return {
        "pair_precision": true_positive / len(predicted_pairs) if predicted_pairs else 0.0,
        "pair_recall": true_positive / len(truth_pairs) if truth_pairs else 0.0,
    }


def _scenario_events(
    config: PlatformConfig,
    scenario_id: str,
    target: str,
    repeat: int,
) -> tuple[list[AnomalyEvent], set[str], set[str]]:
    scenario = config.scenarios[scenario_id]
    rng = np.random.default_rng(20261221 + repeat * 101 + int(scenario_id.split("-")[1]))
    base = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=repeat * 10)
    jitter = int(rng.integers(0, 11))
    events: list[AnomalyEvent] = []
    expected_types = set()
    for index, metric in enumerate(scenario.expected_metrics):
        anomaly_type = f"{metric}_forecast_deviation"
        expected_types.add(anomaly_type)
        events.append(
            _event(
                f"{scenario_id}-{repeat}-target-metric-{index}",
                service=target,
                source="metrics",
                anomaly_type=anomaly_type,
                timestamp=base + timedelta(seconds=jitter),
            )
        )
    for index, log_type in enumerate(scenario.expected_logs):
        expected_types.add(log_type)
        events.append(
            _event(
                f"{scenario_id}-{repeat}-target-log-{index}",
                service=target,
                source="logs",
                anomaly_type=log_type,
                timestamp=base + timedelta(seconds=jitter + 5),
            )
        )
    related_ids = {event.event_id for event in events}
    dependents = sorted(config.dependency_graph().get(target, set()))
    for index, dependent in enumerate(dependents):
        event = _event(
            f"{scenario_id}-{repeat}-dependent-{index}",
            service=dependent,
            source="metrics",
            anomaly_type="http_response_duration_seconds_forecast_deviation",
            timestamp=base + timedelta(seconds=jitter + 20 + index * 10),
        )
        events.append(event)
        related_ids.add(event.event_id)
    unrelated = next(
        (
            service
            for service in sorted(config.services)
            if service != target and service not in dependents
        ),
        None,
    )
    if unrelated:
        events.append(
            _event(
                f"{scenario_id}-{repeat}-unrelated",
                service=unrelated,
                source="logs",
                anomaly_type="unrelated_anomaly",
                timestamp=base + timedelta(seconds=jitter + 8),
            )
        )
    return events, related_ids, expected_types


def run_scenario_benchmark(
    config: PlatformConfig,
    *,
    repeats: int = 5,
    weights: tuple[float, float, float] = BASE_WEIGHTS,
) -> dict[str, Any]:
    """Replay each configured scenario and score correlation/probable cause."""
    dependencies = {name: set(item.dependencies) for name, item in config.services.items()}
    graph = config.dependency_graph()
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for scenario_id, target in SCENARIO_TARGETS.items():
        scenario_rows: list[dict[str, Any]] = []
        for repeat in range(repeats):
            events, related_ids, expected_types = _scenario_events(
                config, scenario_id, target, repeat
            )
            groups = correlate_events(events, graph, 120)
            target_groups = [
                group for group in groups if any(event.service == target for event in group)
            ]
            main_group = max(
                target_groups,
                key=lambda group: (
                    sum(event.service == target for event in group),
                    -min(event.timestamp for event in group).timestamp(),
                ),
                default=[],
            )
            cause, confidence, ranking = rank_probable_cause(
                main_group, dependencies, weights=weights
            )
            cause_service = cause.split(":", 1)[0] if cause else None
            observed_types = {event.anomaly_type for event in main_group}
            recall = len(expected_types & observed_types) / len(expected_types)
            row = {
                "scenario": scenario_id,
                "repeat": repeat,
                "target_service": target,
                "top1_correct": cause_service == target,
                "anomaly_recall": recall,
                "duplicate_incident": len(target_groups) > 1,
                "target_group_count": len(target_groups),
                "confidence": confidence,
                "probable_cause": cause,
                "expected_types": sorted(expected_types),
                "observed_types": sorted(observed_types),
                "pair_metrics": _pair_metrics(groups, related_ids),
            }
            rows.append(row)
            scenario_rows.append(row)
        summaries.append(
            {
                "scenario": scenario_id,
                "target_service": target,
                "runs": repeats,
                "top1_accuracy": float(np.mean([row["top1_correct"] for row in scenario_rows])),
                "anomaly_recall": float(np.mean([row["anomaly_recall"] for row in scenario_rows])),
                "duplicate_incident_rate": float(
                    np.mean([row["duplicate_incident"] for row in scenario_rows])
                ),
                "exactly_one_target_incident_rate": float(
                    np.mean([row["target_group_count"] == 1 for row in scenario_rows])
                ),
                "pair_precision": float(
                    np.mean([row["pair_metrics"]["pair_precision"] for row in scenario_rows])
                ),
                "pair_recall": float(
                    np.mean([row["pair_metrics"]["pair_recall"] for row in scenario_rows])
                ),
            }
        )
    return {
        "experiment_timestamp": utc_now().isoformat(),
        "benchmark": "offline scenario-correlation replay",
        "repeats_per_scenario": repeats,
        "weights": {
            "timing": weights[0],
            "dependency": weights[1],
            "signal_diversity": weights[2],
        },
        "scenarios": summaries,
        "runs": rows,
        "aggregate": {
            "top1_accuracy": float(np.mean([row["top1_correct"] for row in rows])),
            "anomaly_recall": float(np.mean([row["anomaly_recall"] for row in rows])),
            "duplicate_incident_rate": float(np.mean([row["duplicate_incident"] for row in rows])),
            "exactly_one_target_incident_rate": float(
                np.mean([row["target_group_count"] == 1 for row in rows])
            ),
        },
        "limitations": [
            "Offline replay of configured scenario signals, not a live stack reset/injection.",
            "Weights affect probable-cause ranking only; grouping uses temporal/dependency rules.",
            "Detection recall is represented by the configured expected signal events.",
        ],
    }


def weight_sensitivity(config: PlatformConfig, *, repeats: int = 5) -> dict[str, Any]:
    variants = [("baseline", BASE_WEIGHTS)]
    for index, name in enumerate(("timing", "dependency", "signal_diversity")):
        for delta in (-0.15, 0.15):
            weights = list(BASE_WEIGHTS)
            weights[index] = max(0.0, weights[index] + delta)
            variants.append((f"{name}_{delta:+.2f}", (weights[0], weights[1], weights[2])))
    rows = []
    for name, weights in variants:
        report = run_scenario_benchmark(config, repeats=repeats, weights=weights)
        rows.append(
            {
                "variant": name,
                "weights": report["weights"],
                "top1_accuracy": report["aggregate"]["top1_accuracy"],
                "anomaly_recall": report["aggregate"]["anomaly_recall"],
                "duplicate_incident_rate": report["aggregate"]["duplicate_incident_rate"],
                "exactly_one_target_incident_rate": report["aggregate"][
                    "exactly_one_target_incident_rate"
                ],
            }
        )
    return {
        "experiment_timestamp": utc_now().isoformat(),
        "method": "one-at-a-time weight perturbation of +/- 0.15",
        "rows": rows,
    }
