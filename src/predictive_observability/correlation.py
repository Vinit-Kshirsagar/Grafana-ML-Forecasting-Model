from collections import defaultdict
from datetime import datetime
from math import isfinite
from typing import Any
from uuid import uuid4

from predictive_observability.config import DEFAULT_CORRELATION_MAX_SPAN_SECONDS
from predictive_observability.domain import (
    AnomalyEvent,
    Incident,
    severity_for_score,
    utc_now,
)

_SEVERITY_RANK = {"informational": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
_RELATED_INCREASING_METRICS = {
    frozenset(("cpu_usage_percent", "http_response_duration_seconds")),
    frozenset(("active_connections", "http_error_rate_percent")),
}


def services_related(first: str, second: str, graph: dict[str, set[str]]) -> bool:
    return first == second or second in graph.get(first, set()) or first in graph.get(second, set())


def _observed_increase(event: AnomalyEvent) -> bool:
    actual = event.evidence.get("actual")
    predicted = event.evidence.get("predicted")
    return (
        isinstance(actual, (int, float))
        and isinstance(predicted, (int, float))
        and isfinite(actual)
        and isfinite(predicted)
        and actual > predicted
    )


def _compatible_metrics(first: AnomalyEvent, second: AnomalyEvent) -> bool:
    if (
        first.service != second.service
        or first.source != "metrics"
        or second.source != "metrics"
        or first.anomaly_type == second.anomaly_type
    ):
        return True
    suffix = "_forecast_deviation"
    if not (first.anomaly_type.endswith(suffix) and second.anomaly_type.endswith(suffix)):
        return False
    pair = frozenset(
        (first.anomaly_type.removesuffix(suffix), second.anomaly_type.removesuffix(suffix))
    )
    return (
        pair in _RELATED_INCREASING_METRICS
        and _observed_increase(first)
        and _observed_increase(second)
    )


def _events_related(
    first: AnomalyEvent, second: AnomalyEvent, graph: dict[str, set[str]], window_seconds: int
) -> bool:
    if (
        first.dedup_key == second.dedup_key
        or abs((first.timestamp - second.timestamp).total_seconds()) > window_seconds
        or not services_related(first.service, second.service, graph)
    ):
        return False
    if first.service == second.service and first.source == second.source == "logs":
        return first.detector != second.detector or first.anomaly_type == second.anomaly_type
    return _compatible_metrics(first, second)


def _groups_compatible(first: list[AnomalyEvent], second: list[AnomalyEvent]) -> bool:
    # Shared logs or dependency edges cannot bridge incompatible metrics from one service.
    return all(
        _compatible_metrics(left, right)
        for left in first
        if left.source == "metrics"
        for right in second
        if right.source == "metrics"
    )


def correlate_events(
    events: list[AnomalyEvent],
    graph: dict[str, set[str]],
    window_seconds: int = 120,
    *,
    max_span_seconds: int = DEFAULT_CORRELATION_MAX_SPAN_SECONDS,
) -> list[list[AnomalyEvent]]:
    """Group related events while bounding each component's total time span."""
    unique: dict[str, AnomalyEvent] = {}
    for event in events:
        unique.setdefault(event.dedup_key, event)
    ordered = sorted(unique.values(), key=lambda item: item.timestamp)
    parent = list(range(len(ordered)))
    first_seen = [event.timestamp for event in ordered]
    last_seen = first_seen.copy()
    members = [[event] for event in ordered]

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first == root_second:
            return
        earliest = min(first_seen[root_first], first_seen[root_second])
        latest = max(last_seen[root_first], last_seen[root_second])
        if (latest - earliest).total_seconds() > max_span_seconds or not _groups_compatible(
            members[root_first], members[root_second]
        ):
            return
        parent[root_second] = root_first
        first_seen[root_first] = earliest
        last_seen[root_first] = latest
        members[root_first].extend(members[root_second])
        members[root_second].clear()

    for first, event in enumerate(ordered):
        for second in range(first + 1, len(ordered)):
            other = ordered[second]
            elapsed = (other.timestamp - event.timestamp).total_seconds()
            if elapsed > window_seconds:
                break
            if _events_related(event, other, graph, window_seconds):
                union(first, second)

    groups: dict[int, list[AnomalyEvent]] = defaultdict(list)
    for index, event in enumerate(ordered):
        groups[find(index)].append(event)
    return sorted(groups.values(), key=lambda group: min(item.timestamp for item in group))


def _dependent_reach(service: str, dependencies: dict[str, set[str]]) -> int:
    dependents: dict[str, set[str]] = defaultdict(set)
    for dependent, required_services in dependencies.items():
        for required in required_services:
            dependents[required].add(dependent)
    visited: set[str] = set()

    def visit(current: str) -> None:
        for dependent in dependents.get(current, set()):
            if dependent not in visited:
                visited.add(dependent)
                visit(dependent)

    visit(service)
    return len(visited)


def rank_probable_cause(
    events: list[AnomalyEvent],
    dependencies: dict[str, set[str]],
    *,
    weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
) -> tuple[str | None, float, list[dict[str, Any]]]:
    """Explainable heuristic ranking; confidence is not a calibrated probability."""
    if not events:
        return None, 0.0, []
    if len(weights) != 3 or any(weight < 0 for weight in weights):
        raise ValueError("Probable-cause weights must be three non-negative numbers")
    timing_weight, dependency_weight, diversity_weight = weights
    first_seen = min(item.timestamp for item in events)
    last_seen = max(item.timestamp for item in events)
    duration = max((last_seen - first_seen).total_seconds(), 1.0)
    reaches = {
        service: _dependent_reach(service, dependencies) for service in {e.service for e in events}
    }
    max_reach = max(reaches.values(), default=1) or 1
    source_count = len({item.source for item in events})
    ranking: list[dict[str, Any]] = []
    for service in sorted({item.service for item in events}):
        service_events = [item for item in events if item.service == service]
        earliest = min(item.timestamp for item in service_events)
        timing = 1 - min(1, (earliest - first_seen).total_seconds() / duration)
        dependency = reaches[service] / max_reach
        signal_diversity = len({item.source for item in service_events}) / max(source_count, 1)
        score = (
            timing_weight * timing
            + dependency_weight * dependency
            + diversity_weight * signal_diversity
        )
        ranking.append(
            {
                "service": service,
                "score": round(score, 4),
                "earliest_event": earliest.isoformat(),
                "dependent_service_reach": reaches[service],
                "contributing_anomalies": [item.event_id for item in service_events],
            }
        )
    ranking.sort(key=lambda item: (-item["score"], item["earliest_event"], item["service"]))
    selected = ranking[0]
    selected_event = min(
        (item for item in events if item.service == selected["service"]),
        key=lambda item: item.timestamp,
    )
    cause = f"{selected['service']}:{selected_event.anomaly_type}"
    confidence = min(
        0.90, 0.40 + 0.20 * selected["score"] + 0.10 * source_count + 0.05 * (len(events) > 2)
    )
    return cause, round(confidence, 4), ranking


def investigation_recommendations(events: list[AnomalyEvent]) -> list[str]:
    text = " ".join(
        f"{item.service} {item.anomaly_type} {item.evidence}" for item in events
    ).lower()
    recommendations: list[str] = []

    def add(condition: bool, recommendation: str) -> None:
        if condition and recommendation not in recommendations:
            recommendations.append(recommendation)

    add(
        "database" in text and ("cpu" in text or "timeout" in text),
        "Inspect database queries, connection pools, and resource utilisation.",
    )
    add("memory" in text, "Investigate memory growth, recent restarts, and possible leaks.")
    add(
        "latency" in text or "duration" in text or "slow" in text,
        "Compare service and downstream dependency latency; inspect recent deployments.",
    )
    add(
        "auth" in text,
        "Review authentication failure logs and recent identity/application changes.",
    )
    add(
        "disk" in text,
        "Inspect storage growth and remaining capacity; do not delete data automatically.",
    )
    add(
        "error" in text or "log" in text,
        "Review the linked log templates and representative records in Loki.",
    )
    add(
        "predictive_" in text,
        "Validate the forecast against current trends before taking preventative action.",
    )
    if not recommendations:
        recommendations.append(
            "Inspect the linked telemetry and recent changes for the affected services."
        )
    return recommendations


def build_incident(
    events: list[AnomalyEvent],
    graph: dict[str, set[str]],
    dependencies: dict[str, set[str]],
    existing: Incident | None = None,
    *,
    weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
) -> Incident:
    if not events:
        raise ValueError("An incident requires at least one anomaly")
    cause, confidence, ranking = rank_probable_cause(events, dependencies, weights=weights)
    affected_services = {item.service for item in events}
    if existing:
        affected_services.update(existing.affected_services)
    max_score = max(item.score for item in events)
    severity = severity_for_score(max_score, "high", len(events))
    existing_severity = existing.severity if existing else "informational"
    if _SEVERITY_RANK[existing_severity] > _SEVERITY_RANK[severity]:
        severity = existing_severity
    cause_service = cause.split(":", 1)[0] if cause else min(affected_services)
    now = utc_now()
    evidence = [
        {
            "event_id": item.event_id,
            "timestamp": item.timestamp.isoformat(),
            "service": item.service,
            "source": item.source,
            "detector": item.detector,
            "anomaly_type": item.anomaly_type,
            "score": item.score,
            "telemetry": item.evidence,
        }
        for item in events
    ]
    return Incident(
        incident_id=existing.incident_id if existing else str(uuid4()),
        title=f"Possible {cause_service} degradation affecting {len(affected_services)} service(s)",
        severity=severity,
        status=existing.status if existing else "open",
        first_seen=min(item.timestamp for item in events),
        last_seen=max(item.timestamp for item in events),
        affected_services=sorted(affected_services),
        anomaly_ids=[item.event_id for item in events],
        probable_cause=cause,
        confidence=confidence,
        evidence=[{"probable_cause_ranking": ranking}, *evidence],
        recommendations=investigation_recommendations(events),
        created_at=existing.created_at if existing else now,
        updated_at=now,
    )


class CorrelationEngine:
    def __init__(
        self,
        repository: Any,
        graph: dict[str, set[str]],
        dependencies: dict[str, set[str]],
        window_seconds: int = 120,
        *,
        max_span_seconds: int = DEFAULT_CORRELATION_MAX_SPAN_SECONDS,
        cause_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    ):
        self.repository = repository
        self.graph = graph
        self.dependencies = dependencies
        self.window_seconds = window_seconds
        self.max_span_seconds = max_span_seconds
        self.cause_weights = cause_weights

    def _matching_incident(
        self, group: list[AnomalyEvent], incidents: list[Incident]
    ) -> tuple[Incident, list[AnomalyEvent]] | None:
        group_start = min(item.timestamp for item in group)
        group_end = max(item.timestamp for item in group)
        candidates = []
        for incident in incidents:
            gap = max(
                (group_start - incident.last_seen).total_seconds(),
                (incident.first_seen - group_end).total_seconds(),
                0,
            )
            combined_span = max(group_end, incident.last_seen) - min(
                group_start, incident.first_seen
            )
            if gap > self.window_seconds or combined_span.total_seconds() > self.max_span_seconds:
                continue
            existing_events = self.repository.incident_anomalies(incident.incident_id)
            distances = (
                abs((event.timestamp - existing.timestamp).total_seconds())
                for event in group
                for existing in existing_events
                if _events_related(event, existing, self.graph, self.window_seconds)
            )
            closest = min(distances, default=None)
            if closest is not None and _groups_compatible(group, existing_events):
                candidates.append((closest, incident, existing_events))
        if not candidates:
            return None
        _, incident, existing_events = min(
            candidates, key=lambda item: (item[0], item[1].first_seen, item[1].incident_id)
        )
        return incident, existing_events

    @staticmethod
    def _should_create(group: list[AnomalyEvent]) -> bool:
        highest = max(_SEVERITY_RANK[item.severity] for item in group)
        signals = {(item.service, item.source, item.anomaly_type) for item in group}
        return highest >= _SEVERITY_RANK["high"] or (
            len(signals) >= 2 and max(item.score for item in group) >= 0.45
        )

    def process(self, since: datetime) -> list[str]:
        pending = self.repository.unassigned_anomalies(since)
        open_incidents = self.repository.open_incidents()
        touched: list[str] = []
        for group in correlate_events(
            pending, self.graph, self.window_seconds, max_span_seconds=self.max_span_seconds
        ):
            match = self._matching_incident(group, open_incidents)
            if match is None and not self._should_create(group):
                continue
            existing, existing_events = match if match else (None, [])
            all_events = existing_events + group
            incident = build_incident(
                all_events, self.graph, self.dependencies, existing, weights=self.cause_weights
            )
            saved = self.repository.save_incident(
                incident,
                is_new=existing is None,
                new_anomaly_ids=[item.event_id for item in group],
                expected_updated_at=existing.updated_at if existing else None,
            )
            if not saved:
                open_incidents = self.repository.open_incidents()
                continue
            touched.append(incident.incident_id)
            open_incidents = [
                item for item in open_incidents if item.incident_id != incident.incident_id
            ] + [incident]
        return list(dict.fromkeys(touched))
