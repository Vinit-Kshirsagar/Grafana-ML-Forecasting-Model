from collections import defaultdict
from datetime import datetime
from typing import Any
from uuid import uuid4

from predictive_observability.domain import (
    AnomalyEvent,
    Incident,
    severity_for_score,
    utc_now,
)

_SEVERITY_RANK = {"informational": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def services_related(first: str, second: str, graph: dict[str, set[str]]) -> bool:
    return first == second or second in graph.get(first, set()) or first in graph.get(second, set())


def correlate_events(
    events: list[AnomalyEvent], graph: dict[str, set[str]], window_seconds: int = 120
) -> list[list[AnomalyEvent]]:
    """Connected components over temporal, service and cross-signal relationships."""
    ordered = sorted(events, key=lambda item: item.timestamp)
    parent = list(range(len(ordered)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    for first, event in enumerate(ordered):
        for second in range(first + 1, len(ordered)):
            other = ordered[second]
            elapsed = (other.timestamp - event.timestamp).total_seconds()
            if elapsed > window_seconds:
                break
            same_signal_duplicate = (
                event.source == other.source
                and event.service == other.service
                and event.detector == other.detector
            )
            if services_related(event.service, other.service, graph) and not same_signal_duplicate:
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
    events: list[AnomalyEvent], dependencies: dict[str, set[str]]
) -> tuple[str | None, float, list[dict[str, Any]]]:
    """Explainable heuristic ranking; confidence is not a calibrated probability."""
    if not events:
        return None, 0.0, []
    first_seen = min(item.timestamp for item in events)
    last_seen = max(item.timestamp for item in events)
    duration = max((last_seen - first_seen).total_seconds(), 1.0)
    reaches = {
        service: _dependent_reach(service, dependencies) for service in {e.service for e in events}
    }
    max_reach = max(reaches.values(), default=1) or 1
    source_count = len({item.source for item in events})
    ranking = []
    for service in sorted({item.service for item in events}):
        service_events = [item for item in events if item.service == service]
        earliest = min(item.timestamp for item in service_events)
        timing = 1 - min(1, (earliest - first_seen).total_seconds() / duration)
        dependency = reaches[service] / max_reach
        signal_diversity = len({item.source for item in service_events}) / max(source_count, 1)
        score = 0.45 * timing + 0.35 * dependency + 0.20 * signal_diversity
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
) -> Incident:
    if not events:
        raise ValueError("An incident requires at least one anomaly")
    cause, confidence, ranking = rank_probable_cause(events, dependencies)
    affected_services = sorted({item.service for item in events})
    max_score = max(item.score for item in events)
    severity = severity_for_score(max_score, "high", len(events))
    existing_severity = existing.severity if existing else "informational"
    if _SEVERITY_RANK[existing_severity] > _SEVERITY_RANK[severity]:
        severity = existing_severity
    cause_service = cause.split(":", 1)[0] if cause else affected_services[0]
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
        affected_services=affected_services,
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
    ):
        self.repository = repository
        self.graph = graph
        self.dependencies = dependencies
        self.window_seconds = window_seconds

    def _matching_incident(
        self, group: list[AnomalyEvent], incidents: list[Incident]
    ) -> Incident | None:
        group_services = {item.service for item in group}
        group_start = min(item.timestamp for item in group)
        candidates = []
        for incident in incidents:
            temporal_distance = abs((group_start - incident.last_seen).total_seconds())
            related = any(
                services_related(service, existing, self.graph)
                for service in group_services
                for existing in incident.affected_services
            )
            if temporal_distance <= self.window_seconds and related:
                candidates.append((temporal_distance, incident))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    @staticmethod
    def _should_create(group: list[AnomalyEvent]) -> bool:
        highest = max(_SEVERITY_RANK[item.severity] for item in group)
        return highest >= _SEVERITY_RANK["high"] or (
            len(group) >= 2 and max(item.score for item in group) >= 0.45
        )

    def process(self, since: datetime) -> list[str]:
        pending = self.repository.unassigned_anomalies(since)
        open_incidents = self.repository.open_incidents()
        touched: list[str] = []
        for group in correlate_events(pending, self.graph, self.window_seconds):
            existing = self._matching_incident(group, open_incidents)
            if existing is None and not self._should_create(group):
                continue
            all_events = (
                self.repository.incident_anomalies(existing.incident_id) + group
                if existing
                else group
            )
            incident = build_incident(all_events, self.graph, self.dependencies, existing)
            self.repository.save_incident(incident, is_new=existing is None)
            self.repository.attach_anomalies(
                incident.incident_id, [item.event_id for item in group]
            )
            touched.append(incident.incident_id)
            open_incidents = [
                item for item in open_incidents if item.incident_id != incident.incident_id
            ] + [incident]
        return list(dict.fromkeys(touched))
