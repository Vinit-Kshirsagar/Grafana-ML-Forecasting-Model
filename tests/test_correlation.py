from datetime import timedelta

from conftest import make_event

from predictive_observability.correlation import (
    CorrelationEngine,
    build_incident,
    correlate_events,
    rank_probable_cause,
)

GRAPH = {
    "api-gateway": {"payment-service"},
    "payment-service": {"api-gateway", "database"},
    "database": {"payment-service"},
    "unrelated": set(),
}
DEPENDENCIES = {
    "api-gateway": {"payment-service"},
    "payment-service": {"database"},
    "database": set(),
    "unrelated": set(),
}


def test_correlation_uses_time_dependencies_and_cross_signal(base_time):
    first = make_event("database", "database", "metrics", base_time)
    second = make_event("payment", "payment-service", "logs", base_time + timedelta(seconds=30))
    third = make_event("unrelated", "unrelated", "metrics", base_time + timedelta(seconds=20))
    groups = correlate_events([third, second, first], GRAPH, 120)
    assert sorted(len(group) for group in groups) == [1, 2]
    correlated = next(group for group in groups if len(group) == 2)
    incident = build_incident(correlated, GRAPH, DEPENDENCIES)
    assert set(incident.affected_services) == {"database", "payment-service"}
    assert len(incident.anomaly_ids) == 2
    assert incident.probable_cause
    assert incident.recommendations
    assert 0 <= incident.confidence <= 0.9


def test_probable_cause_ranking_is_explainable(base_time):
    events = [
        make_event("database", "database", "metrics", base_time),
        make_event("api", "api-gateway", "logs", base_time + timedelta(minutes=1)),
    ]
    cause, confidence, ranking = rank_probable_cause(events, DEPENDENCIES)
    assert cause.startswith("database:")
    assert ranking[0]["dependent_service_reach"] >= 1
    assert confidence < 1


def test_repository_correlation_deduplicates_and_groups(repository, base_time):
    events = [
        make_event("one", "database", "metrics", base_time, "medium", 0.7),
        make_event(
            "two", "payment-service", "logs", base_time + timedelta(seconds=20), "medium", 0.72
        ),
        make_event("low", "unrelated", "metrics", base_time, "low", 0.4),
    ]
    assert len(repository.save_anomalies(events)) == 3
    assert len(repository.save_anomalies(events)) == 0
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES, 120)
    touched = engine.process(base_time - timedelta(hours=1))
    assert len(touched) == 1
    incidents, total = repository.list_incidents()
    assert total == 1
    assert len(incidents[0].anomaly_ids) == 2
    assert repository.get_anomaly("low").incident_id is None
    assert engine.process(base_time - timedelta(hours=1)) == []


def test_low_event_attaches_to_existing_incident_and_service_filter_paginates(
    repository, base_time
):
    initial = make_event("initial", "database", "metrics", base_time, "high", 0.9)
    repository.save_anomalies([initial])
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES, 120)
    incident_id = engine.process(base_time - timedelta(hours=1))[0]
    follow_up = make_event(
        "follow-up", "payment-service", "logs", base_time + timedelta(seconds=30), "low", 0.3
    )
    repository.save_anomalies([follow_up])
    assert engine.process(base_time - timedelta(hours=1)) == [incident_id]
    assert repository.get_anomaly("follow-up").incident_id == incident_id
    items, total = repository.list_incidents(service="payment-service", limit=1, offset=0)
    assert total == 1
    assert items[0].incident_id == incident_id
    assert repository.list_incidents(service="unrelated", limit=1, offset=0)[1] == 0


def test_schema_backfills_services_and_correlation_preserves_lifecycle(repository, base_time):
    from sqlalchemy import text

    event = make_event("backfill-event", "database", "metrics", base_time)
    repository.save_anomalies([event])
    incident = build_incident([event], GRAPH, DEPENDENCIES)
    repository.save_incident(incident, is_new=True)
    repository.attach_anomalies(incident.incident_id, [event.event_id])
    with repository.database.engine.begin() as connection:
        connection.execute(text("DELETE FROM incident_services"))
    repository.database.create_schema()
    assert repository.list_incidents(service="database")[1] == 1

    repository.transition_incident(incident.incident_id, "investigating")
    repository.save_incident(incident, is_new=False)
    assert repository.get_incident(incident.incident_id).status == "investigating"
