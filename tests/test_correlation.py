from datetime import timedelta

import pytest
from conftest import make_event
from sqlalchemy import event as sqlalchemy_event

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


@pytest.mark.parametrize(
    ("offsets", "expected_sizes"),
    [((0, 90, 180), [3]), ((0, 90, 180, 270), [3, 1]), ((0, 121), [1, 1])],
)
def test_batch_grouping_limits_total_span_and_keeps_pair_proximity(
    base_time, offsets, expected_sizes
):
    events = [
        make_event(
            str(offset),
            "payment-service",
            "metrics" if index % 2 == 0 else "logs",
            base_time + timedelta(seconds=offset),
        )
        for index, offset in enumerate(offsets)
    ]
    groups = correlate_events(events, GRAPH, 120, max_span_seconds=180)

    assert [len(group) for group in groups] == expected_sizes
    assert all(
        (group[-1].timestamp - group[0].timestamp).total_seconds() <= 180 for group in groups
    )


def test_matching_accepts_updates_until_total_span_then_creates_new_incident(repository, base_time):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES, 120, max_span_seconds=180)
    initial = make_event("initial-cpu", timestamp=base_time)
    repository.save_anomalies([initial])
    incident_id = engine.process(base_time)[0]

    for offset in (90, 180):
        followup = make_event(
            f"continued-{offset}",
            timestamp=base_time + timedelta(seconds=offset),
            severity="low",
            score=0.30,
        )
        repository.save_anomalies([followup])
        assert engine.process(base_time) == [incident_id]

    memory = make_event(
        "new-memory",
        timestamp=base_time + timedelta(seconds=181),
        anomaly_type="memory_usage_percent_forecast_deviation",
    )
    repository.save_anomalies([memory])
    new_id = engine.process(base_time)[0]

    assert new_id != incident_id
    initial_incident = repository.get_incident(incident_id)
    assert initial_incident.first_seen == base_time
    assert initial_incident.last_seen == base_time + timedelta(seconds=180)
    assert initial_incident.anomaly_ids == ["initial-cpu", "continued-90", "continued-180"]
    assert repository.get_anomaly("new-memory").incident_id == new_id
    assert engine.process(base_time) == []


def test_matching_checks_end_of_entire_incoming_group(repository, base_time):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES, 120, max_span_seconds=180)
    initial = make_event("initial", timestamp=base_time)
    repository.save_anomalies([initial])
    incident_id = engine.process(base_time)[0]
    ongoing = make_event(
        "ongoing", timestamp=base_time + timedelta(seconds=100), severity="low", score=0.30
    )
    repository.save_anomalies([ongoing])
    assert engine.process(base_time) == [incident_id]

    incoming = [
        make_event("new-metric", timestamp=base_time + timedelta(seconds=160)),
        make_event("new-log", source="logs", timestamp=base_time + timedelta(seconds=220)),
    ]
    repository.save_anomalies(incoming)
    new_id = engine.process(base_time)[0]

    assert new_id != incident_id
    assert repository.get_incident(new_id).anomaly_ids == ["new-metric", "new-log"]
    assert repository.get_incident(incident_id).anomaly_ids == ["initial", "ongoing"]


@pytest.mark.parametrize("separate_cycles", [False, True])
@pytest.mark.parametrize(
    ("first_metric", "second_metric"),
    [
        ("cpu_usage_percent", "http_response_duration_seconds"),
        ("active_connections", "http_error_rate_percent"),
    ],
)
def test_related_same_service_metrics_can_share_a_detector_and_incident(
    repository, base_time, separate_cycles, first_metric, second_metric
):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES)
    first = make_event(
        "first",
        timestamp=base_time,
        anomaly_type=f"{first_metric}_forecast_deviation",
        severity="high" if separate_cycles else "medium",
    )
    second = make_event(
        "second",
        timestamp=base_time + timedelta(seconds=30),
        anomaly_type=f"{second_metric}_forecast_deviation",
        severity="medium",
    )
    assert first.detector == second.detector
    if separate_cycles:
        repository.save_anomalies([first])
        incident_id = engine.process(base_time)[0]
        repository.save_anomalies([second])
        assert engine.process(base_time) == [incident_id]
    else:
        repository.save_anomalies([first, second])
        incident_id = engine.process(base_time)[0]

    duplicate = second.model_copy(update={"event_id": "duplicate"})
    groups = correlate_events([first, second, duplicate], GRAPH)
    assert [[event.event_id for event in group] for group in groups] == [["first", "second"]]
    assert repository.save_anomalies([duplicate]) == []
    assert engine.process(base_time) == []
    assert repository.list_incidents()[1] == 1
    assert set(repository.get_incident(incident_id).anomaly_ids) == {"first", "second"}
    assert {event.event_id for event in repository.incident_anomalies(incident_id)} == {
        "first",
        "second",
    }


@pytest.mark.parametrize("separate_cycles", [False, True])
def test_simultaneous_unrelated_metrics_stay_separate_even_with_a_shared_log(
    repository, base_time, separate_cycles
):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES)
    cpu = make_event(
        "cpu", timestamp=base_time, anomaly_type="cpu_usage_percent_forecast_deviation"
    )
    memory = make_event(
        "memory", timestamp=base_time, anomaly_type="memory_usage_percent_forecast_deviation"
    )
    log = make_event(
        "shared-log",
        source="logs",
        timestamp=base_time + timedelta(seconds=30),
        severity="low",
        score=0.3,
    )
    if separate_cycles:
        repository.save_anomalies([cpu, log])
        engine.process(base_time)
        repository.save_anomalies([memory])
    else:
        repository.save_anomalies([cpu, memory, log])
    engine.process(base_time)

    cpu_id = repository.get_anomaly("cpu").incident_id
    memory_id = repository.get_anomaly("memory").incident_id
    assert cpu_id and memory_id and cpu_id != memory_id
    assert repository.list_incidents()[1] == 2


@pytest.mark.parametrize("evidence", [{}, {"actual": 0.1, "predicted": 0.4}])
def test_expected_metric_pair_requires_evidence_of_both_increases(base_time, evidence):
    cpu = make_event(
        "cpu", timestamp=base_time, anomaly_type="cpu_usage_percent_forecast_deviation"
    )
    latency = make_event(
        "latency",
        timestamp=base_time + timedelta(seconds=30),
        anomaly_type="http_response_duration_seconds_forecast_deviation",
    ).model_copy(update={"evidence": evidence})
    assert [len(group) for group in correlate_events([cpu, latency], GRAPH)] == [1, 1]


def test_repeated_single_signal_is_not_independent_evidence_for_creating_incident(
    repository, base_time
):
    repository.save_anomalies(
        [
            make_event(
                f"read-{offset}",
                timestamp=base_time + timedelta(seconds=offset),
                severity="medium",
            )
            for offset in (0, 60)
        ]
    )
    assert CorrelationEngine(repository, GRAPH, DEPENDENCIES).process(base_time) == []


def test_probable_cause_ranking_is_explainable(base_time):
    events = [
        make_event("database", "database", "metrics", base_time),
        make_event("api", "api-gateway", "logs", base_time + timedelta(minutes=1)),
    ]
    cause, confidence, ranking = rank_probable_cause(events, DEPENDENCIES)
    assert cause is not None and cause.startswith("database:")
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


def _set_incident_status(repository, incident_id, status):
    if status == "investigating":
        repository.transition_incident(incident_id, "investigating", "Operator triage")
    elif status in {"resolved", "closed"}:
        repository.transition_incident(incident_id, "resolved", "Operator resolution")
        if status == "closed":
            repository.transition_incident(incident_id, "closed", "Operator closure")


@pytest.mark.parametrize("status", ["open", "investigating", "resolved", "closed"])
def test_automatic_attachment_respects_operator_status_and_keeps_links(
    repository, base_time, status
):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES)
    first = make_event("initial", "database", timestamp=base_time)
    repository.save_anomalies([first])
    incident_id = engine.process(base_time)[0]
    _set_incident_status(repository, incident_id, status)
    baseline = repository.get_incident(incident_id)
    history = repository.incident_history(incident_id)
    followup = make_event(
        "eligible",
        "payment-service",
        "logs",
        base_time + timedelta(seconds=30),
    )
    repository.save_anomalies([followup])

    matched_id = engine.process(base_time)[0]

    incident = repository.get_incident(incident_id)
    assert incident.status == status
    assert repository.incident_history(incident_id) == history
    assert repository.get_anomaly(first.event_id).incident_id == incident_id
    assert repository.list_incidents(service="database")[0][0].incident_id == incident_id
    assert repository.get_anomaly(followup.event_id).incident_id == matched_id
    if status in {"open", "investigating"}:
        assert matched_id == incident_id
        assert set(incident.anomaly_ids) == {first.event_id, followup.event_id}
        assert set(incident.affected_services) == {"database", "payment-service"}
        assert repository.list_incidents(service="payment-service")[0][0].incident_id == incident_id
    else:
        assert matched_id != incident_id
        assert incident == baseline
        assert repository.get_incident(matched_id).anomaly_ids == [followup.event_id]
        assert repository.list_incidents(service="payment-service")[0][0].incident_id == matched_id


@pytest.mark.parametrize("status", ["resolved", "closed"])
def test_in_flight_match_cannot_attach_after_operator_transition(
    repository, base_time, monkeypatch, status
):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES)
    repository.save_anomalies([make_event("original", timestamp=base_time)])
    incident_id = engine.process(base_time)[0]
    followup = make_event("pending", timestamp=base_time + timedelta(seconds=30))
    repository.save_anomalies([followup])
    save = repository.save_incident

    def transition_before_save(incident, **kwargs):
        assert incident.incident_id == incident_id
        _set_incident_status(repository, incident_id, status)
        return save(incident, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(repository, "save_incident", transition_before_save)
        assert engine.process(base_time) == []

    incident = repository.get_incident(incident_id)
    assert incident.status == status
    assert incident.anomaly_ids == ["original"]
    assert repository.get_anomaly("pending").incident_id is None
    new_id = engine.process(base_time)[0]
    assert new_id != incident_id
    assert repository.get_anomaly("pending").incident_id == new_id


def test_failed_attachment_rolls_back_incident_and_service_index(repository, base_time):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES)
    repository.save_anomalies([make_event("original", timestamp=base_time)])

    def fail_attachment(_conn, _cursor, statement, _params, _context, _executemany):
        if statement.lower().startswith("update anomalies set incident_id"):
            raise RuntimeError("attachment failed")

    database = repository.database.engine
    sqlalchemy_event.listen(database, "before_cursor_execute", fail_attachment)
    try:
        with pytest.raises(RuntimeError, match="attachment failed"):
            engine.process(base_time)
    finally:
        sqlalchemy_event.remove(database, "before_cursor_execute", fail_attachment)

    assert repository.list_incidents()[1] == 0
    assert repository.list_incidents(service="payment-service")[1] == 0
    assert repository.get_anomaly("original").incident_id is None
    incident_id = engine.process(base_time)[0]
    assert repository.get_anomaly("original").incident_id == incident_id
    assert engine.process(base_time) == []


def test_competing_worker_cannot_move_an_anomaly_or_create_an_empty_incident(
    repository, base_time, monkeypatch
):
    engine = CorrelationEngine(repository, GRAPH, DEPENDENCIES)
    repository.save_anomalies([make_event("shared", timestamp=base_time)])
    save = repository.save_incident
    winner = None

    def claim_before_save(incident, **kwargs):
        nonlocal winner
        with monkeypatch.context() as patch:
            patch.setattr(repository, "save_incident", save)
            winner = engine.process(base_time)[0]
        return save(incident, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(repository, "save_incident", claim_before_save)
        assert engine.process(base_time) == []

    assert repository.list_incidents()[1] == 1
    assert repository.get_anomaly("shared").incident_id == winner
    assert repository.get_incident(winner).anomaly_ids == ["shared"]
