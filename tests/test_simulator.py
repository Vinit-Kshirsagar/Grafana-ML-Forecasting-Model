import json

from prometheus_client import REGISTRY

from predictive_observability.simulator import TelemetryState


def test_simulator_observes_a_duration_for_each_generated_request(tmp_path):
    service = "simulated-latency-test"
    state = TelemetryState(service, log_file=tmp_path / "latency.log")
    state.tick()
    state.activate("traffic_surge", 60)
    values = state.tick()
    labels = {"service": service, "environment": state.environment}
    duration_count = REGISTRY.get_sample_value("demo_http_request_duration_seconds_count", labels)
    request_count = REGISTRY.get_sample_value(
        "demo_http_requests_total", {**labels, "route": "/demo"}
    )
    assert duration_count == request_count
    assert duration_count is not None and duration_count >= round(values["rps"] * 2)


def test_simulator_generates_structured_logs_and_failure_effects(tmp_path):
    state = TelemetryState("payment-service", log_file=tmp_path / "payment.log")
    normal = state.tick()
    state.activate("database_connection_failures", 60)
    failed = state.tick()
    assert failed["error_rate"] > normal["error_rate"] + 20
    lines = (tmp_path / "payment.log").read_text().splitlines()
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["service"] == "payment-service"
    assert first["event"] == "request_completed"
    assert first["route"] == "/demo"
    assert second["event"] == "database_connection_failed"
    assert second["level"] == "ERROR"
    assert second["trace_id"]
    state.deactivate("database_connection_failures")
    assert state.active_scenarios() == []


def test_all_failure_scenarios_are_bounded(tmp_path):
    state = TelemetryState("test-service", log_file=tmp_path / "test.log")
    for scenario in [
        "cpu_spike",
        "memory_spike",
        "traffic_surge",
        "slow_database_queries",
        "auth_failures",
        "service_downtime",
        "network_degradation",
        "disk_growth",
        "worker_backlog",
    ]:
        state.scenarios.clear()
        state.activate(scenario, 60)
        values = state.tick()
        assert 0 <= values["cpu"] <= 100
        assert 0 <= values["memory"] <= 100
        assert values["duration"] > 0
