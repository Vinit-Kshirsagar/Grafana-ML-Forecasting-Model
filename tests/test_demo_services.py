import json
import time

import pytest
from fastapi.testclient import TestClient

from predictive_observability.checkout_store import (
    MemoryCheckoutStore,
    PostgresCheckoutStore,
    psycopg_dsn,
)
from predictive_observability.demo_runtime import FailureSwitches
from predictive_observability.gateway import create_gateway_app
from predictive_observability.payment import create_payment_app


class FakePayment:
    def __init__(self, status_code: int = 200):
        self.status_code = status_code
        self.calls: list[tuple[int, str, str]] = []

    def checkout(self, amount_cents: int, request_id: str, trace_id: str) -> int:
        self.calls.append((amount_cents, request_id, trace_id))
        return self.status_code


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_payment_failures_switch_on_and_off(tmp_path):
    log_file = tmp_path / "payment.log"
    app = create_payment_app(
        service="payment-service",
        store=MemoryCheckoutStore(),
        log_file=log_file,
        slow_query_seconds=1.25,
        burn_cpu=False,
    )
    store = app.state.store
    with TestClient(app) as client:
        healthy = client.get("/health")
        assert healthy.status_code == 200
        assert healthy.json()["database"] is True

        normal = client.post("/checkout", json={"amount_cents": 2500})
        assert normal.status_code == 200
        request_id = normal.json()["request_id"]
        assert store.rows[-1]["request_id"] == request_id
        assert events(log_file)[-1]["event"] == "request_completed"
        assert events(log_file)[-1]["route"] == "/checkout"

        for scenario, event, status in (
            ("cpu_spike", "cpu_pressure", 200),
            ("traffic_surge", "traffic_surge", 200),
            ("slow_database_queries", "slow_database_query", 200),
            ("database_connection_failures", "database_connection_failed", 503),
        ):
            switched = client.post(f"/simulate/{scenario}", json={"duration_seconds": 60})
            assert switched.status_code == 200
            assert scenario in client.get("/simulations").json()["active"]
            response = client.post("/checkout", json={"amount_cents": 1200})
            assert response.status_code == status
            checkout_lines = [line for line in events(log_file) if line["event"] == event]
            assert checkout_lines
            if status == 503:
                assert store.connection_failures == 1
                assert response.json()["detail"] == "database connection failed"
            cleared = client.delete(f"/simulate/{scenario}")
            assert cleared.status_code == 200
            assert scenario not in client.get("/simulations").json()["active"]

        restored = client.post("/checkout", json={"amount_cents": 2500})
        assert restored.status_code == 200
        assert events(log_file)[-1]["event"] == "request_completed"
        assert app.state.telemetry.published["cpu"] == 25
        assert app.state.telemetry.published["error_rate"] < 35

        rejected = client.post("/simulate/unknown_scenario", json={"duration_seconds": 60})
        assert rejected.status_code == 400


def test_gateway_and_payment_keep_all_existing_scenarios(tmp_path):
    expected = {
        "memory_spike": ("memory_pressure", "memory", 90),
        "auth_failures": ("authentication_failed", "error_rate", 20),
        "service_downtime": ("service_unavailable", "up", 0),
        "network_degradation": ("network_timeout", "network", 30_000),
        "disk_growth": ("disk_capacity_warning", "disk", 90),
        "worker_backlog": ("worker_backlog", "queue", 100),
    }
    app = create_payment_app(
        store=MemoryCheckoutStore(),
        log_file=tmp_path / "payment.log",
        burn_cpu=False,
    )
    with TestClient(app) as client:
        for scenario, (event, metric, boundary) in expected.items():
            switched = client.post(f"/simulate/{scenario}", json={"duration_seconds": 60})
            assert switched.status_code == 200, scenario
            response = client.post("/checkout", json={"amount_cents": 100})
            assert response.status_code in {200, 503}
            value = app.state.telemetry.published[metric]
            if metric in {"up", "network"}:
                assert value <= boundary
            else:
                assert value >= boundary
            assert events(tmp_path / "payment.log")[-1]["event"] == event
            assert client.delete(f"/simulate/{scenario}").status_code == 200


def test_failure_metrics_follow_the_active_switch(tmp_path):
    app = create_payment_app(
        store=MemoryCheckoutStore(),
        log_file=tmp_path / "payment.log",
        slow_query_seconds=1.25,
        burn_cpu=False,
    )
    with TestClient(app) as client:
        client.post("/simulate/cpu_spike", json={"duration_seconds": 60})
        client.post("/checkout", json={"amount_cents": 100})
        assert app.state.telemetry.published["cpu"] == 94

        client.delete("/simulate/cpu_spike")
        client.post("/simulate/traffic_surge", json={"duration_seconds": 60})
        client.post("/checkout", json={"amount_cents": 100})
        assert app.state.telemetry.published["cpu"] == 55

        client.delete("/simulate/traffic_surge")
        client.post("/simulate/slow_database_queries", json={"duration_seconds": 60})
        client.post("/checkout", json={"amount_cents": 100})
        assert app.state.store.slow_seconds[-1] == 1.25
        assert app.state.telemetry.published["duration"] >= 1.5
        assert app.state.telemetry.published["db_query"] >= 1.25

        client.delete("/simulate/slow_database_queries")
        client.post("/simulate/database_connection_failures", json={"duration_seconds": 60})
        failed = client.post("/checkout", json={"amount_cents": 100})
        assert failed.status_code == 503
        assert app.state.telemetry.published["error_rate"] >= 35
        assert app.state.telemetry.published["connections"] >= 95


def test_gateway_forwards_request_id_and_can_fail_its_own_database(tmp_path):
    payment = FakePayment()
    log_file = tmp_path / "gateway.log"
    app = create_gateway_app(
        service="api-gateway",
        store=MemoryCheckoutStore(),
        payment_client=payment,
        log_file=log_file,
        burn_cpu=False,
    )
    with TestClient(app) as client:
        response = client.post("/api/checkout", json={"amount_cents": 2500})
        assert response.status_code == 200
        request_id = response.json()["request_id"]
        assert payment.calls == [(2500, request_id, response.json()["trace_id"])]
        assert app.state.store.rows[-1]["status_code"] == 200
        assert events(log_file)[-1]["route"] == "/api/checkout"
        assert events(log_file)[-1]["request_id"] == request_id

        client.post("/simulate/database_connection_failures", json={"duration_seconds": 60})
        rejected = client.post("/api/checkout", json={"amount_cents": 900})
        assert rejected.status_code == 503
        assert len(payment.calls) == 1
        assert events(log_file)[-1]["event"] == "database_connection_failed"

        payment.status_code = 503
        client.delete("/simulate/database_connection_failures")
        upstream = client.post("/api/checkout", json={"amount_cents": 900})
        assert upstream.status_code == 503
        assert events(log_file)[-1]["event"] == "upstream_request_failed"


def test_switch_expires_and_cpu_burn_stops():
    switches = FailureSwitches("payment-service", burn_cpu=False)
    switches.activate("traffic_surge", 0.05)
    time.sleep(0.12)
    assert switches.active() == []

    burning = FailureSwitches("payment-service", burn_cpu=True)
    burning.activate("cpu_spike", 30)
    assert burning._burn_thread is not None
    assert burning._burn_thread.is_alive()
    burning.shutdown()
    assert burning._burn_thread.is_alive() is False


def test_postgres_dsn_and_connection_failure():
    assert psycopg_dsn("postgresql+psycopg://user:secret@postgres:5432/observability") == (
        "postgresql://user:secret@postgres:5432/observability"
    )
    with pytest.raises(ValueError):
        psycopg_dsn("sqlite:///./state/intelligence.db")
    store = PostgresCheckoutStore(
        "postgresql://observability:secret@127.0.0.1:1/none", "payment_checkouts"
    )
    with pytest.raises(ConnectionError, match="database connection failed"):
        store.prove_connection_failure()
