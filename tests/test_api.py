from pathlib import Path

import httpx
import pytest
from conftest import make_event
from fastapi.testclient import TestClient

from predictive_observability.api import create_app
from predictive_observability.config import load_config
from predictive_observability.correlation import build_incident
from predictive_observability.settings import Settings

CONFIG = load_config("config/services.yaml")


def client(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
        service_config=Path("config/services.yaml"),
        model_dir=tmp_path / "models",
        state_dir=tmp_path / "state",
    )
    return TestClient(create_app(settings=settings, config=CONFIG))


def seed_incident(test_client, base_time):
    repository = test_client.app.state.repository
    event = make_event("event-1", timestamp=base_time)
    repository.save_anomalies([event])
    incident = build_incident(
        [event],
        CONFIG.dependency_graph(),
        {"payment-service": {"database"}, "database": set()},
    )
    repository.save_incident(incident, is_new=True)
    repository.attach_anomalies(incident.incident_id, [event.event_id])
    return incident.incident_id


def test_health_filters_metrics_and_incident_lifecycle(tmp_path, base_time):
    with client(tmp_path) as test_client:
        response = test_client.get("/health")
        assert response.status_code == 200
        assert response.json()["database"] is True
        incident_id = seed_incident(test_client, base_time)
        anomalies = test_client.get("/api/v1/anomalies", params={"service": "payment-service"})
        assert anomalies.json()["total"] == 1
        assert test_client.get("/api/v1/anomalies/event-1").json()["evidence"]["actual"] == 90
        detail = test_client.get(f"/api/v1/incidents/{incident_id}").json()
        assert detail["anomalies"][0]["event_id"] == "event-1"
        assert detail["history"][0]["to_status"] == "open"
        for status in ("investigating", "resolved", "closed"):
            response = test_client.patch(
                f"/api/v1/incidents/{incident_id}", json={"status": status, "note": status}
            )
            assert response.status_code == 200
            assert response.json()["status"] == status
        invalid = test_client.patch(f"/api/v1/incidents/{incident_id}", json={"status": "open"})
        assert invalid.status_code == 409
        assert len(test_client.get(f"/api/v1/incidents/{incident_id}").json()["history"]) == 4
        assert "ml_open_incidents" in test_client.get("/metrics").text
        assert test_client.get("/api/v1/forecasts").json()["items"] == []
        assert test_client.get("/api/v1/models").json()["items"] == []


def test_simulation_endpoint_records_ground_truth(tmp_path, monkeypatch):
    def fake_post(url, json, timeout):
        request = httpx.Request("POST", url)
        return httpx.Response(
            200, json={"scenario": "database_connection_failures"}, request=request
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    with client(tmp_path) as test_client:
        response = test_client.post(
            "/api/v1/simulations",
            json={"scenario_id": "SIM-03", "service": "payment-service", "duration_seconds": 60},
        )
        assert response.status_code == 201
        simulation = response.json()["simulation"]
        assert simulation["ground_truth_label"] == "SIM-03:database_connection_failures"
        runs = test_client.get("/api/v1/simulations").json()["items"]
        assert runs[0]["expected_logs"] == ["database_connection_failed"]
        assert runs[0]["expected_metrics"]


def test_simulation_stop_closes_ground_truth(tmp_path, monkeypatch):
    def fake_post(url, json, timeout):
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"scenario": "cpu_spike", "active": True}, request=request)

    def fake_delete(url, timeout):
        request = httpx.Request("DELETE", url)
        return httpx.Response(200, json={"scenario": "cpu_spike", "active": False}, request=request)

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "delete", fake_delete)
    with client(tmp_path) as test_client:
        created = test_client.post(
            "/api/v1/simulations",
            json={"scenario_id": "SIM-01", "service": "api-gateway", "duration_seconds": 60},
        )
        assert created.status_code == 201
        stopped = test_client.delete(
            "/api/v1/simulations/active",
            params={"scenario_id": "SIM-01", "service": "api-gateway"},
        )
        assert stopped.status_code == 200
        assert stopped.json()["simulation"]["status"] == "stopped"
        assert stopped.json()["demonstration_service"]["active"] is False
        runs = test_client.get("/api/v1/simulations").json()["items"]
        assert runs[0]["status"] == "stopped"


@pytest.mark.parametrize("scenario_id", sorted(CONFIG.scenarios))
@pytest.mark.parametrize("service", ["api-gateway", "payment-service"])
def test_upgraded_services_accept_every_scenario(tmp_path, monkeypatch, scenario_id, service):
    def fake_post(url, json, timeout):
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"active": True}, request=request)

    monkeypatch.setattr(httpx, "post", fake_post)
    with client(tmp_path) as test_client:
        response = test_client.post(
            "/api/v1/simulations",
            json={"scenario_id": scenario_id, "service": service, "duration_seconds": 60},
        )
        assert response.status_code == 201
        assert response.json()["simulation"]["ground_truth_label"]
