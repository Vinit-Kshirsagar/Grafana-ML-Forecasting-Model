import json
from pathlib import Path

import yaml

from predictive_observability.config import load_config


def test_service_configuration_and_scenarios_are_complete():
    config = load_config("config/services.yaml")
    assert len(config.services) == 5
    assert len(config.scenarios) == 10
    assert config.services["payment-service"].dependencies == ["database"]
    assert (
        config.metrics["cpu_usage_percent"].query_for("database")
        == 'demo_cpu_usage_percent{service="database"}'
    )
    assert (
        config.metrics["db_query_duration_seconds"].query_for("payment-service")
        == 'demo_db_query_duration_seconds{service="payment-service"}'
    )


def test_provisioning_and_dashboards_are_valid():
    for path in Path("config/grafana/provisioning").rglob("*.yaml"):
        assert yaml.safe_load(path.read_text())
    dashboards = list(Path("config/grafana/dashboards").glob("*.json"))
    assert len(dashboards) == 5
    for path in dashboards:
        dashboard = json.loads(path.read_text())
        assert dashboard["uid"]
        assert dashboard["panels"]
