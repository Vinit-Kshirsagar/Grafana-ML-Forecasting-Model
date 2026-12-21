import json
from datetime import UTC, datetime

import httpx
import pytest
from prometheus_client import REGISTRY

from predictive_observability.adapters import LokiAdapter, PrometheusAdapter

START = datetime(2026, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, 0, 10, tzinfo=UTC)
START_SECONDS = int(START.timestamp())


@pytest.fixture
def query_prometheus():
    def query(payload):
        adapter = PrometheusAdapter("http://prometheus:9090")
        with httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        ) as client:
            adapter.client = client
            return adapter.query_metrics(
                "demo_cpu", "payment-service", "cpu", "percent", START, END, 15
            )

    return query


def prometheus_matrix(*series):
    return {"status": "success", "data": {"resultType": "matrix", "result": list(series)}}


def test_loki_adapter_parses_streams_and_original_json():
    payload = {
        "status": "success",
        "data": {
            "result": [
                {
                    "stream": {"service": "payment-service", "level": "ERROR"},
                    "values": [
                        ["1767261600000000000", json.dumps({"message": "failed", "level": "ERROR"})]
                    ],
                }
            ]
        },
    }

    def handler(request):
        assert "query_range" in str(request.url)
        return httpx.Response(200, json=payload)

    adapter = LokiAdapter("http://loki:3100", "{service=~'.+'} | json")
    adapter.client = httpx.Client(transport=httpx.MockTransport(handler))
    records = adapter.query_logs(START, END)
    assert len(records) == 1
    assert records[0].service == "payment-service"
    assert records[0].message == "failed"
    assert records[0].level == "ERROR"


def test_prometheus_adapter_skips_non_finite_values(query_prometheus, caplog):
    labels = {"service": "payment-service", "metric": "cpu", "reason": "invalid_samples"}
    metric = "ml_metric_sample_issues_total"
    before = REGISTRY.get_sample_value(metric, labels) or 0
    points = query_prometheus(
        prometheus_matrix(
            {
                "metric": {"service": "payment-service"},
                "values": [
                    [START_SECONDS, "12.5"],
                    [START_SECONDS + 15, "NaN"],
                    [START_SECONDS + 30, "13.5"],
                    [START_SECONDS + 45, "+Inf"],
                ],
            }
        )
    )
    assert [point.value for point in points] == [12.5, 13.5]
    assert all(point.service == "payment-service" for point in points)
    assert "invalid_samples=2" in caplog.text
    assert REGISTRY.get_sample_value(metric, labels) == before + 2


@pytest.mark.parametrize("statuses", [(503, 502, 200), (400,), (503, 503, 503)])
def test_prometheus_retries_transient_statuses_with_bounded_exponential_backoff(
    statuses, monkeypatch
):
    delays = []
    pending = iter(statuses)
    calls = []

    def handler(request):
        calls.append(request)
        status = next(pending)
        return httpx.Response(status, json=prometheus_matrix())

    monkeypatch.setattr("predictive_observability.adapters.sleep", delays.append)
    adapter = PrometheusAdapter("http://prometheus:9090", max_attempts=3, backoff=0.1)
    adapter.client.close()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter.client = client
        args = ("query", "payment-service", "cpu", "percent", START, END, 15)
        if statuses[-1] == 200:
            assert adapter.query_metrics(*args) == []
        else:
            with pytest.raises(httpx.HTTPStatusError):
                adapter.query_metrics(*args)
    assert len(calls) == len(statuses)
    assert delays == ([0.1, 0.2] if len(statuses) == 3 else [])


@pytest.mark.parametrize("conflicting_values", [("30", "31"), ("31", "30")])
def test_prometheus_reports_quality_and_returns_sorted_unique_samples(
    query_prometheus, caplog, conflicting_values
):
    points = query_prometheus(
        prometheus_matrix(
            {
                "metric": {"service": "payment-service", "instance": "demo:8080"},
                "values": [
                    [START_SECONDS + 45, "40"],
                    [START_SECONDS + 15, "20"],
                    [START_SECONDS + 15, "20.0"],
                    [START_SECONDS + 30, conflicting_values[0]],
                    [START_SECONDS + 30, conflicting_values[1]],
                    [START_SECONDS, "10"],
                    [START_SECONDS + 60, "50"],
                    [START_SECONDS + 60.5, "999"],
                    [START_SECONDS + 0.00000025, "999"],
                    [START_SECONDS - 15, "999"],
                    [int(END.timestamp()) + 15, "999"],
                    [START_SECONDS],
                    ["not Unix seconds", "999"],
                    ["+Inf", "999"],
                    [START_SECONDS + 75, True],
                ],
                "histograms": [[START_SECONDS + 90, {}]],
            }
        )
    )
    assert [(p.timestamp.timestamp(), p.value) for p in points] == [
        (START_SECONDS, 10),
        (START_SECONDS + 15, 20),
        (START_SECONDS + 45, 40),
        (START_SECONDS + 60, 50),
    ]
    assert all(p.labels["instance"] == "demo:8080" for p in points)
    assert len(caplog.records) == 1
    assert "payment-service/cpu" in caplog.text
    assert "invalid_samples=9" in caplog.text
    assert "out_of_order_samples=2" in caplog.text
    assert "duplicate_rows=2" in caplog.text
    assert "conflicting_timestamps=1" in caplog.text


def test_prometheus_returns_empty_list_for_empty_matrix(query_prometheus, caplog):
    assert query_prometheus(prometheus_matrix()) == []
    assert not caplog.records


@pytest.mark.parametrize(
    ("labels", "samples"),
    [
        ({"instance": "other"}, [[START_SECONDS, "2"]]),
        ({"instance": "other"}, [[START_SECONDS + 15, "2"]]),
        ({"instance": "demo"}, [[START_SECONDS, "2"]]),
        ({"instance": "other"}, [[START_SECONDS, "NaN"]]),
    ],
    ids=["overlapping", "disjoint", "same-labels", "invalid-only"],
)
def test_prometheus_rejects_multiple_series_before_parsing(query_prometheus, labels, samples):
    with pytest.raises(RuntimeError, match="returned 2 series"):
        query_prometheus(
            prometheus_matrix(
                {"metric": {"instance": "demo"}, "values": [[START_SECONDS, "1"]]},
                {"metric": labels, "values": samples},
            )
        )


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"status": "error", "data": {"resultType": "matrix", "result": []}},
        {"status": "success", "data": {"resultType": "vector", "result": []}},
        {"status": "success", "data": {"resultType": "matrix", "result": {}}},
        prometheus_matrix({"metric": {}, "values": {}}),
    ],
)
def test_prometheus_rejects_malformed_envelopes(query_prometheus, payload):
    with pytest.raises(RuntimeError, match="Prometheus matrix"):
        query_prometheus(payload)


def test_loki_adapter_paginates_to_latest_entry():
    calls = []

    def handler(request):
        calls.append(request.url.params)
        page = len(calls)
        values = [["1767225600000000000", "one"], ["1767225601000000000", "two"]]
        if page == 2:
            values = [["1767225602000000000", "three"]]
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {"result": [{"stream": {"service": "a"}, "values": values}]},
            },
        )

    adapter = LokiAdapter("http://loki:3100", "{service='a'}", max_entries=2)
    adapter.client = httpx.Client(transport=httpx.MockTransport(handler))
    records = adapter.query_logs(START, END)
    assert len(calls) == 2
    assert int(calls[1]["start"]) == 1767225601000000001
    assert [record.message for record in records] == ["one", "two", "three"]
