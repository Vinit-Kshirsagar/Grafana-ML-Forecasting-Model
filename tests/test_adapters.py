import json
from datetime import UTC, datetime

import httpx

from predictive_observability.adapters import LokiAdapter, PrometheusAdapter

START = datetime(2026, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, 0, 10, tzinfo=UTC)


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


def test_prometheus_adapter_skips_non_finite_values():
    payload = {
        "status": "success",
        "data": {
            "result": [
                {
                    "metric": {"service": "payment-service"},
                    "values": [[1767261600, "12.5"], [1767261615, "NaN"], [1767261630, "13.5"]],
                }
            ]
        },
    }
    adapter = PrometheusAdapter("http://prometheus:9090")
    adapter.client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )
    points = adapter.query_metrics("demo_cpu", "payment-service", "cpu", "percent", START, END, 15)
    assert [point.value for point in points] == [12.5, 13.5]
    assert all(point.service == "payment-service" for point in points)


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
