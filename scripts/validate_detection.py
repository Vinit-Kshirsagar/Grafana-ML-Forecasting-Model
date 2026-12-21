"""Inject one local failure and wait for its anomaly and incident evidence."""

import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta


def request_json(url: str, payload: dict | None = None, timeout: int = 15):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--scenario", default="SIM-03")
    parser.add_argument("--service", default="payment-service")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--wait", type=int, default=600)
    parser.add_argument("--require-metrics", action="store_true")
    args = parser.parse_args()

    simulation = request_json(
        f"{args.api}/api/v1/simulations",
        {
            "scenario_id": args.scenario,
            "service": args.service,
            "duration_seconds": args.duration,
        },
    )["simulation"]
    print(json.dumps({"injected": simulation}, indent=2))
    started_after = datetime.fromisoformat(simulation["started_at"]) - timedelta(minutes=1)
    query = urllib.parse.urlencode(
        {"service": args.service, "start": started_after.isoformat(), "limit": 100}
    )
    deadline = time.time() + args.wait
    latest_anomalies = []
    while time.time() < deadline:
        anomalies = request_json(f"{args.api}/api/v1/anomalies?{query}")["items"]
        latest_anomalies = anomalies
        if anomalies:
            if args.require_metrics:
                required_types = {
                    "http_error_rate_percent_forecast_deviation",
                    "active_connections_forecast_deviation",
                }
                if args.scenario == "SIM-03" and not required_types.issubset(
                    {anomaly["anomaly_type"] for anomaly in latest_anomalies}
                ):
                    time.sleep(15)
                    continue
            incident_response = request_json(f"{args.api}/api/v1/incidents?service={args.service}")
            matching = [
                incident
                for incident in incident_response["items"]
                if any(anomaly["event_id"] in incident["anomaly_ids"] for anomaly in anomalies)
            ]
            if matching:
                incident_id = matching[0]["incident_id"]
                detail = request_json(f"{args.api}/api/v1/incidents/{incident_id}")
                assert detail["evidence"]
                assert detail["anomalies"]
                assert detail["recommendations"]
                if args.require_metrics and args.scenario == "SIM-03":
                    incident_types = {
                        anomaly["anomaly_type"] for anomaly in detail["anomalies"]
                    }
                    assert required_types.issubset(incident_types), (
                        f"Expected metric anomalies are absent from incident {incident_id}"
                    )
                print(json.dumps({"status": "passed", "incident": detail}, indent=2))
                return
        time.sleep(15)
    raise AssertionError(
        f"No correlated incident appeared within {args.wait}s; "
        f"latest anomaly count: {len(latest_anomalies)}"
    )


if __name__ == "__main__":
    main()
