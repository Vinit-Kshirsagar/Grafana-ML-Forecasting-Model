"""Optional Docker Compose smoke test; does not mutate telemetry or volumes."""

import argparse
import json
import time
import urllib.request


def get_json(url: str, timeout: int = 10):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def wait_for(url: str, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    last_error = None
    while time.time() < deadline:
        try:
            get_json(url)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(3)
    raise RuntimeError(f"Service did not become ready: {url}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--grafana", default="http://localhost:3000")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--require-ml",
        action="store_true",
        help="Also wait for forecast/model output and Loki labels (allows for warm-up).",
    )
    args = parser.parse_args()
    wait_for(f"{args.api}/health", args.timeout)
    wait_for(f"{args.grafana}/api/health", args.timeout)
    health = get_json(f"{args.api}/health")
    if not health["database"]:
        raise AssertionError("Database is not healthy")
    for endpoint in ("anomalies", "incidents", "forecasts", "models"):
        payload = get_json(f"{args.api}/api/v1/{endpoint}")
        assert "items" in payload, endpoint
    metrics = urllib.request.urlopen(f"{args.api}/metrics", timeout=10).read().decode()
    assert "ml_open_incidents" in metrics
    result = {"status": "passed", "health": health}
    if args.require_ml:
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            forecasts = get_json(f"{args.api}/api/v1/forecasts?limit=1")
            models = get_json(f"{args.api}/api/v1/models?active_only=true")
            if forecasts["total"] and models["total"]:
                break
            time.sleep(10)
        else:
            raise AssertionError("ML warm-up timed out without forecasts/models")
        labels = get_json("http://localhost:3100/loki/api/v1/labels")
        assert labels["status"] == "success"
        assert {"service", "environment"}.issubset(labels["data"])
        result["ml"] = {"forecast_rows": forecasts["total"], "models": models["total"]}
        result["loki_labels"] = labels["data"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
