import json
import math
import os
import random
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from predictive_observability.demo_metrics import (
    CONNECTIONS,
    CPU,
    DB_QUERY,
    DISK,
    DURATION,
    ERROR_RATE,
    ERRORS,
    LATENCY,
    MEMORY,
    NETWORK,
    QUEUE,
    REQUESTS,
    RPS,
    UP,
)

SCENARIOS = {
    "cpu_spike",
    "memory_spike",
    "database_connection_failures",
    "traffic_surge",
    "slow_database_queries",
    "auth_failures",
    "service_downtime",
    "network_degradation",
    "disk_growth",
    "worker_backlog",
}


class SimulationControl(BaseModel):
    duration_seconds: int = Field(default=300, ge=30, le=3600)


class TelemetryState:
    def __init__(
        self,
        service: str,
        environment: str = "local",
        service_type: str = "api",
        log_file: str | Path | None = None,
        seed: int = 42,
    ):
        self.service = service
        self.environment = environment
        self.service_type = service_type
        self.log_file = Path(log_file) if log_file else Path("logs") / f"{service}.log"
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.random = random.Random(f"{seed}:{service}")
        self.scenarios: dict[str, float] = {}
        self.lock = threading.Lock()
        self.tick_count = 0

    def activate(self, scenario: str, duration_seconds: int) -> dict[str, Any]:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unsupported scenario: {scenario}")
        with self.lock:
            self.scenarios[scenario] = max(
                self.scenarios.get(scenario, 0), time.time() + duration_seconds
            )
            end = self.scenarios[scenario]
        return {
            "scenario": scenario,
            "service": self.service,
            "ends_at": datetime.fromtimestamp(end, UTC).isoformat(),
        }

    def active_scenarios(self) -> list[str]:
        now = time.time()
        with self.lock:
            self.scenarios = {name: end for name, end in self.scenarios.items() if end > now}
            return list(self.scenarios)

    def deactivate(self, scenario: str) -> dict[str, Any]:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unsupported scenario: {scenario}")
        with self.lock:
            self.scenarios.pop(scenario, None)
        return {"scenario": scenario, "service": self.service, "active": False}

    def _labels(self) -> dict[str, str]:
        return {"service": self.service, "environment": self.environment}

    def emit_log(self, level: str, event: str, message: str) -> None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": level,
            "service": self.service,
            "environment": self.environment,
            "service_type": self.service_type,
            "event": event,
            "message": message,
            "trace_id": uuid4().hex,
            "request_id": uuid4().hex[:16],
            "route": "/demo",
        }
        line = json.dumps(record, separators=(",", ":"))
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")
        print(line, flush=True)

    def tick(self) -> dict[str, float]:
        self.tick_count += 1
        scenarios = self.active_scenarios()
        phase = self.tick_count / 15

        def noise(scale=1.0):
            return self.random.uniform(-scale, scale)

        values = {
            "cpu": 25 + 8 * math.sin(phase) + noise(2),
            "memory": 45 + 4 * math.sin(phase / 2) + noise(),
            "disk": min(85, 50 + self.tick_count * 0.002),
            "network": 150_000 * (1 + 0.2 * math.sin(phase)) + noise(5000),
            "rps": max(1, 25 + 6 * math.sin(phase) + noise(2)),
            "duration": max(0.01, 0.16 + 0.03 * math.sin(phase) + noise(0.01)),
            "error_rate": max(0.05, 0.5 + noise(0.2)),
            "connections": max(1, 30 + 5 * math.sin(phase) + noise(2)),
            "queue": max(0, 8 + 3 * math.sin(phase) + noise()),
            "up": 1.0,
        }
        level, event, message = "INFO", "request_completed", "Request completed successfully"
        if "cpu_spike" in scenarios:
            values["cpu"] = 94 + noise(2)
            values["duration"] *= 2.2
            level, event, message = (
                "WARNING",
                "cpu_pressure",
                "CPU pressure is increasing request processing time",
            )
        if "memory_spike" in scenarios:
            values["memory"] = 95 + noise(2)
            level, event, message = (
                "WARNING",
                "memory_pressure",
                "Memory utilisation is approaching its safe operating range",
            )
        if "database_connection_failures" in scenarios:
            values["error_rate"] = 35 + noise(3)
            values["connections"] = 95 + noise(3)
            level, event, message = (
                "ERROR",
                "database_connection_failed",
                f"Unable to connect to database on attempt {self.tick_count}",
            )
        if "traffic_surge" in scenarios:
            values["rps"] *= 5
            values["cpu"] = min(100, values["cpu"] + 30)
            level, event, message = (
                "WARNING",
                "traffic_surge",
                "Unexpected traffic increase is saturating request workers",
            )
        if "slow_database_queries" in scenarios:
            values["duration"] = 2.4 + noise(0.2)
            level, event, message = (
                "ERROR",
                "slow_database_query",
                f"Database query exceeded deadline after {values['duration']:.2f} seconds",
            )
        if "auth_failures" in scenarios:
            values["error_rate"] = 28 + noise(3)
            level, event, message = (
                "ERROR",
                "authentication_failed",
                f"Authentication failed for principal user-{self.tick_count}",
            )
        if "service_downtime" in scenarios:
            values["up"] = 0
            values["error_rate"] = 85
            values["duration"] = 3.5
            level, event, message = (
                "CRITICAL",
                "service_unavailable",
                "Service is unavailable and health checks are failing",
            )
        if "network_degradation" in scenarios:
            values["network"] *= 0.15
            values["duration"] *= 2.8
            level, event, message = (
                "ERROR",
                "network_timeout",
                "Network dependency call timed out waiting for a response",
            )
        if "disk_growth" in scenarios:
            values["disk"] = 96 + noise(1)
            level, event, message = (
                "WARNING",
                "disk_capacity_warning",
                "Disk capacity is nearly exhausted on the data partition",
            )
        if "worker_backlog" in scenarios:
            values["queue"] = 500 + self.tick_count
            values["connections"] = 120 + noise(5)
            values["duration"] *= 2
            level, event, message = (
                "ERROR",
                "worker_backlog",
                "Background worker queue is growing faster than consumers can drain it",
            )

        labels = self._labels()
        CPU.labels(**labels).set(max(0, min(100, values["cpu"])))
        MEMORY.labels(**labels).set(max(0, min(100, values["memory"])))
        DISK.labels(**labels).set(max(0, min(100, values["disk"])))
        NETWORK.labels(**labels).set(max(0, values["network"]))
        RPS.labels(**labels).set(values["rps"])
        DURATION.labels(**labels).set(values["duration"])
        ERROR_RATE.labels(**labels).set(max(0, values["error_rate"]))
        CONNECTIONS.labels(**labels).set(values["connections"])
        QUEUE.labels(**labels).set(values["queue"])
        UP.labels(**labels).set(values["up"])
        DB_QUERY.labels(**labels).set(
            values["duration"]
            if "slow_database_queries" in scenarios
            else max(0.001, values["duration"] * 0.5)
        )
        request_count = max(1, round(values["rps"] * 2))
        REQUESTS.labels(**labels, route="/demo").inc(request_count)
        ERRORS.labels(**labels, route="/demo").inc(request_count * values["error_rate"] / 100)
        for _ in range(request_count):
            LATENCY.labels(**labels).observe(max(0.001, values["duration"] + noise(0.02)))
        self.emit_log(level, event, message)
        return values


def create_simulator_app(state: TelemetryState | None = None) -> FastAPI:
    state = state or TelemetryState(
        service=os.getenv("SERVICE_NAME", "api-gateway"),
        environment=os.getenv("ENVIRONMENT", "local"),
        service_type=os.getenv("SERVICE_TYPE", "api"),
        log_file=os.getenv("LOG_FILE"),
        seed=int(os.getenv("SIMULATION_SEED", "42")),
    )
    stop = threading.Event()
    interval = float(os.getenv("SIMULATION_INTERVAL_SECONDS", "2"))

    def run() -> None:
        while not stop.is_set():
            try:
                state.tick()
            except Exception as exc:
                print(
                    json.dumps({"level": "ERROR", "message": f"Simulator tick failed: {exc}"}),
                    flush=True,
                )
            stop.wait(interval)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        thread = threading.Thread(target=run, name="telemetry-generator", daemon=True)
        thread.start()
        yield
        stop.set()
        thread.join(timeout=3)

    app = FastAPI(title=f"Telemetry simulator: {state.service}", lifespan=lifespan)
    app.state.telemetry = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "service": state.service,
            "active_scenarios": state.active_scenarios(),
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/simulate/{scenario}")
    def simulate(scenario: str, control: SimulationControl) -> dict[str, Any]:
        try:
            return state.activate(scenario, control.duration_seconds)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.delete("/simulate/{scenario}")
    def stop_simulation(scenario: str) -> dict[str, Any]:
        try:
            return state.deactivate(scenario)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/simulations")
    def simulations() -> dict[str, Any]:
        return {"service": state.service, "active": state.active_scenarios()}

    return app


app = create_simulator_app()


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")), access_log=False)


if __name__ == "__main__":
    main()
