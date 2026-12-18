"""Failure switches, structured logs, and Prometheus publication for the demo services."""

import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from predictive_observability.checkout_store import CheckoutStore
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

SUPPORTED_SCENARIOS = frozenset(
    {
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
)


class SimulationControl(BaseModel):
    duration_seconds: int = Field(default=300, ge=30, le=3600)


def emit_service_log(
    log_file: Path,
    *,
    service: str,
    environment: str,
    service_type: str,
    level: str,
    event: str,
    message: str,
    route: str,
    request_id: str | None = None,
    trace_id: str | None = None,
) -> dict[str, str]:
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level,
        "service": service,
        "environment": environment,
        "service_type": service_type,
        "event": event,
        "message": message,
        "trace_id": trace_id or uuid4().hex,
        "request_id": request_id or uuid4().hex[:16],
        "route": route,
    }
    line = json.dumps(record, separators=(",", ":"))
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(f"{line}\n")
    print(line, flush=True)
    return record


def outcome_for(active: set[str], duration: float) -> tuple[str, str, str]:
    """Pick the log line for the highest-priority active switch."""
    if "database_connection_failures" in active:
        return (
            "ERROR",
            "database_connection_failed",
            "Unable to connect to database",
        )
    if "slow_database_queries" in active:
        return (
            "ERROR",
            "slow_database_query",
            f"Database query exceeded deadline after {duration:.2f} seconds",
        )
    if "cpu_spike" in active:
        return (
            "WARNING",
            "cpu_pressure",
            "CPU pressure is increasing request processing time",
        )
    if "traffic_surge" in active:
        return (
            "WARNING",
            "traffic_surge",
            "Unexpected traffic increase is saturating request workers",
        )
    if "memory_spike" in active:
        return (
            "WARNING",
            "memory_pressure",
            "Memory utilisation is approaching its safe operating range",
        )
    if "auth_failures" in active:
        return (
            "ERROR",
            "authentication_failed",
            "Injected authentication failure for the demo principal",
        )
    if "service_downtime" in active:
        return (
            "CRITICAL",
            "service_unavailable",
            "Injected service downtime: health checks report the service as unavailable",
        )
    if "network_degradation" in active:
        return (
            "ERROR",
            "network_timeout",
            "Injected network degradation for dependency-call testing",
        )
    if "disk_growth" in active:
        return (
            "WARNING",
            "disk_capacity_warning",
            "Disk capacity is nearly exhausted on the data partition",
        )
    if "worker_backlog" in active:
        return "ERROR", "worker_backlog", "Injected backlog for downstream queue-pressure testing"
    return "INFO", "request_completed", "Request completed successfully"


class FailureSwitches:
    """Timed on/off switches. CPU load starts a real worker thread while the switch is on."""

    def __init__(self, service: str, burn_cpu: bool = True):
        self.service = service
        self.burn_cpu = burn_cpu
        self._until: dict[str, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._burn_thread: threading.Thread | None = None

    def active(self) -> list[str]:
        now = time.time()
        with self._lock:
            self._until = {name: end for name, end in self._until.items() if end > now}
            return sorted(self._until)

    def activate(self, scenario: str, duration_seconds: float) -> dict[str, Any]:
        if scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(f"Unsupported scenario: {scenario}")
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        with self._lock:
            self._until[scenario] = max(
                self._until.get(scenario, 0), time.time() + duration_seconds
            )
            end = self._until[scenario]
        if scenario == "cpu_spike":
            self._ensure_burn()
        return {
            "scenario": scenario,
            "service": self.service,
            "active": True,
            "ends_at": datetime.fromtimestamp(end, UTC).isoformat(),
        }

    def deactivate(self, scenario: str) -> dict[str, Any]:
        if scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(f"Unsupported scenario: {scenario}")
        with self._lock:
            self._until.pop(scenario, None)
        return {"scenario": scenario, "service": self.service, "active": False}

    def shutdown(self) -> None:
        self._stop.set()
        thread = self._burn_thread
        if thread and thread.is_alive():
            thread.join(timeout=1)

    def _ensure_burn(self) -> None:
        if not self.burn_cpu or self._stop.is_set():
            return
        thread = self._burn_thread
        if thread and thread.is_alive():
            return
        self._burn_thread = threading.Thread(target=self._burn, name="cpu-load", daemon=True)
        self._burn_thread.start()

    def _burn(self) -> None:
        while not self._stop.is_set():
            if "cpu_spike" not in self.active():
                self._stop.wait(0.05)
                continue
            deadline = time.perf_counter() + 0.02
            value = 0
            while time.perf_counter() < deadline and not self._stop.is_set():
                value += 1
            self._stop.wait(0.01)


class ServiceTelemetry:
    def __init__(
        self,
        service: str,
        environment: str,
        route: str,
        switches: FailureSwitches,
        store: CheckoutStore,
    ):
        self.service = service
        self.environment = environment
        self.route = route
        self.switches = switches
        self.store = store
        self.samples: deque[tuple[float, bool, float, float]] = deque(maxlen=2000)
        self.in_flight = 0
        self.lock = threading.Lock()
        self.published: dict[str, float] = {}

    def track_in_flight(self) -> None:
        with self.lock:
            self.in_flight += 1

    def release_in_flight(self) -> None:
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)

    def observe(self, duration: float, *, error: bool, db_seconds: float) -> None:
        now = time.time()
        with self.lock:
            self.samples.append((now, error, duration, db_seconds))
        labels = {"service": self.service, "environment": self.environment}
        REQUESTS.labels(**labels, route=self.route).inc()
        if error:
            ERRORS.labels(**labels, route=self.route).inc()
        LATENCY.labels(**labels).observe(max(duration, 0.001))

    def publish(self) -> dict[str, float]:
        now = time.time()
        window = 15.0
        with self.lock:
            recent = [item for item in self.samples if now - item[0] <= window]
            self.samples = deque(recent, maxlen=2000)
            count = len(recent)
            errors = sum(1 for item in recent if item[1])
            in_flight = self.in_flight
            last_duration = recent[-1][2] if recent else 0.12
            last_db = recent[-1][3] if recent else 0.02
        active = set(self.switches.active())
        rps = count / window
        error_rate = (errors / count * 100) if count else 0.4
        duration = last_duration
        connections = float(max(in_flight, 1 if count else 0))
        cpu = 25.0
        if "cpu_spike" in active:
            cpu = 94.0
            duration = max(duration, 0.35)
        if "traffic_surge" in active:
            cpu = min(100.0, cpu + 30.0)
        if "database_connection_failures" in active:
            error_rate = max(error_rate, 35.0)
            connections = max(connections, 95.0)
        if "slow_database_queries" in active:
            duration = max(duration, last_duration, 1.5)
            last_db = max(last_db, duration)
        memory = 95.0 if "memory_spike" in active else 45.0
        disk = 96.0 if "disk_growth" in active else 50.0
        network = 22_500.0 if "network_degradation" in active else 150_000.0
        queue = 500.0 if "worker_backlog" in active else 0.0
        up = 0.0 if "service_downtime" in active else 1.0
        if "auth_failures" in active:
            error_rate = max(error_rate, 28.0)
        if "service_downtime" in active:
            error_rate = max(error_rate, 85.0)
            duration = max(duration, 3.5)
        if "network_degradation" in active:
            duration = max(duration, last_duration * 2.8, 1.0)
        if "worker_backlog" in active:
            duration = max(duration, last_duration * 2, 1.0)
            connections = max(connections, 120.0)
        values = {
            "cpu": cpu,
            "memory": memory,
            "disk": disk,
            "network": network,
            "rps": max(rps, 0.0),
            "duration": max(duration, 0.01),
            "error_rate": error_rate,
            "connections": connections,
            "queue": queue,
            "up": up,
            "db_query": max(last_db, 0.001),
        }
        labels = {"service": self.service, "environment": self.environment}
        CPU.labels(**labels).set(values["cpu"])
        MEMORY.labels(**labels).set(values["memory"])
        DISK.labels(**labels).set(values["disk"])
        NETWORK.labels(**labels).set(values["network"])
        RPS.labels(**labels).set(values["rps"])
        DURATION.labels(**labels).set(values["duration"])
        ERROR_RATE.labels(**labels).set(values["error_rate"])
        CONNECTIONS.labels(**labels).set(values["connections"])
        QUEUE.labels(**labels).set(values["queue"])
        UP.labels(**labels).set(values["up"])
        DB_QUERY.labels(**labels).set(values["db_query"])
        self.published = values
        return values


def install_common_routes(
    app: FastAPI,
    telemetry: ServiceTelemetry,
    switches: FailureSwitches,
    emit: Callable[[str, str, str, str | None], None],
) -> None:
    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "service": telemetry.service,
            "database": telemetry.store.ping(),
            "active_scenarios": switches.active(),
        }

    @app.get("/metrics")
    def metrics() -> Response:
        telemetry.publish()
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/simulate/{scenario}")
    def simulate(scenario: str, control: SimulationControl) -> dict[str, Any]:
        try:
            result = switches.activate(scenario, control.duration_seconds)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        level, event, message = outcome_for({scenario}, 2.0)
        emit(level, event, message, None)
        telemetry.publish()
        return result

    @app.delete("/simulate/{scenario}")
    def stop(scenario: str) -> dict[str, Any]:
        try:
            result = switches.deactivate(scenario)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        emit("INFO", "failure_switch_cleared", f"{scenario} switched off", None)
        telemetry.publish()
        return result

    @app.get("/simulations")
    def simulations() -> dict[str, Any]:
        return {"service": switches.service, "active": switches.active()}


def wait_for_schema(store: CheckoutStore, attempts: int = 30) -> None:
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            store.ensure_schema()
            return
        except Exception as exc:
            last_error = exc
            time.sleep(1)
    raise RuntimeError("PostgreSQL schema was not ready") from last_error


def env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}
