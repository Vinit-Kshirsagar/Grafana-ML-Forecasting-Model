"""API gateway. It records each checkout in PostgreSQL and forwards it to payment-service."""

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import httpx
import psycopg
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from predictive_observability.checkout_store import (
    GATEWAY_TABLE,
    CheckoutStore,
    PostgresCheckoutStore,
)
from predictive_observability.demo_runtime import (
    FailureSwitches,
    ServiceTelemetry,
    emit_service_log,
    env_flag,
    install_common_routes,
    outcome_for,
    wait_for_schema,
)
from predictive_observability.logging_utils import configure_logging


class CheckoutRequest(BaseModel):
    amount_cents: int = Field(default=2500, ge=1, le=1_000_000)


class PaymentClient(Protocol):
    def checkout(self, amount_cents: int, request_id: str, trace_id: str) -> int: ...


class HttpxPaymentClient:
    def __init__(self, base_url: str, timeout: float = 10):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def checkout(self, amount_cents: int, request_id: str, trace_id: str) -> int:
        response = httpx.post(
            f"{self.base_url}/checkout",
            json={"amount_cents": amount_cents},
            headers={"X-Request-ID": request_id, "X-Trace-ID": trace_id},
            timeout=self.timeout,
        )
        return response.status_code


def create_gateway_app(
    *,
    service: str | None = None,
    store: CheckoutStore | None = None,
    payment_client: PaymentClient | None = None,
    log_file: str | Path | None = None,
    environment: str | None = None,
    slow_query_seconds: float | None = None,
    burn_cpu: bool | None = None,
) -> FastAPI:
    service_name = service or os.getenv("SERVICE_NAME", "api-gateway")
    environment_name = environment or os.getenv("ENVIRONMENT", "local")
    destination = Path(log_file or os.getenv("LOG_FILE", f"logs/{service_name}.log"))
    checkout_store = store or PostgresCheckoutStore(
        os.getenv(
            "DATABASE_URL",
            "postgresql://observability:change-me-local-only@localhost:5432/observability",
        ),
        GATEWAY_TABLE,
    )
    client = payment_client or HttpxPaymentClient(
        os.getenv("PAYMENT_URL", "http://payment-service:8080")
    )
    slow_seconds = (
        slow_query_seconds
        if slow_query_seconds is not None
        else float(os.getenv("SLOW_QUERY_SECONDS", "2"))
    )
    switches = FailureSwitches(
        service_name, burn_cpu=env_flag("CPU_BURN") if burn_cpu is None else burn_cpu
    )
    telemetry = ServiceTelemetry(
        service_name, environment_name, "/api/checkout", switches, checkout_store
    )

    def emit(level: str, event: str, message: str, request_id: str | None) -> None:
        emit_service_log(
            destination,
            service=service_name,
            environment=environment_name,
            service_type="api",
            level=level,
            event=event,
            message=message,
            route="/api/checkout",
            request_id=request_id,
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        wait_for_schema(checkout_store)
        stop = threading.Event()

        def publish_loop() -> None:
            while not stop.wait(2):
                telemetry.publish()

        thread = threading.Thread(target=publish_loop, name="metrics", daemon=True)
        thread.start()
        telemetry.publish()
        yield
        stop.set()
        switches.shutdown()
        thread.join(timeout=2)

    app = FastAPI(title="API gateway", lifespan=lifespan)
    app.state.telemetry = telemetry
    app.state.store = checkout_store
    app.state.switches = switches
    app.state.payment = client
    install_common_routes(app, telemetry, switches, emit)

    @app.post("/api/checkout")
    def checkout(body: CheckoutRequest, request: Request) -> dict[str, Any]:
        request_id = request.headers.get("x-request-id") or uuid4().hex[:16]
        trace_id = request.headers.get("x-trace-id") or uuid4().hex
        started = time.perf_counter()
        telemetry.track_in_flight()
        try:
            active = set(switches.active())
            if "cpu_spike" in active:
                time.sleep(0.05)
            if "database_connection_failures" in active:
                checkout_store.prove_connection_failure()
            status_code = client.checkout(body.amount_cents, request_id, trace_id)
            try:
                db_seconds = checkout_store.record(
                    request_id,
                    "/api/checkout",
                    slow_seconds=slow_seconds if "slow_database_queries" in active else 0,
                    status_code=status_code,
                )
            except psycopg.Error as exc:
                raise ConnectionError("database connection failed") from exc
            duration = time.perf_counter() - started
            if status_code >= 500 and "database_connection_failures" not in active:
                level, event, message = (
                    "ERROR",
                    "upstream_request_failed",
                    "Payment service rejected the checkout",
                )
            else:
                level, event, message = outcome_for(active, max(duration, db_seconds))
            failed = "database_connection_failures" in active or status_code >= 500
            emit_service_log(
                destination,
                service=service_name,
                environment=environment_name,
                service_type="api",
                level=level,
                event=event,
                message=message,
                route="/api/checkout",
                request_id=request_id,
                trace_id=trace_id,
            )
            telemetry.observe(duration, error=failed, db_seconds=db_seconds)
            telemetry.publish()
            if status_code >= 500:
                raise HTTPException(status_code, "Payment service rejected the checkout")
            return {
                "status": "ok",
                "service": service_name,
                "request_id": request_id,
                "trace_id": trace_id,
                "amount_cents": body.amount_cents,
            }
        except ConnectionError as exc:
            duration = time.perf_counter() - started
            emit_service_log(
                destination,
                service=service_name,
                environment=environment_name,
                service_type="api",
                level="ERROR",
                event="database_connection_failed",
                message="Unable to connect to database",
                route="/api/checkout",
                request_id=request_id,
                trace_id=trace_id,
            )
            telemetry.observe(duration, error=True, db_seconds=duration)
            telemetry.publish()
            raise HTTPException(503, str(exc)) from None
        except httpx.HTTPError as exc:
            duration = time.perf_counter() - started
            emit_service_log(
                destination,
                service=service_name,
                environment=environment_name,
                service_type="api",
                level="ERROR",
                event="upstream_request_failed",
                message="Payment service could not be reached",
                route="/api/checkout",
                request_id=request_id,
                trace_id=trace_id,
            )
            telemetry.observe(duration, error=True, db_seconds=0)
            telemetry.publish()
            raise HTTPException(502, "Payment service could not be reached") from exc
        finally:
            telemetry.release_in_flight()

    return app


def main() -> None:
    configure_logging(os.getenv("LOG_LEVEL", "INFO"))
    uvicorn.run(
        create_gateway_app(),
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        access_log=False,
    )


if __name__ == "__main__":
    main()
