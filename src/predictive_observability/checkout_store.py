"""PostgreSQL access for the gateway and payment demo services."""

from datetime import UTC, datetime
from typing import Protocol

import psycopg

PAYMENT_TABLE = "payment_checkouts"
GATEWAY_TABLE = "gateway_requests"
_FAILURE_DSN = "postgresql://invalid:invalid@127.0.0.1:1/none"

_SCHEMA = {
    PAYMENT_TABLE: """
        CREATE TABLE IF NOT EXISTS payment_checkouts (
            id bigserial PRIMARY KEY,
            request_id text NOT NULL,
            route text NOT NULL,
            amount_cents integer NOT NULL,
            created_at timestamptz NOT NULL
        )
    """,
    GATEWAY_TABLE: """
        CREATE TABLE IF NOT EXISTS gateway_requests (
            id bigserial PRIMARY KEY,
            request_id text NOT NULL,
            route text NOT NULL,
            status_code integer NOT NULL,
            created_at timestamptz NOT NULL
        )
    """,
}


def psycopg_dsn(url: str) -> str:
    """Accept the SQLAlchemy URL used by the rest of the stack."""
    prefix = "postgresql+psycopg://"
    if url.startswith(prefix):
        return "postgresql://" + url[len(prefix) :]
    if url.startswith("sqlite"):
        raise ValueError("Gateway and payment services require PostgreSQL")
    return url


class CheckoutStore(Protocol):
    def ensure_schema(self) -> None: ...

    def ping(self) -> bool: ...

    def prove_connection_failure(self) -> None: ...

    def record(
        self,
        request_id: str,
        route: str,
        *,
        slow_seconds: float = 0,
        amount_cents: int | None = None,
        status_code: int | None = None,
    ) -> float: ...


class PostgresCheckoutStore:
    """One table per service. The failure switch opens a connection that cannot succeed."""

    def __init__(self, dsn: str, table: str):
        if table not in _SCHEMA:
            raise ValueError(f"Unsupported checkout table: {table}")
        self.dsn = psycopg_dsn(dsn)
        self.table = table

    def ensure_schema(self) -> None:
        with psycopg.connect(self.dsn, connect_timeout=3) as connection:
            connection.execute(_SCHEMA[self.table])  # ty: ignore[no-matching-overload]

    def ping(self) -> bool:
        try:
            with psycopg.connect(self.dsn, connect_timeout=2) as connection:
                connection.execute("SELECT 1")
            return True
        except psycopg.Error:
            return False

    def prove_connection_failure(self) -> None:
        try:
            with psycopg.connect(_FAILURE_DSN, connect_timeout=1) as connection:
                connection.execute("SELECT 1")
        except psycopg.Error as exc:
            raise ConnectionError("database connection failed") from exc
        raise ConnectionError("database connection failed")

    def record(
        self,
        request_id: str,
        route: str,
        *,
        slow_seconds: float = 0,
        amount_cents: int | None = None,
        status_code: int | None = None,
    ) -> float:
        started = datetime.now(UTC)
        with psycopg.connect(self.dsn, connect_timeout=3) as connection:
            if slow_seconds > 0:
                connection.execute("SELECT pg_sleep(%s)", (slow_seconds,))
            created_at = datetime.now(UTC)
            if self.table == PAYMENT_TABLE:
                connection.execute(
                    """
                    INSERT INTO payment_checkouts (request_id, route, amount_cents, created_at)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (request_id, route, int(amount_cents or 0), created_at),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO gateway_requests (request_id, route, status_code, created_at)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (request_id, route, int(status_code or 0), created_at),
                )
        return (datetime.now(UTC) - started).total_seconds()


class MemoryCheckoutStore:
    """In-memory stand-in so unit tests can exercise failure switches without PostgreSQL."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []
        self.connection_failures = 0
        self.slow_seconds: list[float] = []

    def ensure_schema(self) -> None:
        return None

    def ping(self) -> bool:
        return True

    def prove_connection_failure(self) -> None:
        self.connection_failures += 1
        raise ConnectionError("database connection failed")

    def record(
        self,
        request_id: str,
        route: str,
        *,
        slow_seconds: float = 0,
        amount_cents: int | None = None,
        status_code: int | None = None,
    ) -> float:
        self.slow_seconds.append(slow_seconds)
        self.rows.append(
            {
                "request_id": request_id,
                "route": route,
                "amount_cents": amount_cents,
                "status_code": status_code,
            }
        )
        return slow_seconds if slow_seconds > 0 else 0.01
