import json
from datetime import UTC, datetime

from predictive_observability.normalisation import (
    deduplicate_and_sort,
    normalise_log,
    parse_timestamp,
    safe_normalise_log,
)


def test_structured_log_normalisation_preserves_raw_and_optional_fields():
    raw = json.dumps(
        {
            "timestamp": "2026-01-01T10:00:00Z",
            "level": "WARN",
            "service": "payment-service",
            "event": "database_connection_failed",
            "message": "Database unavailable",
            "trace_id": "trace-1",
            "route": "/checkout",
        }
    )
    record = normalise_log(raw, labels={"environment": "local"})
    assert record.level == "WARNING"
    assert record.event == "database_connection_failed"
    assert record.trace_id == "trace-1"
    assert record.request_id is None
    assert record.route == "/checkout"
    assert record.raw_message == raw
    assert record.timestamp.tzinfo == UTC


def test_plain_log_uses_labels_and_loki_timestamp():
    record = normalise_log(
        "plain text", timestamp="1767261600000000000", labels={"service": "database"}
    )
    assert record.service == "database"
    assert record.message == "plain text"
    assert record.timestamp == datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def test_invalid_records_do_not_crash_pipeline():
    assert safe_normalise_log("{}", timestamp="not-a-date") is None
    assert parse_timestamp(1767261600) == datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def test_deduplicate_and_sort_handles_out_of_order_records():
    first = normalise_log("first", timestamp="2026-01-01T10:00:00Z", labels={"service": "a"})
    second = normalise_log("second", timestamp="2026-01-01T10:00:01Z", labels={"service": "a"})
    records = deduplicate_and_sort([second, first, first])
    assert [item.message for item in records] == ["first", "second"]
