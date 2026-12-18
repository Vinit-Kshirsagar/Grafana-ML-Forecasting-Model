"""Prometheus series shared by the demo services and the remaining simulators."""

from prometheus_client import Counter, Gauge, Histogram

CPU = Gauge("demo_cpu_usage_percent", "CPU utilisation", ["service", "environment"])
MEMORY = Gauge("demo_memory_usage_percent", "Memory utilisation", ["service", "environment"])
DISK = Gauge("demo_disk_usage_percent", "Disk utilisation", ["service", "environment"])
NETWORK = Gauge(
    "demo_network_throughput_bytes_per_second",
    "Network throughput",
    ["service", "environment"],
)
RPS = Gauge("demo_http_requests_per_second", "HTTP request rate", ["service", "environment"])
DURATION = Gauge(
    "demo_http_response_duration_seconds",
    "Mean HTTP response duration",
    ["service", "environment"],
)
ERROR_RATE = Gauge("demo_http_error_rate_percent", "HTTP error rate", ["service", "environment"])
CONNECTIONS = Gauge("demo_active_connections", "Active connections", ["service", "environment"])
QUEUE = Gauge("demo_worker_queue_depth", "Worker queue depth", ["service", "environment"])
UP = Gauge("demo_service_up", "Service availability", ["service", "environment"])
DB_QUERY = Gauge(
    "demo_db_query_duration_seconds",
    "Database query duration for a checkout or gateway write",
    ["service", "environment"],
)
REQUESTS = Counter(
    "demo_http_requests_total", "HTTP requests", ["service", "environment", "route"]
)
ERRORS = Counter("demo_http_errors_total", "HTTP errors", ["service", "environment", "route"])
LATENCY = Histogram(
    "demo_http_request_duration_seconds",
    "HTTP response duration",
    ["service", "environment"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
