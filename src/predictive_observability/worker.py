import logging
import signal
import threading

import uvicorn

from predictive_observability.config import load_config
from predictive_observability.logging_utils import configure_logging
from predictive_observability.pipeline import IntelligencePipeline
from predictive_observability.settings import get_settings
from predictive_observability.storage import Database, IntelligenceRepository
from predictive_observability.telemetry import WORKER_RUNNING, create_worker_app

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_directories()
    config = load_config(settings.service_config)
    database = Database(settings.database_url)
    database.create_schema()
    repository = IntelligenceRepository(database)
    pipeline = IntelligencePipeline(settings, config, repository)
    stop = threading.Event()

    def request_stop(*_: object) -> None:
        stop.set()

    for signal_name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signal_name, request_stop)

    server = uvicorn.Server(
        uvicorn.Config(
            create_worker_app(repository),
            host=settings.api_host,
            port=settings.worker_port,
            log_config=None,
            access_log=False,
        )
    )
    server_thread = threading.Thread(target=server.run, name="worker-health", daemon=True)
    server_thread.start()
    WORKER_RUNNING.set(1)
    logger.info("ML worker started")
    try:
        while not stop.is_set():
            try:
                pipeline.run_once()
            except Exception:
                logger.exception("Unhandled worker iteration failure")
            stop.wait(settings.processing_interval_seconds)
    finally:
        WORKER_RUNNING.set(0)
        server.should_exit = True
        server_thread.join(timeout=5)
        logger.info("ML worker stopped")


if __name__ == "__main__":
    main()
