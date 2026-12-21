import hashlib
import logging
import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from predictive_observability.adapters import LokiAdapter, PrometheusAdapter
from predictive_observability.config import PlatformConfig
from predictive_observability.correlation import CorrelationEngine
from predictive_observability.domain import AnomalyEvent, utc_now
from predictive_observability.forecasting import (
    ModelManager,
    create_forecaster,
    make_forecast_points,
    preprocess_metric_points,
)
from predictive_observability.log_anomaly import (
    LogAnomalyEngine,
    LogFeatureExtractor,
    LogTemplateExtractor,
)
from predictive_observability.metric_anomaly import (
    predictive_degradation_event,
    residual_anomaly_event,
    residual_evidence,
    score_residual,
)
from predictive_observability.settings import Settings
from predictive_observability.storage import IntelligenceRepository
from predictive_observability.telemetry import (
    ANOMALIES,
    ANOMALY_SCORE,
    DATA_AVAILABILITY,
    FORECAST_BOUND,
    FORECAST_VALUE,
    LAST_SUCCESS,
    PIPELINE_DURATION,
    PIPELINE_FAILURES,
    PROCESSED,
)

logger = logging.getLogger(__name__)


class IntelligencePipeline:
    def __init__(
        self, settings: Settings, config: PlatformConfig, repository: IntelligenceRepository
    ):
        self.settings = settings
        self.config = config
        self.repository = repository
        self.loki = LokiAdapter(
            settings.loki_url,
            config.loki_query,
            config.processing.loki_max_entries,
        )
        self.prometheus = PrometheusAdapter(settings.prometheus_url)
        self.model_manager = ModelManager(
            repository, settings.model_dir, config.processing.retraining_hours
        )
        self.log_engine = LogAnomalyEngine(
            settings.model_dir,
            config.processing.log_contamination,
            config.processing.log_anomaly_threshold,
        )
        self.correlation = CorrelationEngine(
            repository,
            config.dependency_graph(),
            {name: set(item.dependencies) for name, item in config.services.items()},
            config.processing.correlation_window_seconds,
            max_span_seconds=config.processing.correlation_max_span_seconds,
        )

    def _seasonal_period_steps(self) -> int:
        processing = self.config.processing
        return max(
            2, math.ceil(processing.seasonal_period_minutes * 60 / processing.aggregation_seconds)
        )

    def _persist_anomalies(self, events: list[AnomalyEvent]) -> int:
        inserted = self.repository.save_anomalies(events)
        for event in events:
            ANOMALY_SCORE.labels(event.service, event.source, event.anomaly_type).set(event.score)
        for event in inserted:
            ANOMALIES.labels(event.source, event.service, event.severity).inc()
        return len(inserted)

    def run_log_pipeline(self, end: datetime) -> dict[str, int]:
        processing = self.config.processing
        interval = processing.aggregation_seconds
        complete_end = datetime.fromtimestamp(
            int(end.timestamp()) // interval * interval, tz=end.tzinfo
        )
        start = complete_end - timedelta(hours=processing.history_hours)
        with PIPELINE_DURATION.labels("logs").time():
            records = self.loki.query_logs(start, complete_end - timedelta(microseconds=1))
        events: list[AnomalyEvent] = []
        successful_services = 0
        for service, service_config in self.config.services.items():
            try:
                service_records = [record for record in records if record.service == service]
                PROCESSED.labels("logs", service).inc(len(service_records))
                extractor = LogTemplateExtractor(
                    self.settings.state_dir / "drain3" / f"{service}.bin", restore=False
                )
                parsed = extractor.parse(service_records)
                extractor.save_snapshot()
                windows = LogFeatureExtractor().extract(parsed, interval)
                DATA_AVAILABILITY.labels("logs", service).set(len(windows))
                detected, model_info = self.log_engine.detect(
                    windows, service, service_config.criticality, processing.min_log_windows
                )
                events.extend(detected)
                if model_info:
                    self.repository.upsert_model(model_info)
                successful_services += 1
            except Exception:
                PIPELINE_FAILURES.labels(f"logs:{service}").inc()
                logger.exception("Log pipeline failed for %s", service)
        inserted = self._persist_anomalies(events)
        if successful_services:
            LAST_SUCCESS.labels("logs").set_to_current_time()
        return {
            "records": len(records),
            "anomalies": inserted,
            "successful_services": successful_services,
        }

    def _backtest_latest(
        self,
        service: str,
        metric: str,
        algorithm: str,
        values: np.ndarray,
        timestamps: list[datetime],
    ) -> tuple[float, float, float, str]:
        existing = self.repository.get_model(f"forecast:{service}:{metric}")
        selected_algorithm = existing.algorithm if existing else algorithm
        try:
            model = create_forecaster(
                selected_algorithm,
                seasonal_period=self._seasonal_period_steps(),
                confidence=self.config.processing.prediction_confidence,
            ).fit(values[:-1], timestamps[:-1])
        except Exception:
            model = create_forecaster(
                "seasonal_naive",
                seasonal_period=self._seasonal_period_steps(),
                confidence=self.config.processing.prediction_confidence,
            ).fit(values[:-1], timestamps[:-1])
        training_digest = hashlib.sha256(
            np.ascontiguousarray(values[:-1], dtype=float).tobytes()
        ).hexdigest()[:12]
        version = (
            f"backtest-{model.name}-{timestamps[-2].strftime('%Y%m%dT%H%M%SZ')}-{training_digest}"
        )
        predicted, lower, upper = model.predict(1)
        return float(predicted[0]), float(lower[0]), float(upper[0]), version

    def _run_one_metric(self, service: str, metric: str, end: datetime) -> list[AnomalyEvent]:
        processing = self.config.processing
        metric_config = self.config.metrics[metric]
        service_config = self.config.services[service]
        complete_end = datetime.fromtimestamp(
            int(end.timestamp()) // processing.aggregation_seconds * processing.aggregation_seconds,
            tz=end.tzinfo,
        )
        query_end = complete_end - timedelta(microseconds=1)
        start = query_end - timedelta(hours=processing.history_hours)
        points = self.prometheus.query_metrics(
            metric_config.query_for(service),
            service,
            metric,
            metric_config.unit,
            start,
            query_end,
            processing.query_step_seconds,
        )
        frame = preprocess_metric_points(points, processing.aggregation_seconds)
        DATA_AVAILABILITY.labels("metrics", service).set(len(frame))
        PROCESSED.labels("metrics", service).inc(len(points))
        if len(frame) < processing.min_metric_samples:
            return []
        timestamps = [pd.Timestamp(value).to_pydatetime() for value in frame["timestamp"]]
        values = frame["value"].astype(float).to_numpy()
        latest_timestamp = timestamps[-1]
        latest_actual = float(values[-1])
        previous = self.repository.find_forecast(
            service, metric, latest_timestamp, processing.aggregation_seconds // 2
        )
        if previous:
            predicted = previous.predicted
            lower = previous.lower_bound
            upper = previous.upper_bound
            version = previous.model_version
        else:
            predicted, lower, upper, version = self._backtest_latest(
                service, metric, metric_config.model, values, timestamps
            )
        historical = self.repository.recent_residuals(service, metric, latest_timestamp)
        historical_values = [item.residual for item in historical]
        residual = score_residual(
            timestamp=latest_timestamp,
            service=service,
            metric=metric,
            actual=latest_actual,
            predicted=predicted,
            lower_bound=lower,
            upper_bound=upper,
            historical_residuals=historical_values,
            model_version=version,
            threshold=processing.metric_anomaly_threshold,
            unhealthy_direction=metric_config.direction,
        )
        self.repository.save_residual(residual)
        events: list[AnomalyEvent] = []
        current_event = residual_anomaly_event(
            residual,
            criticality=service_config.criticality,
            unhealthy_direction=metric_config.direction,
            aggregation_seconds=processing.aggregation_seconds,
        )
        if current_event:
            current_event.evidence.update(residual_evidence(residual, historical_values))
            events.append(current_event)

        horizon_steps = max(
            1, math.ceil(processing.forecast_horizon_minutes * 60 / processing.aggregation_seconds)
        )
        model, model_info = self.model_manager.get_or_train(
            service,
            metric,
            metric_config.model,
            values,
            timestamps,
            seasonal_period=self._seasonal_period_steps(),
            confidence=processing.prediction_confidence,
            validation_horizon=horizon_steps,
        )
        forecasts = make_forecast_points(
            model,
            service,
            metric,
            model_info.version,
            latest_timestamp,
            horizon_steps,
            processing.aggregation_seconds,
        )
        self.repository.save_forecasts(forecasts)
        if forecasts:
            FORECAST_VALUE.labels(service, metric).set(forecasts[0].predicted)
            FORECAST_BOUND.labels(service, metric, "lower").set(forecasts[0].lower_bound)
            FORECAST_BOUND.labels(service, metric, "upper").set(forecasts[0].upper_bound)
        if metric_config.degradation_threshold is not None:
            warning = predictive_degradation_event(
                forecasts,
                latest_actual=latest_actual,
                latest_timestamp=latest_timestamp,
                criticality=service_config.criticality,
                unhealthy_direction=metric_config.direction,
                degradation_threshold=metric_config.degradation_threshold,
                aggregation_seconds=processing.aggregation_seconds,
            )
            if warning:
                events.append(warning)
        return events

    def run_metric_pipeline(self, end: datetime) -> dict[str, int]:
        events: list[AnomalyEvent] = []
        processed = 0
        with PIPELINE_DURATION.labels("metrics").time():
            for service in self.config.services:
                for metric in self.config.metrics:
                    try:
                        events.extend(self._run_one_metric(service, metric, end))
                        processed += 1
                    except Exception:
                        PIPELINE_FAILURES.labels(f"metrics:{service}:{metric}").inc()
                        logger.exception("Metric pipeline failed for %s/%s", service, metric)
        inserted = self._persist_anomalies(events)
        if processed:
            LAST_SUCCESS.labels("metrics").set_to_current_time()
        return {"series": processed, "anomalies": inserted}

    def run_once(self) -> dict[str, Any]:
        started = utc_now()
        ANOMALY_SCORE.clear()
        summary: dict[str, Any] = {"started_at": started.isoformat()}
        try:
            summary["logs"] = self.run_log_pipeline(started)
        except Exception:
            PIPELINE_FAILURES.labels("logs").inc()
            logger.exception("Log pipeline failed")
        try:
            summary["metrics"] = self.run_metric_pipeline(started)
        except Exception:
            PIPELINE_FAILURES.labels("metrics").inc()
            logger.exception("Metric pipeline failed")
        try:
            touched = self.correlation.process(started - timedelta(hours=1))
            summary["incidents_touched"] = touched
        except Exception:
            PIPELINE_FAILURES.labels("correlation").inc()
            logger.exception("Correlation pipeline failed")
        summary["finished_at"] = utc_now().isoformat()
        summary["counts"] = self.repository.counts()
        self.repository.set_state("worker", summary)
        return summary
