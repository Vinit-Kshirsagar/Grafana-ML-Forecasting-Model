import hashlib
import logging
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from predictive_observability.adapters import LokiAdapter, PrometheusAdapter
from predictive_observability.config import PlatformConfig
from predictive_observability.correlation import CorrelationEngine
from predictive_observability.domain import AnomalyEvent, ensure_utc, utc_now
from predictive_observability.forecasting import (
    ModelManager,
    create_forecaster,
    finite_forecast,
    make_forecast_points,
    preprocess_metric_points,
)
from predictive_observability.log_anomaly import (
    LogAnomalyEngine,
    LogFeatureExtractor,
    LogTemplateExtractor,
)
from predictive_observability.metric_anomaly import (
    RESIDUAL_HISTORY_BUCKETS,
    comparable_residuals,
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
    METRIC_BUCKETS,
    METRIC_INFERENCE_ELIGIBLE,
    METRIC_INFERENCE_SKIPS,
    PIPELINE_DURATION,
    PIPELINE_FAILURES,
    PROCESSED,
)

logger = logging.getLogger(__name__)


def _latest_training_run(
    keep: np.ndarray, observed: np.ndarray, min_rows: int, min_observed: int
) -> slice | None:
    boundaries = np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2)
    for start, stop in reversed(boundaries):
        if stop - start >= min_rows and np.count_nonzero(observed[start:stop]) >= min_observed:
            return slice(start, stop)
    return None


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
        processing = config.processing
        metric_pairs = max(1, len(config.metrics) * len(config.services))
        # Reserve the other half of the worker interval for processing and the log pipeline.
        query_budget = settings.processing_interval_seconds / (2 * metric_pairs)
        self.prometheus = PrometheusAdapter(
            settings.prometheus_url,
            timeout=processing.prometheus_timeout_seconds,
            query_budget=min(processing.prometheus_query_budget_seconds, query_budget),
            max_attempts=processing.prometheus_max_attempts,
            backoff=processing.prometheus_backoff_seconds,
        )
        self.model_manager = ModelManager(
            repository, settings.model_dir, config.processing.retraining_hours
        )
        self.log_engine = LogAnomalyEngine(
            settings.model_dir,
            config.processing.log_contamination,
            config.processing.log_anomaly_threshold,
            threshold_provenance=config.processing.log_threshold_provenance,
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
                extractor = LogTemplateExtractor.for_rolling_history(
                    self.settings.state_dir / "drain3" / f"{service}.json"
                )
                parsed = extractor.parse(service_records)
                if service_records:
                    stats = extractor.stats()
                    logger.info(
                        "Drain3 templates service=%s clusters=%d cap_hit_nodes=%d max_children=%d",
                        service,
                        stats["cluster_count"],
                        stats["cap_hit_nodes"],
                        stats["max_children"],
                    )
                    try:
                        extractor.save_snapshot(history_start=start)
                    except Exception:
                        PIPELINE_FAILURES.labels(f"logs:{service}:drain3_checkpoint").inc()
                        logger.exception("Could not save Drain3 checkpoint for %s", service)
                windows = LogFeatureExtractor().extract(parsed, interval)
                DATA_AVAILABILITY.labels("logs", service, "windows").set(len(windows))
                previous = self.repository.get_model(f"logs:{service}:isolation_forest")
                detected, model_info = self.log_engine.detect(
                    windows,
                    service,
                    service_config.criticality,
                    processing.min_log_windows,
                    previous_model=previous,
                )
                events.extend(detected)
                if model_info and model_info is not previous:
                    self.repository.upsert_model(model_info)
                    self.log_engine.prune_artifacts(model_info)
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
        metric_config = self.config.metrics[metric]
        default_order = metric_config.arima_orders[0]
        configuration = existing.configuration if existing else {}
        compatible = configuration.get("requested_algorithm") == algorithm
        selected_algorithm = existing.algorithm if existing and compatible else "seasonal_naive"
        order = tuple(configuration.get("arima_order") or default_order)
        try:
            model = create_forecaster(
                selected_algorithm,
                seasonal_period=self._seasonal_period_steps(),
                confidence=self.config.processing.prediction_confidence,
                arima_order=order,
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
        steps = (timestamps[-1] - timestamps[-2]) // timedelta(
            seconds=self.config.processing.aggregation_seconds
        )
        predicted, lower, upper = finite_forecast(model, steps)
        return float(predicted[-1]), float(lower[-1]), float(upper[-1]), version

    def _forecast_training_mask(
        self, service: str, metric: str, history: pd.DataFrame
    ) -> np.ndarray:
        timestamps = history["timestamp"]
        interval = timedelta(seconds=self.config.processing.aggregation_seconds)
        windows = self.repository.metric_simulation_windows(
            service,
            metric,
            timestamps.iloc[0].to_pydatetime(),
            timestamps.iloc[-1].to_pydatetime() + interval,
        )
        excluded = np.zeros(len(history), dtype=bool)
        for start, end in windows:
            excluded |= ((timestamps + interval > start) & (timestamps < end)).to_numpy()
        # A short fill may have used a simulated observation as one of its anchors.
        imputed = history["imputed"].to_numpy()
        for index in np.flatnonzero(excluded):
            for direction in (-1, 1):
                neighbor = index + direction
                while 0 <= neighbor < len(history) and imputed[neighbor]:
                    excluded[neighbor] = True
                    neighbor += direction
        return ~excluded

    def _load_metric_history(self, service: str, metric: str, end: datetime) -> pd.DataFrame:
        processing = self.config.processing
        metric_config = self.config.metrics[metric]
        interval = processing.aggregation_seconds
        step = processing.query_step_seconds
        complete_end = math.floor(ensure_utc(end).timestamp()) // interval * interval
        history_start = complete_end - (processing.history_hours * 3600 // interval) * interval
        # Anchor evaluations to the epoch so overlapping cycles query the same instants.
        first_evaluation = (history_start + step - 1) // step * step
        # Use the last complete evaluation instant on the step grid. Unlike a
        # microsecond-shifted boundary, this preserves every valid sample.
        last_evaluation = (
            complete_end - step if complete_end % step == 0 else complete_end // step * step
        )
        points = []
        if history_start < complete_end and first_evaluation <= last_evaluation:
            points = self.prometheus.query_metrics(
                metric_config.query_for(service),
                service,
                metric,
                metric_config.unit,
                datetime.fromtimestamp(first_evaluation, UTC),
                datetime.fromtimestamp(last_evaluation, UTC),
                step,
            )
        PROCESSED.labels("metrics", service).inc(len(points))
        return preprocess_metric_points(
            points,
            interval,
            aggregation=metric_config.aggregation,
            start=datetime.fromtimestamp(history_start, UTC),
            end=datetime.fromtimestamp(complete_end, UTC),
        )

    def _run_one_metric(self, service: str, metric: str, end: datetime) -> list[AnomalyEvent]:
        processing = self.config.processing
        metric_config = self.config.metrics[metric]
        service_config = self.config.services[service]
        try:
            frame = self._load_metric_history(service, metric, end)
        except Exception:
            DATA_AVAILABILITY.labels("metrics", service, metric).set(math.nan)
            for state in ("observed", "imputed", "missing"):
                METRIC_BUCKETS.labels(service, metric, state).set(math.nan)
            METRIC_INFERENCE_ELIGIBLE.labels(service, metric).set(0)
            METRIC_INFERENCE_SKIPS.labels(service, metric, "input_error").inc()
            raise
        missing_indices = np.flatnonzero(frame["value"].isna().to_numpy())
        imputed_count = int(frame["imputed"].sum())
        observed_count = len(frame) - imputed_count - len(missing_indices)
        DATA_AVAILABILITY.labels("metrics", service, metric).set(observed_count + imputed_count)
        METRIC_BUCKETS.labels(service, metric, "observed").set(observed_count)
        METRIC_BUCKETS.labels(service, metric, "imputed").set(imputed_count)
        METRIC_BUCKETS.labels(service, metric, "missing").set(len(missing_indices))
        history = frame.iloc[missing_indices[-1] + 1 :] if len(missing_indices) else frame
        if frame.empty:
            skip_reason = "no_complete_buckets"
        elif history.empty or history["imputed"].iat[-1]:
            skip_reason = "latest_bucket_unobserved"
        elif len(history) < 5 or (~history["imputed"]).sum() < processing.min_metric_samples:
            # Model selection needs two validation rows and three training rows.
            skip_reason = "insufficient_contiguous_history"
        else:
            skip_reason = None
        METRIC_INFERENCE_ELIGIBLE.labels(service, metric).set(int(skip_reason is None))
        if skip_reason:
            METRIC_INFERENCE_SKIPS.labels(service, metric, skip_reason).inc()
            logger.info(
                "Metric inference skipped for %s/%s: %s observed=%d imputed=%d missing=%d",
                service,
                metric,
                skip_reason,
                observed_count,
                imputed_count,
                len(missing_indices),
            )
            return []
        timestamps = [value.to_pydatetime() for value in history["timestamp"]]
        values = history["value"].to_numpy(dtype=float)
        latest_timestamp = timestamps[-1]
        latest_actual = float(values[-1])
        forecast_interval = timedelta(seconds=processing.aggregation_seconds)
        clean = self._forecast_training_mask(service, metric, history)
        observed = ~history["imputed"].to_numpy()
        horizon_steps = max(
            1, math.ceil(processing.forecast_horizon_minutes * 60 / processing.aggregation_seconds)
        )
        previous = self.repository.find_forecast(
            service, metric, latest_timestamp, processing.aggregation_seconds // 2
        )
        if previous:
            predicted = previous.predicted
            lower = previous.lower_bound
            upper = previous.upper_bound
            version = previous.model_version
        elif clean.all():
            predicted, lower, upper, version = self._backtest_latest(
                service, metric, metric_config.model, values, timestamps
            )
        else:
            backtest = _latest_training_run(clean[:-1], observed[:-1], 3, 3)
            version = None
            if backtest and (latest_timestamp - timestamps[backtest.stop - 1]) <= (
                horizon_steps * forecast_interval
            ):
                predicted, lower, upper, version = self._backtest_latest(
                    service,
                    metric,
                    metric_config.model,
                    np.r_[values[backtest], latest_actual],
                    [*timestamps[backtest], latest_timestamp],
                )
        events: list[AnomalyEvent] = []
        if version is not None:
            historical = self.repository.recent_residuals(
                service, metric, latest_timestamp, limit=RESIDUAL_HISTORY_BUCKETS
            )
            historical_values = comparable_residuals(
                historical,
                timestamp=latest_timestamp,
                predicted=predicted,
                lower_bound=lower,
                upper_bound=upper,
                model_version=version,
                interval=forecast_interval,
                excluded={
                    timestamp for timestamp, keep in zip(timestamps, clean, strict=True) if not keep
                },
            )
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
            current_event = residual_anomaly_event(
                residual,
                criticality=service_config.criticality,
                unhealthy_direction=metric_config.direction,
                aggregation_seconds=processing.aggregation_seconds,
                residual_history_count=len(historical_values),
            )
            if current_event:
                current_event.evidence.update(residual_evidence(residual, historical_values))
                events.append(current_event)

        training = _latest_training_run(clean, observed, 5, processing.min_metric_samples)
        if training is None:
            return events
        lead_steps = (latest_timestamp - timestamps[training.stop - 1]) // forecast_interval
        if lead_steps >= horizon_steps:
            return events
        model, model_info = self.model_manager.get_or_train(
            service,
            metric,
            metric_config.model,
            values[training],
            timestamps[training],
            seasonal_period=self._seasonal_period_steps(),
            confidence=processing.prediction_confidence,
            validation_horizon=horizon_steps,
            min_selection_samples=processing.forecast_min_selection_samples,
            arima_orders=metric_config.arima_orders,
            observed=observed[training],
            anomaly_threshold=processing.metric_anomaly_threshold,
            threshold_provenance=processing.metric_threshold_provenance,
        )
        forecasts = make_forecast_points(
            model,
            service,
            metric,
            model_info.version,
            latest_timestamp,
            horizon_steps - lead_steps,
            processing.aggregation_seconds,
            lead_steps=lead_steps,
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
