import hashlib
import logging
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.ensemble import IsolationForest

from predictive_observability.domain import (
    AnomalyEvent,
    LogRecord,
    ModelInfo,
    ParsedLog,
    severity_for_score,
    utc_now,
)
from predictive_observability.normalisation import deduplicate_and_sort

logger = logging.getLogger(__name__)


class LogTemplateExtractor:
    """Drain3 template extraction with stable cluster IDs and optional snapshots."""

    def __init__(self, state_path: str | Path | None = None, restore: bool = False):
        config = TemplateMinerConfig()
        config.drain_depth = 4
        config.drain_sim_th = 0.45
        config.drain_max_children = 100
        self.state_path = Path(state_path) if state_path else None
        persistence = FilePersistence(str(self.state_path)) if restore and self.state_path else None
        self.miner = TemplateMiner(persistence_handler=persistence, config=config)

    def parse(self, records: list[LogRecord]) -> list[ParsedLog]:
        parsed: list[ParsedLog] = []
        occurrence_counts: Counter[int] = Counter()
        for record in deduplicate_and_sort(records):
            result = self.miner.add_log_message(record.message)
            cluster_id = int(result["cluster_id"])
            occurrence_counts[cluster_id] += 1
            parsed.append(
                ParsedLog(
                    **record.model_dump(),
                    template_id=str(cluster_id),
                    template=str(result["template_mined"]),
                    is_new_template=result["change_type"] == "cluster_created",
                    is_rare_template=occurrence_counts[cluster_id] <= 3,
                )
            )
        return parsed

    def save_snapshot(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        previous_handler = self.miner.persistence_handler
        try:
            self.miner.persistence_handler = FilePersistence(str(temporary))
            self.miner.save_state("manual_snapshot")
        finally:
            self.miner.persistence_handler = previous_handler
        os.replace(temporary, self.state_path)


@dataclass
class LogFeatureWindow:
    service: str
    window_start: datetime
    window_end: datetime
    features: dict[str, float]
    template_counts: dict[str, int] = field(default_factory=dict)
    templates: dict[str, str] = field(default_factory=dict)
    samples: list[str] = field(default_factory=list)


FEATURE_NAMES = [
    "total_count",
    "error_count",
    "warning_count",
    "unique_template_count",
    "error_ratio",
    "warning_ratio",
    "new_template_count",
    "rare_template_count",
    "template_frequency_variation",
    "template_entropy",
    "max_template_ratio",
]


class LogFeatureExtractor:
    def extract(
        self, records: list[ParsedLog], interval_seconds: int = 60
    ) -> list[LogFeatureWindow]:
        grouped: dict[tuple[str, datetime], list[ParsedLog]] = defaultdict(list)
        for record in records:
            epoch = int(record.timestamp.timestamp())
            start_epoch = epoch - epoch % interval_seconds
            start = datetime.fromtimestamp(start_epoch, tz=record.timestamp.tzinfo)
            grouped[(record.service, start)].append(record)
        if not grouped:
            return []

        windows: list[LogFeatureWindow] = []
        services = {service for service, _ in grouped}
        interval = timedelta(seconds=interval_seconds)
        for service in services:
            service_starts = [start for item_service, start in grouped if item_service == service]
            start = min(service_starts)
            final = max(service_starts)
            while start <= final:
                items = grouped.get((service, start), [])
                total = len(items)
                errors = sum(item.level in {"ERROR", "CRITICAL"} for item in items)
                warnings = sum(item.level == "WARNING" for item in items)
                counts = Counter(item.template_id for item in items)
                frequencies = np.asarray(list(counts.values()), dtype=float)
                variation = (
                    float(frequencies.std() / frequencies.mean())
                    if len(frequencies) and frequencies.mean() > 0
                    else 0.0
                )
                probabilities = frequencies / total if total else np.asarray([])
                entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
                normalised_entropy = entropy / math.log(len(counts)) if len(counts) > 1 else 0.0
                features = {
                    "total_count": float(total),
                    "error_count": float(errors),
                    "warning_count": float(warnings),
                    "unique_template_count": float(len(counts)),
                    "error_ratio": errors / total if total else 0.0,
                    "warning_ratio": warnings / total if total else 0.0,
                    "new_template_count": float(sum(item.is_new_template for item in items)),
                    "rare_template_count": float(sum(item.is_rare_template for item in items)),
                    "template_frequency_variation": variation,
                    "template_entropy": normalised_entropy,
                    "max_template_ratio": float(max(counts.values()) / total) if total else 0.0,
                }
                windows.append(
                    LogFeatureWindow(
                        service=service,
                        window_start=start,
                        window_end=start + interval,
                        features=features,
                        template_counts=dict(counts),
                        templates={item.template_id: item.template for item in items},
                        samples=list(dict.fromkeys(item.message for item in items))[:5],
                    )
                )
                start += interval
        return sorted(windows, key=lambda item: (item.service, item.window_start))


class StatisticalLogDetector:
    """Median/MAD detector; scores are quantile-like measures, not probabilities."""

    def detect(self, history: pd.DataFrame, current: pd.Series) -> dict[str, Any]:
        if len(history) < 3:
            return {"score": 0.0, "is_anomaly": False, "reason": "insufficient_history"}
        deviations: dict[str, dict[str, float]] = {}
        max_z = 0.0
        for name in FEATURE_NAMES:
            observed = float(current[name])
            values = history[name].astype(float).to_numpy()
            expected = float(np.median(values))
            mad = float(np.median(np.abs(values - expected)))
            scale = max(1.4826 * mad, abs(expected) * 0.01, 0.01)
            z_score = min(100.0, abs(observed - expected) / scale)
            deviations[name] = {
                "observed": observed,
                "expected_median": expected,
                "robust_z_score": round(z_score, 4),
            }
            max_z = max(max_z, z_score)
        score = 1.0 - math.exp(-max_z / 4.0)
        new_templates = float(current["new_template_count"])
        if new_templates:
            score = max(score, min(1.0, 0.55 + new_templates * 0.1))
        return {
            "score": round(min(1.0, score), 6),
            "max_robust_z_score": round(max_z, 4),
            "deviations": deviations,
        }


class IsolationForestLogDetector:
    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.model: IsolationForest | None = None
        self.score_floor = 0.0
        self.score_ceiling = 1.0
        self.feature_names = FEATURE_NAMES
        identity = f"{contamination}|{random_state}|{','.join(FEATURE_NAMES)}"
        self.model_family_version = (
            f"isolation-forest-v2-{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
        )
        self.version = self.model_family_version

    def fit(self, history: pd.DataFrame) -> "IsolationForestLogDetector":
        if len(history) < 5:
            raise ValueError("At least five historical log windows are required")
        matrix = history[self.feature_names].astype(float).to_numpy()
        self.model = IsolationForest(
            n_estimators=150,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model.fit(matrix)
        training_digest = hashlib.sha256(
            np.ascontiguousarray(matrix, dtype=float).tobytes()
        ).hexdigest()[:12]
        self.version = f"{self.model_family_version}-{training_digest}"
        training_scores = -self.model.score_samples(matrix)
        self.score_floor = float(np.quantile(training_scores, 0.01))
        self.score_ceiling = float(np.quantile(training_scores, 0.99))
        if self.score_ceiling - self.score_floor < 1e-9:
            self.score_ceiling = self.score_floor + 1e-9
        return self

    def score(self, current: pd.Series) -> float:
        if not self.model:
            raise RuntimeError("Isolation Forest must be fitted before inference")
        matrix = current[self.feature_names].astype(float).to_numpy().reshape(1, -1)
        raw_score = float(-self.model.score_samples(matrix)[0])
        return float(
            np.clip((raw_score - self.score_floor) / (self.score_ceiling - self.score_floor), 0, 1)
        )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        joblib.dump(self, temporary)
        os.replace(temporary, destination)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestLogDetector":
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError("Artifact is not an IsolationForestLogDetector")
        return loaded


class LogAnomalyEngine:
    def __init__(self, model_dir: str | Path, contamination: float = 0.05, threshold: float = 0.68):
        self.model_dir = Path(model_dir)
        self.contamination = contamination
        self.threshold = threshold

    @staticmethod
    def _frame(windows: list[LogFeatureWindow]) -> pd.DataFrame:
        return pd.DataFrame([item.features for item in windows], columns=FEATURE_NAMES)

    def detect(
        self,
        windows: list[LogFeatureWindow],
        service: str,
        criticality: str,
        min_history: int = 6,
    ) -> tuple[list[AnomalyEvent], ModelInfo | None]:
        if len(windows) < 2:
            return [], None
        current_window = windows[-1]
        history_windows = windows[:-1]
        if len(history_windows) < min_history:
            return [], None
        history = self._frame(history_windows)
        current = self._frame([current_window]).iloc[0]
        common_evidence = {
            "window_start": current_window.window_start.isoformat(),
            "window_end": current_window.window_end.isoformat(),
            "features": current_window.features,
            "template_counts": current_window.template_counts,
            "templates": current_window.templates,
            "log_samples": current_window.samples,
            "score_semantics": "Unscaled statistical/quantile anomaly score; not a probability",
        }
        events: list[AnomalyEvent] = []

        statistical = StatisticalLogDetector().detect(history, current)
        if statistical["score"] >= self.threshold:
            events.append(
                AnomalyEvent(
                    source="logs",
                    detector="robust_template_frequency_detector",
                    service=service,
                    anomaly_type="abnormal_log_feature_distribution",
                    timestamp=current_window.window_end,
                    window_start=current_window.window_start,
                    window_end=current_window.window_end,
                    severity=severity_for_score(statistical["score"], criticality),
                    score=statistical["score"],
                    model_version="robust-mad-v1",
                    evidence={**common_evidence, **statistical},
                )
            )

        model = IsolationForestLogDetector(self.contamination).fit(history)
        score = model.score(current)
        artifact = self.model_dir / "logs" / service / f"{model.version}.joblib"
        model.save(artifact)
        old_artifacts = sorted(
            (path for path in artifact.parent.glob("*.joblib") if path != artifact),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for old_artifact in old_artifacts[4:]:
            old_artifact.unlink()
        model_info = ModelInfo(
            model_key=f"logs:{service}:isolation_forest",
            name=f"{service} log anomaly detector",
            algorithm="isolation_forest",
            version=model.version,
            service=service,
            training_timestamp=utc_now(),
            training_dataset=f"Loki {len(history)} one-minute feature windows",
            configuration={"contamination": self.contamination, "features": FEATURE_NAMES},
            evaluation={
                "threshold": self.threshold,
                "calibration": "training score quantiles p01/p99",
            },
            artifact_path=str(artifact),
            active=True,
        )
        if score >= self.threshold:
            events.append(
                AnomalyEvent(
                    source="logs",
                    detector="isolation_forest_log_detector",
                    service=service,
                    anomaly_type="multivariate_log_anomaly",
                    timestamp=current_window.window_end,
                    window_start=current_window.window_start,
                    window_end=current_window.window_end,
                    severity=severity_for_score(score, criticality),
                    score=score,
                    model_version=model.version,
                    evidence={
                        **common_evidence,
                        "raw_score_mapping": {"p01": model.score_floor, "p99": model.score_ceiling},
                        "threshold": self.threshold,
                    },
                )
            )
        return events, model_info
