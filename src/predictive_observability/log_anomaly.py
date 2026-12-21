import base64
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.persistence_handler import PersistenceHandler
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.ensemble import IsolationForest

from predictive_observability.config import MIN_ISOLATION_FOREST_WINDOWS
from predictive_observability.domain import (
    AnomalyEvent,
    LogRecord,
    ModelInfo,
    ParsedLog,
    ensure_utc,
    severity_for_score,
    utc_now,
)
from predictive_observability.normalisation import deduplicate_and_sort, log_identity
from predictive_observability.telemetry import PIPELINE_FAILURES

logger = logging.getLogger(__name__)


class _RollingTemplateCheckpoint(PersistenceHandler):
    """Store Drain3 state and rolling record assignments as one atomic checkpoint."""

    def __init__(self, path: Path):
        self.path = path
        self.assignments: dict[str, tuple[float, str, str, bool]] = {}
        self.dirty = False

    def load_state(self) -> bytes | None:
        if not self.path.exists():
            return None
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("Unsupported log template checkpoint version")
        state = base64.b64decode(payload["drain"], validate=True)
        assignments = {}
        for key, (timestamp, template_id, template, new) in payload["assignments"].items():
            if not isinstance(new, bool) or not all(
                isinstance(value, str) for value in (key, template_id, template)
            ):
                raise ValueError("Invalid log template assignment")
            assignments[key] = (float(timestamp), template_id, template, new)
        self.assignments = assignments
        return state

    def save_state(self, state: bytes) -> None:
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as file:
                temporary = Path(file.name)
                json.dump(
                    {
                        "version": 1,
                        "drain": base64.b64encode(state).decode("ascii"),
                        "assignments": self.assignments,
                    },
                    file,
                    separators=(",", ":"),
                )
            os.replace(temporary, self.path)
            self.dirty = False
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


BLOCK_ID = re.compile(r"blk_-?\d+")
IP_ENDPOINT = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
HEX_VALUE = re.compile(r"\b0x[0-9a-fA-F]+\b")
LONG_DIGITS = re.compile(r"\b\d{4,}\b")


def mask_message(message: str) -> str:
    """Mask volatile identifiers before Drain3 mining, not raw evidence."""
    masked = BLOCK_ID.sub("blk_<*>", message)
    masked = IP_ENDPOINT.sub("<*>", masked)
    masked = HEX_VALUE.sub("<*>", masked)
    return LONG_DIGITS.sub("<*>", masked)


class LogTemplateExtractor:
    """Drain3 template extraction with stable cluster IDs and optional snapshots."""

    def __init__(
        self,
        state_path: str | Path | None = None,
        restore: bool = False,
        *,
        max_children: int = 1024,
    ):
        config = TemplateMinerConfig()
        config.drain_depth = 4
        config.drain_sim_th = 0.45
        config.drain_max_children = max_children
        self.state_path = Path(state_path) if state_path else None
        self.max_children = max_children
        persistence = FilePersistence(str(self.state_path)) if restore and self.state_path else None
        self.miner = TemplateMiner(persistence_handler=persistence, config=config)  # ty: ignore[invalid-argument-type]
        self.checkpoint: _RollingTemplateCheckpoint | None = None

    @classmethod
    def for_rolling_history(cls, path: Path) -> "LogTemplateExtractor":
        extractor = cls(path)
        checkpoint = _RollingTemplateCheckpoint(path)
        if path.exists():
            try:
                extractor.miner.persistence_handler = checkpoint
                extractor.miner.load_state()
            except Exception:
                logger.warning("Rebuilding unreadable Drain3 checkpoint %s", path, exc_info=True)
                extractor = cls(path)
                checkpoint = _RollingTemplateCheckpoint(path)
            finally:
                extractor.miner.persistence_handler = None  # ty: ignore[invalid-assignment]
        extractor.checkpoint = checkpoint
        return extractor

    def parse(self, records: list[LogRecord], *, learn: bool = True) -> list[ParsedLog]:
        parsed: list[ParsedLog] = []
        occurrence_counts: Counter[str] = Counter()
        for record in deduplicate_and_sort(records):
            cluster_id, template, new = self._assign_template(record, learn=learn)
            occurrence_counts[cluster_id] += 1
            parsed.append(
                ParsedLog(
                    **record.model_dump(),
                    template_id=cluster_id,
                    template=template,
                    is_new_template=new,
                    is_rare_template=occurrence_counts[cluster_id] <= 3,
                )
            )
        return parsed

    def _assign_template(self, record: LogRecord, *, learn: bool = True) -> tuple[str, str, bool]:
        if self.checkpoint is not None:
            timestamp, service, message, request_id = log_identity(record)
            identity = json.dumps((timestamp.isoformat(), service, message, request_id))
            key = hashlib.sha256(identity.encode()).hexdigest()
            cached = self.checkpoint.assignments.get(key)
            if cached is not None:
                return cached[1:]
        masked = mask_message(record.message)
        if not learn:
            cluster = self.miner.match(masked)
            if cluster is None:
                return "unmatched", masked, True
            return str(cluster.cluster_id), str(cluster.get_template()), False
        result = self.miner.add_log_message(masked)
        assignment = (
            str(result["cluster_id"]),
            str(result["template_mined"]),
            result["change_type"] == "cluster_created",
        )
        if self.checkpoint is not None:
            self.checkpoint.assignments[key] = (record.timestamp.timestamp(), *assignment)
            self.checkpoint.dirty = True
        return assignment

    def stats(self) -> dict[str, int]:
        """Return mined cluster count and nodes whose fan-out reached the cap."""
        cap_hits = 0
        pending = [self.miner.drain.root_node]
        seen = 0
        while pending:
            node = pending.pop()
            seen += 1
            children = list(node.key_to_child_node.values())
            if len(children) >= self.max_children:
                cap_hits += 1
            pending.extend(children)
        return {
            "cluster_count": len(self.miner.drain.clusters),
            "node_count": seen,
            "cap_hit_nodes": cap_hits,
            "max_children": self.max_children,
        }

    def save_snapshot(self, *, history_start: datetime | None = None) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.checkpoint is not None:
            if history_start is not None:
                cutoff = ensure_utc(history_start).timestamp()
                retained = {
                    key: assignment
                    for key, assignment in self.checkpoint.assignments.items()
                    if assignment[0] >= cutoff
                }
                if len(retained) != len(self.checkpoint.assignments):
                    self.checkpoint.assignments = retained
                    self.checkpoint.dirty = True
            if not self.checkpoint.dirty:
                return
            self.miner.persistence_handler = self.checkpoint
            try:
                self.miner.save_state("manual_snapshot")
            finally:
                self.miner.persistence_handler = None  # ty: ignore[invalid-assignment]
            return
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
    evidence: dict[str, Any] = field(default_factory=dict)
    session_key: str | None = None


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
TRANSITION_FEATURE_NAMES = [f"transition_{index}" for index in range(10)]
EVALUATION_FEATURE_NAMES = [*FEATURE_NAMES, *TRANSITION_FEATURE_NAMES, "new_transition_count"]


def fit_transition_vocabulary(
    windows: list[LogFeatureWindow], top_n: int = 10
) -> dict[tuple[str, str], int]:
    counts: Counter[tuple[str, str]] = Counter()
    for window in windows:
        transitions = window.evidence.get("transitions", {})
        for left, right in transitions:
            counts[(left, right)] += transitions[(left, right)]
    return {
        transition: index for index, (transition, _count) in enumerate(counts.most_common(top_n))
    }


def fit_templates_for_evaluation(
    records: list[LogRecord], snapshot_path: str | Path
) -> LogTemplateExtractor:
    """Fit once on training data and persist a stable miner for separate test runs."""
    extractor = LogTemplateExtractor(snapshot_path)
    extractor.parse(records)
    extractor.save_snapshot()
    return extractor


def restore_templates_for_evaluation(snapshot_path: str | Path) -> LogTemplateExtractor:
    return LogTemplateExtractor(snapshot_path, restore=True)


class LogFeatureExtractor:
    def extract(
        self,
        records: list[ParsedLog],
        interval_seconds: int = 60,
        *,
        include_transitions: bool = False,
        top_transitions: int = 10,
        transition_vocabulary: dict[tuple[str, str], int] | None = None,
    ) -> list[LogFeatureWindow]:
        grouped: dict[tuple[str, object], list[ParsedLog]] = defaultdict(list)
        for record in records:
            if record.session_key:
                key: object = record.session_key
            else:
                epoch = int(record.timestamp.timestamp())
                start_epoch = epoch - epoch % interval_seconds
                key = datetime.fromtimestamp(start_epoch, tz=record.timestamp.tzinfo)
            grouped[(record.service, key)].append(record)
        if not grouped:
            return []

        windows: list[LogFeatureWindow] = []
        interval = timedelta(seconds=interval_seconds)
        for (service, group_key), items in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1])
        ):
            start = (
                group_key if isinstance(group_key, datetime) else datetime.min.replace(tzinfo=UTC)
            )
            end = group_key + interval if isinstance(group_key, datetime) else start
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
            if include_transitions:
                ordered = sorted(items, key=lambda item: item.timestamp)
                transitions = Counter(
                    (left.template_id, right.template_id)
                    for left, right in zip(ordered, ordered[1:], strict=False)
                )
                if transition_vocabulary is None:
                    for index in range(top_transitions):
                        features[f"transition_{index}"] = 0.0
                    for index, (_transition, count) in enumerate(
                        transitions.most_common(top_transitions)
                    ):
                        features[f"transition_{index}"] = float(count)
                    features["new_transition_count"] = 0.0
                else:
                    if transition_vocabulary:
                        for index in range(top_transitions):
                            features[f"transition_{index}"] = 0.0
                        for transition, index in transition_vocabulary.items():
                            features[f"transition_{index}"] = float(transitions[transition])
                    else:
                        for index, (_transition, count) in enumerate(
                            transitions.most_common(top_transitions)
                        ):
                            features[f"transition_{index}"] = float(count)
                    features["new_transition_count"] = float(
                        sum(
                            count
                            for transition, count in transitions.items()
                            if transition not in transition_vocabulary
                        )
                    )
            windows.append(
                LogFeatureWindow(
                    service=service,
                    window_start=start,
                    window_end=end,
                    features=features,
                    template_counts=dict(counts),
                    templates={item.template_id: item.template for item in items},
                    samples=list(dict.fromkeys(item.message for item in items))[:5],
                    evidence={"transitions": dict(transitions) if include_transitions else {}},
                    session_key=group_key if isinstance(group_key, str) else None,
                )
            )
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
    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        *,
        include_transitions: bool = False,
    ):
        self.contamination = contamination
        self.random_state = random_state
        self.include_transitions = include_transitions
        self.model: IsolationForest | None = None
        self.score_floor = 0.0
        self.score_ceiling = 1.0
        self.feature_names = EVALUATION_FEATURE_NAMES if include_transitions else FEATURE_NAMES
        identity = f"{contamination}|{random_state}|{','.join(self.feature_names)}"
        self.model_family_version = (
            f"isolation-forest-v2-{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
        )
        self.version = self.model_family_version

    def fit(self, history: pd.DataFrame) -> "IsolationForestLogDetector":
        if len(history) < MIN_ISOLATION_FOREST_WINDOWS:
            raise ValueError("At least five historical log windows are required")
        matrix = history[self.feature_names].astype(float).to_numpy()
        self.model = IsolationForest(
            n_estimators=150,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model.fit(matrix)
        self.version = self._version_for_matrix(matrix)
        training_scores = -self.model.score_samples(matrix)
        self.score_floor = float(np.quantile(training_scores, 0.01))
        self.score_ceiling = float(np.quantile(training_scores, 0.99))
        if self.score_ceiling - self.score_floor < 1e-9:
            self.score_ceiling = self.score_floor + 1e-9
        return self

    def _version_for_matrix(self, matrix: np.ndarray) -> str:
        digest = hashlib.sha256(np.ascontiguousarray(matrix, dtype=float).tobytes())
        return f"{self.model_family_version}-{digest.hexdigest()[:12]}"

    def version_for(self, history: pd.DataFrame) -> str:
        return self._version_for_matrix(history[self.feature_names].to_numpy(dtype=float))

    def score(self, current: pd.Series) -> float:
        if not self.model:
            raise RuntimeError("Isolation Forest must be fitted before inference")
        matrix = current[self.feature_names].astype(float).to_numpy().reshape(1, -1)
        raw_score = float(-self.model.score_samples(matrix)[0])
        return float(
            np.clip((raw_score - self.score_floor) / (self.score_ceiling - self.score_floor), 0, 1)
        )

    def score_many(self, rows: pd.DataFrame) -> np.ndarray:
        """Score a batch in one scikit-learn call using the fitted mapping."""
        if not self.model:
            raise RuntimeError("Isolation Forest must be fitted before inference")
        matrix = rows[self.feature_names].astype(float).to_numpy()
        raw_scores = -self.model.score_samples(matrix)
        return np.clip(
            (raw_scores - self.score_floor) / (self.score_ceiling - self.score_floor), 0, 1
        )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
        try:
            joblib.dump(self, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, *, checksum: str | None = None) -> "IsolationForestLogDetector":
        with Path(path).open("rb") as artifact:
            if checksum is not None:
                if hashlib.file_digest(artifact, "sha256").hexdigest() != checksum:
                    raise ValueError("Isolation Forest artifact checksum mismatch")
                artifact.seek(0)
            loaded = joblib.load(artifact)
        if not isinstance(loaded, cls):
            raise TypeError("Artifact is not an IsolationForestLogDetector")
        return loaded


class LogAnomalyEngine:
    def __init__(
        self,
        model_dir: str | Path,
        contamination: float = 0.05,
        threshold: float = 0.68,
        *,
        threshold_provenance: dict[str, Any] | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.contamination = contamination
        self.threshold = threshold
        self.threshold_provenance = threshold_provenance or {
            "source": "config/services.yaml",
            "note": "Initial operating point pending labelled calibration",
        }

    @staticmethod
    def _frame(windows: list[LogFeatureWindow]) -> pd.DataFrame:
        return pd.DataFrame([item.features for item in windows], columns=pd.Index(FEATURE_NAMES))

    def _fit_or_load(
        self,
        history: pd.DataFrame,
        current: pd.Series,
        service: str,
        previous_model: ModelInfo | None,
    ) -> tuple[IsolationForestLogDetector, float, ModelInfo]:
        model = IsolationForestLogDetector(self.contamination)
        # Keep the most recent fifth of normal history as a held-out calibration
        # slice. The model is fitted only on the earlier portion; the threshold is
        # a quantile of scores on that slice, not an unexplained constant.
        calibration_size = max(5, len(history) // 5)
        if len(history) - calibration_size >= MIN_ISOLATION_FOREST_WINDOWS:
            fit_history = history.iloc[:-calibration_size]
            calibration = history.iloc[-calibration_size:]
        else:
            fit_history = history
            calibration = history.iloc[0:0]
        version = model.version_for(fit_history)
        artifact = self.model_dir / "logs" / service / f"{version}.joblib"
        checksum = previous_model.configuration.get("artifact_sha256") if previous_model else None
        if previous_model and previous_model.version == version and checksum:
            try:
                loaded = model.load(artifact, checksum=checksum)
                if loaded.version != version or loaded.model is None:
                    raise ValueError("Isolation Forest artifact metadata mismatch")
            except Exception:
                logger.warning("Rebuilding unreadable Isolation Forest artifact for %s", service)
            else:
                info = previous_model
                return loaded, self._checked_score(loaded, current), info

        model.fit(fit_history)
        calibration_scores = (
            np.asarray([model.score(row) for _, row in calibration.iterrows()])
            if len(calibration)
            else np.asarray([])
        )
        quantile = min(0.999, max(0.5, 1.0 - self.contamination))
        threshold = (
            float(np.quantile(calibration_scores, quantile))
            if len(calibration_scores)
            else self.threshold
        )
        threshold = max(0.01, min(0.99, threshold))
        score = self._checked_score(model, current)
        model.save(artifact)
        with artifact.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        training_scores = np.asarray(
            [model.score(row) for _, row in fit_history[model.feature_names].iterrows()]
        )
        model_info = ModelInfo(
            model_key=f"logs:{service}:isolation_forest",
            name=f"{service} log anomaly detector",
            algorithm="isolation_forest",
            version=model.version,
            service=service,
            training_timestamp=utc_now(),
            training_dataset=(
                f"Loki {len(fit_history)} fit windows plus {len(calibration)} held-out windows"
            ),
            configuration={
                "contamination": self.contamination,
                "features": model.feature_names,
                "artifact_sha256": checksum,
            },
            evaluation={
                "threshold": threshold,
                "configured_threshold": self.threshold,
                "threshold_provenance": {
                    **self.threshold_provenance,
                    "calibration_rule": f"{quantile:.3f} quantile of held-out normal scores",
                    "calibration_windows": len(calibration),
                },
                "calibration": "fit-prefix score mapping; threshold from held-out suffix",
                "calibration_quantile": quantile,
                "calibration_exceedance_rate": float(np.mean(calibration_scores >= threshold))
                if len(calibration_scores)
                else 0.0,
                "training_exceedance_rate": float(np.mean(training_scores >= threshold)),
                "training_threshold_quantile": float(np.mean(training_scores <= threshold)),
            },
            artifact_path=str(artifact),
            active=True,
        )
        return model, score, model_info

    @staticmethod
    def _checked_score(model: IsolationForestLogDetector, current: pd.Series) -> float:
        score = model.score(current)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Isolation Forest returned an invalid anomaly score")
        return score

    @staticmethod
    def prune_artifacts(model: ModelInfo) -> None:
        artifact = Path(model.artifact_path)
        try:
            old_artifacts = sorted(
                (path for path in artifact.parent.glob("*.joblib") if path != artifact),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            for path in old_artifacts[4:]:
                path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not prune old Isolation Forest artifacts for %s", model.service)

    def detect(
        self,
        windows: list[LogFeatureWindow],
        service: str,
        criticality: str,
        min_history: int = 6,
        *,
        previous_model: ModelInfo | None = None,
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

        if len(history) < MIN_ISOLATION_FOREST_WINDOWS:
            return events, None
        try:
            model, score, model_info = self._fit_or_load(history, current, service, previous_model)
        except Exception:
            PIPELINE_FAILURES.labels(f"logs:{service}:isolation_forest").inc()
            logger.exception(
                "Isolation Forest failed for %s; retaining statistical detection", service
            )
            return events, None
        threshold = model_info.evaluation.get("threshold", self.threshold)
        if score >= threshold:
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
