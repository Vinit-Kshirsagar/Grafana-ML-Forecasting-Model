from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from predictive_observability.domain import LogRecord
from predictive_observability.log_anomaly import (
    FEATURE_NAMES,
    IsolationForestLogDetector,
    LogFeatureExtractor,
    LogTemplateExtractor,
    StatisticalLogDetector,
)


def records(messages):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        LogRecord(
            timestamp=start + timedelta(seconds=index),
            service="payment-service",
            level="ERROR" if "failed" in message else "INFO",
            message=message,
            raw_message=message,
        )
        for index, message in enumerate(messages)
    ]


def feature_row(errors=1, total=30, new_templates=0):
    return {
        "total_count": float(total),
        "error_count": float(errors),
        "warning_count": 1.0,
        "unique_template_count": 6.0,
        "error_ratio": errors / total,
        "warning_ratio": 1 / total,
        "new_template_count": float(new_templates),
        "rare_template_count": 1.0,
        "template_frequency_variation": 0.4,
        "template_entropy": 0.8,
        "max_template_ratio": 0.55,
    }


def test_drain_templates_group_numeric_variants(tmp_path):
    extractor = LogTemplateExtractor(tmp_path / "drain.bin")
    parsed = extractor.parse(
        records(["User 123 connected", "User 456 connected", "Database failed 7"])
    )
    assert parsed[0].template_id == parsed[1].template_id
    assert parsed[0].is_new_template
    assert not parsed[1].is_new_template
    assert parsed[2].template_id != parsed[0].template_id
    extractor.save_snapshot()
    assert (tmp_path / "drain.bin").exists()
    restored = LogTemplateExtractor(tmp_path / "drain.bin", restore=True)
    restored_record = restored.parse(records(["User 789 connected"]))[0]
    assert restored_record.template_id == parsed[0].template_id
    assert not restored_record.is_new_template


def test_feature_extraction_counts_ratios_templates_and_windows():
    parsed = LogTemplateExtractor().parse(
        records(["Request completed", "Database failed 12", "Database failed 13"])
    )
    windows = LogFeatureExtractor().extract(parsed, 60)
    assert len(windows) == 1
    features = windows[0].features
    assert features["total_count"] == 3
    assert features["error_count"] == 2
    assert features["error_ratio"] == pytest.approx(2 / 3)
    assert features["new_template_count"] == 2
    assert windows[0].samples
    assert set(features) == set(FEATURE_NAMES)


def test_statistical_detector_detects_error_distribution_change():
    history = pd.DataFrame([feature_row(errors=value) for value in [0, 1, 0, 2, 1, 0, 1]])
    current = pd.Series(feature_row(errors=18, new_templates=2))
    result = StatisticalLogDetector().detect(history, current)
    assert result["score"] >= 0.68
    assert result["deviations"]["error_ratio"]["robust_z_score"] > 3


def test_isolation_forest_training_scoring_and_persistence(tmp_path):
    history = pd.DataFrame(
        [feature_row(errors=int(value)) for value in np.random.default_rng(4).integers(0, 3, 80)]
    )
    model = IsolationForestLogDetector(contamination=0.02).fit(history)
    normal_score = model.score(pd.Series(feature_row(errors=1)))
    anomaly_score = model.score(pd.Series(feature_row(errors=28, new_templates=4)))
    assert anomaly_score > normal_score
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = IsolationForestLogDetector.load(path)
    assert loaded.score(pd.Series(feature_row(errors=1))) == pytest.approx(normal_score)
    assert loaded.version == model.version
    batch = loaded.score_many(history.head(8))
    assert batch.shape == (8,)
    np.testing.assert_allclose(
        batch, [loaded.score(row) for _, row in history.head(8).iterrows()]
    )
