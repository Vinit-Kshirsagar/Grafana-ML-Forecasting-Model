import numpy as np
import pytest

from predictive_observability.tracebench_evaluation import (
    choose_f1_threshold,
    split_normal_tasks,
)


def test_hash_groups_never_cross_train_validation_test():
    duplicate = np.asarray([1.0, 0.0, 0.0])
    unique = np.asarray([0.0, 1.0, 0.0])
    groups = [
        {
            "label": "normal",
            "scenario": "NM_one",
            "vectors": np.asarray([duplicate, duplicate, unique]),
        },
        {
            "label": "normal",
            "scenario": "NM_two",
            "vectors": np.asarray([duplicate, unique, unique]),
        },
    ]
    with pytest.raises(ValueError, match="undersized partition"):
        split_normal_tasks(groups, 42)


def test_hash_group_split_does_not_duplicate_task_counts():
    first = np.asarray([1.0, 0.0, 0.0])
    second = np.asarray([0.0, 1.0, 0.0])
    third = np.asarray([0.0, 0.0, 1.0])
    groups = [
        {
            "label": "normal",
            "scenario": "NM_one",
            "vectors": np.asarray([first, first, second, third]),
        },
        {
            "label": "normal",
            "scenario": "NM_two",
            "vectors": np.asarray([first, second, second, third]),
        },
    ]
    with pytest.raises(ValueError, match="undersized partition"):
        split_normal_tasks(groups, 42)


def test_threshold_uses_normal_and_calibration_failures():
    normal = np.asarray([0.1, 0.2, 0.3, 0.4])
    failures = np.asarray([0.35, 0.8, 0.9])
    result = choose_f1_threshold(normal, failures)
    assert result["rule"] == "max_f1_on_validation_normal_plus_calibration_failures"
    assert result["threshold"] == 0.35
    assert result["calibration_metrics"]["f1"] == 0.8571428571428571
    assert result["calibration_normal_count"] == 4
    assert result["calibration_failure_count"] == 3
    assert result["calibration_metrics"]["f1"] == 0.8571428571428571
