import json
from pathlib import Path

import numpy as np

from predictive_observability.tracebench_evaluation import (
    choose_f1_threshold,
    collect_tracebench,
    run_bounded_evaluation,
    split_normal_tasks,
)


def test_identical_vectors_never_cross_train_validation_test():
    """Duplicate vectors must stay in exactly one partition across two collections."""
    shared = np.asarray([1.0, 0.0, 0.0])
    groups = [
        {
            "label": "normal",
            "scenario": f"NM_{index}",
            "vectors": np.asarray([shared, shared, [float(index), 1.0, 0.0]]),
        }
        for index in range(12)
    ]
    splits, diagnostics = split_normal_tasks(groups, 42)
    hashes = {
        name: {np.ascontiguousarray(vector, dtype=np.float32).tobytes() for vector in vectors}
        for name, vectors in splits.items()
    }
    for left in hashes:
        for right in hashes:
            if left < right:
                assert not hashes[left] & hashes[right], (
                    f"Identical vectors leaked between {left} and {right}"
                )
    assert (
        sum(len(vector_hashes) for vector_hashes in hashes.values())
        == diagnostics["unique_normal_vectors"]
    )
    assert diagnostics["duplicate_normal_vectors"] == 23
    assert diagnostics["split_unit"] == "identical_vector_hash_group"


def test_committed_subset_runs_evaluator_end_to_end():
    root = Path("data/tracebench-subset")
    assert (root / "manifest.json").exists()
    report = run_bounded_evaluation(
        root / "tracebench",
        root / "preprocessed" / "eventId.json",
        seed=20261221,
        max_scenarios=4,
        max_normal_scenarios=4,
        max_tasks_per_scenario=30,
    )
    assert report["dataset"]["normal_scenarios_selected"] == 4
    assert report["split"]["test_failure"] > 0
    assert report["split"]["test_normal"] > 0
    assert report["metrics"]
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["scenario_count"] == len(manifest["scenarios"])


def test_normal_selection_count_is_after_truncation(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "eventId.json").write_text('[["op+success: complete", 1]]')
    header = (
        "TaskID,TID,OpName,StartTime,EndTime,HostAddress,HostName,Agent,Description\n"
    )
    for index in range(8):
        scenario = root / f"NM_{index}"
        scenario.mkdir()
        (scenario / "event.csv").write_text(
            header
            + "".join(
                f"task-{index}-{row},1,op,1,2,host,host,agent,Success: complete\n"
                for row in range(25)
            )
        )
    groups, metadata = collect_tracebench(
        root,
        root / "eventId.json",
        seed=1,
        max_scenarios=0,
        max_normal_scenarios=6,
        max_tasks_per_scenario=100,
    )
    assert len(groups) == 6
    assert metadata["normal_scenarios_available"] == 6
    assert metadata["normal_scenarios_selected"] == 6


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
