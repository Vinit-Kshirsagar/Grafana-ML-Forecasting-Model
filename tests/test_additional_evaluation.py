from predictive_observability.bgl_evaluation import load_bgl_windows, run_bgl_evaluation
from predictive_observability.config import load_config
from predictive_observability.scenario_benchmark import (
    run_scenario_benchmark,
    weight_sensitivity,
)


def test_bgl_windows_and_chronological_evaluation(tmp_path):
    lines = []
    for index in range(200):
        label = "KERNDTLB" if index // 10 in {2, 5, 10, 18} and index % 10 == 0 else "-"
        level = "SEVERE" if label != "-" else "INFO"
        lines.append(
            f"{label} 1117838570 2005.06.03 node {index} node RAS KERNEL {level} "
            f"message number {index}"
        )
    path = tmp_path / "BGL.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    windows = load_bgl_windows(path, window_size=10, max_lines=200)
    assert len(windows) == 20
    assert sum(window["label"] == "failure" for window in windows) == 4

    report = run_bgl_evaluation(
        path,
        seed=7,
        window_size=10,
        max_lines=200,
        snapshot_path=tmp_path / "drain.json",
    )
    assert report["protocol"]["split"] == "chronological 40/20/40; no shuffling"
    assert report["split"]["calibration_failure"] > 0
    assert report["split"]["test_failure"] > 0
    assert report["metrics"]["isolation_forest_base"]["calibrated"]["threshold"] >= 0
    assert report["metrics"]["isolation_forest_base"]["calibrated"]["sampled"]["positive_prior"] > 0
    assert report["dataset"]["sha256"]


def test_scenario_benchmark_and_weight_sensitivity():
    config = load_config("config/services.yaml")
    report = run_scenario_benchmark(config, repeats=2)
    assert report["repeats_per_scenario"] == 2
    assert len(report["scenarios"]) == 10
    assert report["aggregate"]["top1_accuracy"] >= 0
    sensitivity = weight_sensitivity(config, repeats=2)
    assert len(sensitivity["rows"]) == 7
    assert sensitivity["rows"][0]["variant"] == "baseline"
