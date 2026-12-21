import json

from predictive_observability.evaluation import (
    classification_metrics,
    recall_at_false_positive_budget,
    run_evaluation,
)


def test_classification_metrics_counts_confusion_matrix():
    result = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["f1"] == 0.5


def test_evaluation_report_is_reproducible_and_serialisable(tmp_path):
    first = run_evaluation()
    second = run_evaluation()
    for report in (first, second):
        report.pop("experiment_timestamp")
    assert first == second
    destination = tmp_path / "report.json"
    destination.write_text(json.dumps(first))
    assert "static_error_count_baseline" in first["log_anomaly_detection"]
    assert first["metric_forecasting_and_detection"]["split"]["shuffle"] is False


def test_recall_budget_uses_the_allowed_false_positive_count():
    actual = [0] * 95 + [1] * 5
    scores = list(range(95)) + [95, 96, 97, 98, 99]
    result = recall_at_false_positive_budget(actual, scores, 0.05)
    assert result["false_positive_budget"] == 0.05
    assert result["score_cutoff"] == 90
    assert result["recall"] == 1.0
    assert recall_at_false_positive_budget(actual, scores, 0.01)["score_cutoff"] == 94
