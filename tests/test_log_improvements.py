import json
import subprocess
import sys
from datetime import UTC, datetime

from predictive_observability.domain import LogRecord
from predictive_observability.log_anomaly import (
    FEATURE_NAMES,
    LogFeatureExtractor,
    LogTemplateExtractor,
    mask_message,
)
from predictive_observability.normalisation import infer_level


def record(message, second=0, session=None):
    return LogRecord(
        timestamp=datetime(2026, 1, 1, 0, 0, second, tzinfo=UTC),
        service="hdfs",
        message=message,
        raw_message=message,
        session_key=session,
    )


def test_masking_block_addresses_ports_hex_and_long_digits():
    message = "block blk_-12345 at 10.0.0.1:50010 host 0xdeadbeef id 123456789"
    masked = mask_message(message)
    assert "blk_-12345" not in masked
    assert "10.0.0.1:50010" not in masked
    assert "0xdeadbeef" not in masked
    assert "123456789" not in masked
    assert "blk_<*>" in masked


def test_snapshot_produces_identical_template_ids_across_processes(tmp_path):
    script = """
import json
from datetime import UTC, datetime
from predictive_observability.domain import LogRecord
from predictive_observability.log_anomaly import LogTemplateExtractor
records = [
    LogRecord(timestamp=datetime(2026,1,1,tzinfo=UTC), service="hdfs", message=message,
              raw_message=message)
    for message in ["block blk_-12345 read failed", "block blk_-67890 read failed"]
]
print(json.dumps([item.template_id for item in LogTemplateExtractor().parse(records)]))
"""
    outputs = [subprocess.check_output([sys.executable, "-c", script], text=True) for _ in range(2)]
    assert json.loads(outputs[0]) == json.loads(outputs[1])


def test_evaluation_parse_does_not_mutate_the_miner(tmp_path):
    first = LogTemplateExtractor(tmp_path / "stable.bin")
    first.parse([record("known template"), record("another template")])
    first.save_snapshot()
    restored = LogTemplateExtractor(tmp_path / "stable.bin", restore=True)
    before = restored.stats()["cluster_count"]
    unseen = restored.parse([record("never seen before")], learn=False)
    assert unseen[0].is_new_template
    assert unseen[0].template_id == "unmatched"
    assert restored.stats()["cluster_count"] == before


def test_cap_hits_are_reported_and_raising_the_cap_changes_the_tree():
    messages = [
        record(f"token{chr(65 + index // 26)}{chr(65 + index % 26)} request completed")
        for index in range(40)
    ]
    small = LogTemplateExtractor(max_children=2)
    small.parse(messages)
    large = LogTemplateExtractor(max_children=1024)
    large.parse(messages)
    assert small.stats()["cap_hit_nodes"] > 0
    assert large.stats()["cap_hit_nodes"] == 0
    assert large.stats()["cluster_count"] >= small.stats()["cluster_count"]


def test_session_and_transition_features_are_opt_in():
    records = [
        record("request completed", second=1, session="task-1"),
        record("database failed", second=2, session="task-1"),
        record("request completed", second=3, session="task-1"),
    ]
    parsed = LogTemplateExtractor().parse(records)
    windows = LogFeatureExtractor().extract(
        parsed,
        include_transitions=True,
        transition_vocabulary={},
    )
    assert len(windows) == 1
    assert windows[0].features["new_transition_count"] == 2
    assert windows[0].evidence["transitions"]
    assert set(windows[0].features) == set(FEATURE_NAMES) | {
        "transition_0",
        "transition_1",
        "new_transition_count",
    }


def test_dataset_level_inference_maps_keywords():
    assert infer_level("ciod: failed to read message prefix") == "ERROR"
    assert infer_level("data TLB error interrupt") == "ERROR"
    assert infer_level("warning for tree C1 wire") == "WARNING"
    assert infer_level("Kernel panic") == "CRITICAL"
    assert infer_level("request completed") == "INFO"
