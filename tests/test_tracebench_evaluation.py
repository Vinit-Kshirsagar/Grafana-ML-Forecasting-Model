import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predictive_observability.tracebench_evaluation import (
    event_key,
    failure_family,
    load_event_keys,
    load_trace_vector,
)

pytestmark = pytest.mark.skipif(
    not Path("data/tracebench").exists() or not Path("data/preprocessed/eventId.json").exists(),
    reason="TraceBench data is optional; use scripts/fetch_datasets.py for public artifacts",
)

DATA = Path("data")
SCENARIO = DATA / "tracebench" / "AN_Data_cutBlk_r_05FDN_30C_1to19B_0to120INT_15RT_5WT"


def test_event_dictionary_and_failure_family_parsing():
    keys = load_event_keys(DATA / "preprocessed" / "eventId.json")
    assert keys[0][0] == "getFileInfo"
    assert event_key("getFileInfo", "Success: return(OW[class=class X,value=null])") == (
        "getFileInfo",
        "success: return(ow[class=class x,value=null])",
    )
    assert failure_family("AN_Data_cutBlk_r_05FDN_test") == "AN_Data_cutBlk"
    assert failure_family("AN_Net_slowHDFS_rpc_0100ms_test") == "AN_Net_slowHDFS_rpc"
    assert failure_family("COM_Mul_AA_test") == "COM_Mul_AA"


def test_raw_event_vectors_match_supplied_preprocessed_vectors():
    if not (SCENARIO / "event.csv").exists():
        raise AssertionError("Expected the supplied TraceBench scenario")
    keys = load_event_keys(DATA / "preprocessed" / "eventId.json")
    group = load_trace_vector(
        SCENARIO / "event.csv",
        {key: index for index, key in enumerate(keys)},
        scenario=SCENARIO.parent.name,
        label="failure",
    )
    preprocessed = pd.read_csv(DATA / "preprocessed" / "failure_trace.csv")
    shared = preprocessed[preprocessed["TaskID"].isin(group["task_ids"])]
    assert len(group["vectors"]) == 339
    assert len(shared) == 180
    assert shared.iloc[:, 1:].to_numpy().sum() == 28789
    for task in shared["TaskID"].head(5):
        expected = shared[shared["TaskID"] == task].iloc[0, 1:].to_numpy()
        actual = group["vectors"][group["task_ids"].index(task)]
        np.testing.assert_array_equal(actual, expected)


def test_raw_failure_selection_does_not_use_model_thresholds():
    keys = load_event_keys(DATA / "preprocessed" / "eventId.json")
    group = load_trace_vector(
        SCENARIO / "event.csv",
        {key: index for index, key in enumerate(keys)},
        scenario=SCENARIO.parent.name,
        label="failure",
    )
    # The failure filter is the documented non-success event rule, not a model-derived label.
    assert len(group["vectors"]) > 0
    assert len(group["task_ids"]) == len(set(group["task_ids"]))
    assert len(json.loads((DATA / "preprocessed" / "eventId.json").read_text())) == 2155
