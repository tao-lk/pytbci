"""Tests for the retained result containers and their ``to_frame()`` views."""

from __future__ import annotations

import numpy as np
import pytest

import tbci
from tbci.core import keyatm
from tbci.shared.results import FrameDict, KeywordDiagnostics, TimePrevalenceCI

pd = pytest.importorskip("pandas")


def test_result_classes_live_in_shared_results_not_root():
    assert not hasattr(tbci, "FrameDict")
    for name in ("FrameDict", "KeywordDiagnostics", "TimePrevalenceCI"):
        assert hasattr(tbci.shared.results, name)
    assert tbci.shared.results.FrameDict is FrameDict


def test_framedict_is_still_a_dict():
    fd = FrameDict({"mean": 0.7, "topic": [0, 1]})
    assert fd == {"mean": 0.7, "topic": [0, 1]}
    assert isinstance(fd, dict)
    assert fd["mean"] == 0.7
    assert fd.get("missing") is None
    assert dict(**fd).keys() == fd.keys()


def test_visualize_keywords_to_frame_stacks_sets():
    docs = [["tax", "market", "trade", "war", "troop"]] * 10
    kw = {"econ": ["tax", "market", "absent"], "war": ["war"]}
    vis = keyatm.visualize_keywords(docs, kw)
    assert isinstance(vis, KeywordDiagnostics)
    assert set(vis) == {"econ", "war"}
    df = vis.to_frame()
    assert list(df.columns) == [
        "set", "keyword", "count", "proportion", "doc_freq", "in_vocab",
    ]
    assert len(df) == 4
    assert set(df["set"]) == {"econ", "war"}
    assert df[df["keyword"] == "absent"]["count"].iloc[0] == 0


def test_time_prevalence_ci_to_frame_melts():
    T, K = 3, 2
    tpc = TimePrevalenceCI({
        "labels": ["2013", "2014", "2015"],
        "mean": np.arange(T * K, dtype=float).reshape(T, K),
        "ci_low": np.zeros((T, K)),
        "ci_high": np.ones((T, K)),
        "sd": np.full((T, K), 0.1),
    })
    assert isinstance(tpc, TimePrevalenceCI)
    assert list(tpc["labels"]) == ["2013", "2014", "2015"]
    df = tpc.to_frame()
    assert list(df.columns) == ["period", "topic", "mean", "ci_low", "ci_high", "sd"]
    assert len(df) == T * K
    row = df[(df["period"] == "2014") & (df["topic"] == 1)].iloc[0]
    assert row["mean"] == 3.0 and row["ci_high"] == 1.0