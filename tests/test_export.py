"""Export contracts for common arrays, model-specific tables and panel frames."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import tbci
from tbci import export


def _docs(n=18):
    rng = np.random.default_rng(4)
    pools = (
        [f"alpha{i}" for i in range(5)],
        [f"beta{i}" for i in range(5)],
    )
    return [
        [pools[i % 2][int(rng.integers(5))] for _ in range(8)]
        for i in range(n)
    ]


@pytest.fixture(scope="module")
def lda():
    model = tbci.LDA(num_topics=3, seed=7)
    model.fit(_docs(), iters=20)
    return model


def _read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def test_export_model_writes_common_tables_arrays_and_manifest(lda, tmp_path):
    out = tmp_path / "lda"
    meta = {"doc_id": [f"d{i}" for i in range(lda.doc_topic.shape[0])]}
    files = export.export_model(
        lda, str(out), topn=6, long=True, include_draws=False, doc_meta=meta
    )
    for key in ("topic_word", "doc_topic", "top_words", "topic_summary",
                "arrays", "manifest"):
        assert key in files
        assert Path(files[key]).is_file()

    topic_word = _read_csv(files["topic_word"])
    assert topic_word[0] == ["topic", "topic_name", "term", "prob", "rank"]
    assert len(topic_word) == 1 + 3 * len(lda.vocabulary)

    doc_topic = _read_csv(files["doc_topic"])
    assert doc_topic[0] == ["doc_id", "topic_0", "topic_1", "topic_2"]
    assert len(doc_topic) == 1 + lda.doc_topic.shape[0]
    assert doc_topic[1][0] == "d0"

    top_words = _read_csv(files["top_words"])
    assert top_words[0] == ["topic", "topic_name", "rank", "term", "prob"]
    assert len(top_words) == 1 + 3 * 6

    summary = _read_csv(files["topic_summary"])
    assert summary[0] == [
        "topic", "topic_name", "prevalence", "entropy", "top_prob", "top_terms",
    ]
    assert len(summary) == 1 + 3

    bundle = np.load(files["arrays"])
    assert bundle["topic_word"].shape == (3, len(lda.vocabulary))
    assert bundle["doc_topic"].shape == lda.doc_topic.shape

    manifest = json.loads(Path(files["manifest"]).read_text(encoding="utf-8"))
    assert manifest["model"] == "LDA"
    assert manifest["num_topics"] == 3
    assert manifest["num_documents"] == lda.doc_topic.shape[0]
    assert "topic_word" in manifest["exports"]


def test_export_panel_writes_frame_table(lda, tmp_path):
    import tbci.viz as viz

    panel = viz.word_cloud(lda, topic=0, n=16)
    csv_path = export.export_panel(panel, str(tmp_path / "cloud.csv"))
    rows = _read_csv(csv_path)
    assert rows[0] == ["term", "prob", "x", "y", "fontsize"]
    assert len(rows) > 1
    json_path = export.export_panel(panel, str(tmp_path / "cloud.json"))
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert isinstance(payload, list) and payload


def test_export_model_handles_callable_topic_word_and_optional_errors(tmp_path):
    class DTM:
        num_topics = 2
        num_times = 3
        topic_names = ["t0", "t1"]
        vocabulary = ["a", "b", "c", "d"]
        doc_topic = np.array([[0.8, 0.2], [0.3, 0.7]])

        def topic_word(self, time):
            base = np.array([[0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]])
            return base * (1.0 + 0.05 * time)

        def word_drift(self, topic):
            return {"rising": [("a", 0.1)], "falling": [("b", -0.1)]}

    files = export.export_model(DTM(), str(tmp_path / "dtm"), topn=3)
    assert Path(files["topic_word"]).is_file()
    assert Path(files["topic_word_by_time"]).is_file()
    assert Path(files["word_drift"]).is_file()
    bundle = np.load(files["topic_word_by_time"])
    assert bundle["value"].shape == (3, 2, 4)

    class KeyATM:
        num_topics = 2
        vocabulary = ["a", "b", "c"]
        description = "a b c"
        topic_word = np.array([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]])
        doc_topic = np.array([[0.7, 0.3], [0.4, 0.6]])

        @property
        def time_prevalence(self):
            raise RuntimeError("model was fit without timestamps")

        @property
        def transition_matrix(self):
            raise RuntimeError("model was fit without timestamps")

    key_files = export.export_model(KeyATM(), str(tmp_path / "keyatm"), topn=3)
    assert Path(key_files["manifest"]).is_file()
    assert "time_prevalence" not in key_files
    assert "transition_matrix" not in key_files