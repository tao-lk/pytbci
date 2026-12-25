"""Runtime determinism checks for the retained models."""

from __future__ import annotations

import numpy as np

import tbci


_DOCS = [
    ["a", "b", "c", "d"],
    ["b", "c", "d", "e"],
    ["a", "d", "e", "f"],
    ["c", "e", "f", "a"],
    ["b", "f", "a", "d"],
    ["e", "a", "c", "b"],
] * 4

_PREVALENCE = np.array([[float(i % 2)] for i in range(len(_DOCS))])
_KEYWORDS = {"anchor": ["a", "b"]}


def test_cvb0_models_reproduce_same_seed():
    fits = [
        lambda: tbci.LDA(3, sampler="cvb0", seed=7).fit(_DOCS, iters=15),
        lambda: tbci.DMR(3, sampler="cvb0", seed=7).fit(
            _DOCS, features=_PREVALENCE, iters=15),
        lambda: tbci.KeyATM(_KEYWORDS, num_topics=3, sampler="cvb0", seed=7).fit(
            _DOCS, iters=15),
    ]
    for make in fits:
        a = make()
        b = make()
        assert np.array_equal(a.topic_word, b.topic_word)
        assert np.array_equal(a.doc_topic, b.doc_topic)


def test_cvb0_thread_count_does_not_change_result():
    for make in (
        lambda threads: tbci.LDA(3, sampler="cvb0", seed=7).fit(
            _DOCS, iters=15, num_threads=threads),
        lambda threads: tbci.DMR(3, sampler="cvb0", seed=7).fit(
            _DOCS, features=_PREVALENCE, iters=15, num_threads=threads),
        lambda threads: tbci.KeyATM(_KEYWORDS, num_topics=3, sampler="cvb0",
                                    seed=7).fit(_DOCS, iters=15, num_threads=threads),
    ):
        a = make(1)
        b = make(4)
        assert np.array_equal(a.topic_word, b.topic_word)
        assert np.array_equal(a.doc_topic, b.doc_topic)


def test_stm_and_ctm_reproduce_same_seed():
    prevalence = np.column_stack([
        np.ones(len(_DOCS)), np.array([float(i % 2) for i in range(len(_DOCS))])
    ])
    for make in (
        lambda: tbci.STM(3, seed=7).fit(_DOCS, prevalence=prevalence, iters=15),
        lambda: tbci.CTM(3, seed=7).fit(_DOCS, iters=15),
    ):
        a = make()
        b = make()
        assert np.array_equal(a.topic_word, b.topic_word)
        assert np.array_equal(a.doc_topic, b.doc_topic)