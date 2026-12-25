"""Tests for external topic-model adapters and causal-layer integration."""

from __future__ import annotations

import numpy as np
import pytest

import tbci
from tbci import causal
from tbci.causal import adapters
from tbci.causal.adapters import (
    ExternalTopicModel,
    TOPIC_MODEL_ADAPTERS,
    from_external_topic_model,
    list_topic_adapters,
    register_topic_adapter,
    unregister_topic_adapter,
)
from tbci.shared.effects import model_family


def _clear_registry():
    for name in list(TOPIC_MODEL_ADAPTERS):
        unregister_topic_adapter(name)


def test_external_topic_model_validates_and_normalizes():
    model = ExternalTopicModel(
        doc_topic=[[1.0, 3.0], [2.0, 2.0]],
        topic_word=[[2.0, 2.0, 0.0], [0.0, 1.0, 3.0]],
        vocabulary=["alpha", "beta", "gamma"],
        topic_names=["economy", "health"],
        doc_lengths=[5, 7],
        source={"origin": "unit-test"},
        display_name="foreign_lda",
    )
    assert model.family == "external"
    assert model.model_family == "external"
    assert model_family(model) == "external"
    assert model.num_docs == 2 and model.num_topics == 2
    assert np.allclose(model.doc_topic.sum(axis=1), 1.0)
    assert np.allclose(model.topic_word.sum(axis=1), 1.0)
    assert model.top_words(2) == [["alpha", "beta"], ["gamma", "beta"]]
    one = model.top_words(1, topic=1, weights=True)
    assert one[0][0] == "gamma" and abs(one[0][1] - 0.75) < 1e-12
    assert "foreign_lda" in repr(model)
    assert model.source["origin"] == "unit-test"


def test_external_topic_model_validation_errors():
    with pytest.raises(ValueError):
        ExternalTopicModel(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, -1.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], topic_word=[[0.5, 0.5]], vocabulary=["a", "b"])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], topic_word=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        ExternalTopicModel(
            [[1.0, 2.0]],
            topic_word=[[1.0, 0.0], [0.0, 1.0]],
            vocabulary=["a", "b", "c"],
        )
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], vocabulary=["a", "b"])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], topic_names=["a", "b", "c"])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], theta_draws=[[[1.0, 0.0], [1.0, 0.0]]])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], theta_draws=np.ones((2, 1, 2)))
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], theta_draws=[[[0.5, 0.2]]])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], topic_names=["a", "b"], doc_lengths=[1.0, 2.0])
    with pytest.raises(ValueError):
        ExternalTopicModel([[1.0, 2.0]], doc_lengths=[-1.0])


def test_external_topic_model_without_topic_word_and_padding_names():
    model = ExternalTopicModel([[1.0, 1.0], [3.0, 1.0]])
    assert model.topic_word is None and model.vocabulary is None
    assert model.topic_names == ["topic_0", "topic_1"]
    with pytest.raises(ValueError):
        model.top_words(2)
    named = ExternalTopicModel([[1.0, 1.0]], topic_names=["only_one"])
    assert named.topic_names == ["only_one", "topic_1"]


def test_from_external_topic_model_matrix_mapping_and_attributes():
    direct = from_external_topic_model(
        doc_topic=[[1.0, 1.0], [3.0, 1.0]],
        topic_word=[[0.8, 0.2], [0.1, 0.9]],
        vocabulary=["left", "right"],
    )
    assert direct.num_docs == 2 and direct.top_words(1)[0] == ["left"]

    mapped = from_external_topic_model({"doc_topic": [[2.0, 2.0]], "source": {"k": 1}})
    assert mapped.num_topics == 2 and mapped.source == {"k": 1}

    class Box(object):
        doc_topic = np.array([[1.0, 3.0], [2.0, 2.0]])
        topic_word = np.array([[1.0, 0.0], [0.0, 1.0]])
        vocabulary = ["zero", "one"]
        topic_names = ["t0", "t1"]
        doc_lengths = np.array([2.0, 3.0])
        theta_draws = np.array([[[1.0, 0.0], [0.0, 1.0]]])

    boxed = from_external_topic_model(Box())
    assert boxed.display_name == "Box"
    assert boxed.topic_names == ["t0", "t1"]
    assert boxed.source["backend"] == "attributes"
    assert boxed.theta_draws is not None

    with pytest.raises(TypeError):
        from_external_topic_model(object())
    with pytest.raises(ValueError):
        from_external_topic_model(object(), backend="unknown-backend")


def test_from_sklearn_preset_and_auto_detection():
    class FakeSklearn(object):
        components_ = np.array([[0.6, 0.4, 0.0], [0.0, 0.3, 0.7]])

        def transform(self, X):
            return np.array([[0.2, 0.8], [0.9, 0.1], [0.5, 0.5]])

        def get_feature_names_out(self):
            return np.array(["alpha", "beta", "gamma"])

    model = FakeSklearn()
    X = np.zeros((3, 3))
    direct = ExternalTopicModel.from_sklearn(model, X)
    assert direct.num_docs == 3 and direct.num_topics == 2
    assert direct.top_words(1)[0] == ["alpha"]
    assert direct.source["backend"] == "sklearn"
    assert direct.source["model"] == "FakeSklearn"

    auto = from_external_topic_model(model, X=X, display_name="sk_topic")
    assert auto.display_name == "sk_topic"
    assert auto.vocabulary == ["alpha", "beta", "gamma"]

    class MissingComponents(object):
        def transform(self, X):
            return X

    class NoFeatureNames(object):
        components_ = model.components_

        def transform(self, X):
            return model.transform(X)

    with pytest.raises(TypeError):
        ExternalTopicModel.from_sklearn(MissingComponents(), X, vocabulary=["a"])
    with pytest.raises(ValueError):
        ExternalTopicModel.from_sklearn(NoFeatureNames(), X, vocabulary=None)


def test_from_gensim_preset_and_auto_detection():
    class FakeGensim(object):
        def __init__(self):
            self.id2word = {0: "alpha", 1: "beta", 2: "gamma"}

        def get_topics(self):
            return np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])

        def get_document_topics(self, bow, minimum_probability=0.0):
            assert minimum_probability == 0.0
            return [(0, 0.7), (1, 0.3)] if len(bow) else []

    model = FakeGensim()
    corpus = [[(0, 2), (1, 1)], [(2, 3)], [(0, 1)]]
    wrapped = ExternalTopicModel.from_gensim(model, corpus)
    assert wrapped.doc_topic.shape == (3, 2)
    assert np.allclose(wrapped.doc_topic[0], [0.7, 0.3])
    assert np.allclose(wrapped.doc_lengths, [3.0, 3.0, 1.0])
    assert wrapped.vocabulary == ["alpha", "beta", "gamma"]
    assert wrapped.source["backend"] == "gensim"

    auto = from_external_topic_model(model, bow_corpus=iter(corpus))
    assert auto.num_docs == 3 and auto.num_topics == 2

    class EmptyGensim(FakeGensim):
        def get_document_topics(self, bow, minimum_probability=0.0):
            return []

    with pytest.raises(ValueError):
        ExternalTopicModel.from_gensim(EmptyGensim(), corpus)


def test_from_bertopic_enforces_outlier_policy_and_subsets_draws():
    class FakeBertopic(object):
        def transform(self, docs):
            return [0, 1, -1], np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])

        def get_topic(self, topic_id):
            return {
                0: [("alpha", 0.7), ("beta", 0.3)],
                1: [("gamma", 0.6), ("delta", 0.4)],
            }.get(topic_id, [])

    model = FakeBertopic()
    docs = ["a", "b", "c"]
    draws = np.array([
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        [[0.8, 0.2], [0.1, 0.9], [0.2, 0.8]],
    ])
    wrapped = ExternalTopicModel.from_bertopic(
        model, docs, doc_lengths=[10, 20, 30], theta_draws=draws,
    )
    assert wrapped.num_docs == 2 and wrapped.num_topics == 2
    assert wrapped.source["dropped_outliers"] == 1
    assert np.allclose(wrapped.doc_lengths, [10.0, 20.0])
    assert wrapped.theta_draws.shape == (2, 2, 2)
    assert np.allclose(wrapped.theta_draws[:, 1, :], draws[:, 1, :])
    assert wrapped.top_words(2) == [["alpha", "beta"], ["gamma", "delta"]]
    assert wrapped.topic_names == ["topic_0", "topic_1"]

    with pytest.raises(ValueError):
        ExternalTopicModel.from_bertopic(model, docs, skip_outliers=False)

    auto = from_external_topic_model(model, docs=docs)
    assert auto.num_docs == 2 and auto.source["backend"] == "bertopic"

    class AllOutliers(FakeBertopic):
        def transform(self, docs):
            return [-1, -1], np.ones((2, 2))

    with pytest.raises(ValueError):
        ExternalTopicModel.from_bertopic(AllOutliers(), ["a", "b"])


def test_adapter_registry_and_explicit_callable():
    _clear_registry()
    try:
        @register_topic_adapter("unit_adapter")
        def unit_adapter(obj, **kwargs):
            return {"doc_topic": obj["theta"], "source": {"custom": True}}

        assert list_topic_adapters() == ["unit_adapter"]
        wrapped = from_external_topic_model(
            {"theta": [[1.0, 1.0], [3.0, 1.0]]}, adapter="unit_adapter",
        )
        assert wrapped.num_docs == 2 and wrapped.source["custom"] is True

        with pytest.raises(ValueError):
            register_topic_adapter("unit_adapter", lambda obj, **kw: {})
        register_topic_adapter("unit_adapter", lambda obj, **kw: {"doc_topic": [[1.0, 1.0]]}, overwrite=True)
        replaced = from_external_topic_model({"ignored": True}, adapter="unit_adapter")
        assert replaced.num_docs == 1

        assert unregister_topic_adapter("unit_adapter") is True
        assert unregister_topic_adapter("unit_adapter") is False
        assert list_topic_adapters() == []
        with pytest.raises(KeyError):
            from_external_topic_model({}, adapter="unit_adapter")
    finally:
        _clear_registry()

    def callable_adapter(obj, **kwargs):
        return ExternalTopicModel(obj["theta"], source={"explicit": True})

    wrapped = from_external_topic_model({"theta": [[2.0, 2.0]]}, adapter=callable_adapter)
    assert wrapped.source == {"explicit": True}
    with pytest.raises(TypeError):
        from_external_topic_model(object(), adapter=lambda obj, **kw: 123)
    with pytest.raises(ValueError):
        register_topic_adapter("", lambda obj: ExternalTopicModel([[1.0, 1.0]]))
    with pytest.raises(TypeError):
        register_topic_adapter("bad", 42)


def test_external_topic_adapter_feeds_causal_extract_and_effects():
    theta = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5], [0.1, 0.9]])
    draws = np.repeat(theta[None, :, :], 5, axis=0)
    draws[:, 0, :] = np.array([0.7, 0.3])
    model = ExternalTopicModel(
        doc_topic=theta,
        topic_word=np.array([[0.6, 0.4], [0.1, 0.9]]),
        vocabulary=["left", "right"],
        theta_draws=draws,
        display_name="foreign_model",
        source={"package": "tests"},
    )
    assert causal.uncertainty_level(model) == "external_bootstrap"
    measurement = causal.extract(model, nsims=3, seed=0)
    assert measurement.family == "external"
    assert measurement.model == "foreign_model"
    assert measurement.uncertainty == "external_bootstrap"
    assert measurement.theta.shape == (4, 2)
    assert measurement.theta_draws.shape == (3, 4, 2)
    assert np.allclose(measurement.theta_draws[0], draws[0])
    assert measurement.source == {"package": "tests"}
    assert measurement.vocabulary == ["left", "right"]
    assert measurement.topic_names == ["topic_0", "topic_1"]

    no_draws = ExternalTopicModel(theta)
    assert causal.uncertainty_level(no_draws) == "none"
    plain = causal.extract(no_draws)
    assert plain.uncertainty == "none" and plain.theta_draws is None

    # A native helper that requires draws must fail with a directive message.
    with pytest.raises(ValueError, match="external_draws"):
        causal.topic_exposure(no_draws, corpus=[[], [], [], []], outcome=np.arange(4.0))

    exposure = causal.topic_exposure(
        model, corpus=[[], [], [], []], outcome=np.array([0.1, 0.4, 0.9, 1.3]),
    )
    assert exposure.measurement.topic_names == ["topic_0", "topic_1"]
    folded = causal.extract(model, nsims=8, seed=3)
    assert folded.theta_draws.shape == (8, 4, 2)

    declared = ExternalTopicModel(theta, treatment_blind=True)
    blind = causal.blind_topics(declared, nsims=3)
    assert blind.theta.shape == (4, 2)
    with pytest.raises(ValueError, match="treatment_blind"):
        causal.blind_topics(ExternalTopicModel(theta))
    with pytest.raises(ValueError):
        causal.blind_topics(ExternalTopicModel(theta, treatment_blind=False))