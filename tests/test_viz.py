"""Visualization contracts on the 13-model scope."""

from __future__ import annotations

import numpy as np
import pytest

import tbci
import tbci.viz as viz


MODEL_NAMES = [
    "STM", "KeyATM", "STS", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "LDA", "CTM", "Scholar", "SupervisedLDA",
]
CONTENT_MODELS = {"STM", "STS", "SAGE"}
NO_POSTERIOR = {"DTM", "DETM", "TopicsOverTime", "Scholar"}


def _theta(d=12, k=2):
    arr = np.zeros((d, k), dtype=np.float64)
    for i in range(d):
        arr[i, i % k] = 0.75
        arr[i, (i + 1) % k] = 0.25
    return arr


def _stub(name, d=12, k=2):
    cls = type(name, (), {"doc_topic": _theta(d, k),
                          "topic_names": [f"t{j}" for j in range(k)]})
    return cls()


def _docs(n=18, seed=0):
    rng = np.random.default_rng(seed)
    a = [f"alpha{i}" for i in range(6)]
    b = [f"beta{i}" for i in range(6)]
    docs = []
    for i in range(n):
        pool = a if i % 2 == 0 else b
        docs.append([pool[int(rng.integers(len(pool)))] for _ in range(8)])
    return docs


@pytest.fixture(scope="module")
def docs():
    return _docs()


@pytest.fixture(scope="module")
def lda(docs):
    model = tbci.LDA(num_topics=2, seed=1)
    model.fit(docs, iters=25)
    return model


@pytest.fixture(scope="module")
def stm(docs):
    n = len(docs)
    X = np.column_stack([np.ones(n), np.array([float(i % 2) for i in range(n)])])
    model = tbci.STM(num_topics=2, seed=1)
    model.fit(docs, prevalence=X, iters=8)
    return model


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_capabilities_across_13_models(name):
    cap = viz.capabilities(_stub(name))
    assert cap.name == name
    assert cap.prob_simplex_words is True
    assert cap.soft_theta is True
    assert cap.content_covariate is (name in CONTENT_MODELS)
    assert cap.theta_posterior == ("none" if name in NO_POSTERIOR else "posterior")
    assert cap.word_modes == ["prob", "frex", "lift", "score", "relevance"]
    assert cap.word_weight_label == "P(w | topic)"


def test_effect_plot_without_posterior_omits_intervals_and_renders():
    model = _stub("TopicsOverTime", d=12)
    X = np.column_stack([np.ones(12), np.array([float(i % 2) for i in range(12)])])
    panel = viz.EffectPlot(model, X=X, feature_names=["intercept", "grp"])
    frame = panel.to_frame()
    assert "ci_low" not in frame.columns
    assert "ci_high" not in frame.columns
    assert "coef" in frame.columns
    assert panel.has_ci is False

    plt = pytest.importorskip("matplotlib.pyplot")
    fig = panel.to_png(None)
    assert fig is not None
    plt.close(fig)


def test_core_panels_to_frame_smoke(lda, docs):
    groups = np.array(["a", "b"] * (len(docs) // 2))
    times = np.array([0, 1, 2] * (len(docs) // 3))

    frontier = viz.CoherenceFrontier(lda, docs).to_frame()
    for col in ("topic", "label", "coherence", "exclusivity", "prevalence"):
        assert col in frontier.columns
    assert len(frontier) == 2

    frontier_none = viz.CoherenceFrontier(lda).to_frame()
    assert len(frontier_none) == 2

    terms = viz.TermBarchart(lda, topic=0).to_frame()
    for col in ("topic", "rank", "word", "weight", "corpus_weight"):
        assert col in terms.columns
    assert len(terms) >= 1

    frex_terms = viz.TermBarchart(lda, topic=0, mode="frex", n=5).to_frame()
    assert len(frex_terms) == 5

    health = viz.TopicHealth(lda).to_frame()
    for col in ("topic", "label", "mass_frac", "flag"):
        assert col in health.columns
    assert len(health) == 2

    heat = viz.PrevalenceHeatmap(lda, groups).to_frame()
    for col in ("group", "n", "topic", "prevalence"):
        assert col in heat.columns
    assert len(heat) == 2 * 2

    ot = viz.TopicsOverTime(lda, times).to_frame()
    for col in ("time", "topic", "prevalence"):
        assert col in ot.columns
    assert len(ot) == 3 * 2

    corr = viz.TopicCorrelation(lda).to_frame()
    assert corr.shape == (2, 2)

    doc_map = viz.DocumentMap(lda).to_frame()
    for col in ("doc", "x", "y", "dominant_topic", "sampled"):
        assert col in doc_map.columns
    assert len(doc_map) == len(docs)


def test_document_map_embedding_contract(lda, docs):
    d = len(docs)
    emb = np.arange(d * 2, dtype=np.float64).reshape(d, 2) * 0.1
    panel = viz.DocumentMap(lda, doc_embeddings=emb)
    frame = panel.to_frame()
    np.testing.assert_allclose(frame["x"].to_numpy(), emb[:, 0])
    np.testing.assert_allclose(frame["y"].to_numpy(), emb[:, 1])
    assert frame["x"].shape[0] == d

    high = np.arange(d * 6, dtype=np.float64).reshape(d, 6) * 0.1
    projected = viz.document_map(lda, high, method="pca")
    assert projected.to_frame().shape == (d, 5)
    assert projected.var_explained is not None and 0.0 < projected.var_explained <= 1.0

    custom = viz.DocumentMap(lda, high, projection=lambda x: x[:, [4, 1]])
    np.testing.assert_allclose(custom.to_frame()["x"].to_numpy(), high[:, 4])
    np.testing.assert_allclose(custom.to_frame()["y"].to_numpy(), high[:, 1])

    with pytest.raises(ValueError):
        viz.DocumentMap(lda, high, method="unknown-projection")


def test_restored_crossval_viz_names_are_present():
    for name in ("SearchK", "search_k", "CrossValidationPlot", "plot_cv"):
        assert name in viz.__all__
        assert hasattr(viz, name)
    rows = [
        {"k": 2, "coherence": -12.0, "exclusivity": 5.0, "perplexity": 100.0},
        {"k": 4, "coherence": -10.0, "exclusivity": 6.0, "perplexity": 95.0},
    ]
    frame = viz.search_k(rows).to_frame()
    assert list(frame["k"]) == [2, 4]


def test_dashboard_assembles_for_lda_and_stm(lda, stm):
    for model in (lda, stm):
        dash = viz.Dashboard(model)
        assert isinstance(dash, viz.Dashboard)
        assert isinstance(dash.to_frame(), dict)
        for name in ("similarity", "terms", "health", "correlation"):
            assert name in dash.panels
        assert dash.panels["similarity"].to_frame().shape == (2, 2)