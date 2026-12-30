"""Full-surface tests for every built-in topic model.

The catalog covers all 53 public model classes. For each model the tests check
its output contract, shared coherence/exclusivity/diversity metrics, topic table
access, common visualization panels, PNG rendering and seed reproducibility.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import tbci  # noqa: E402
import tbci.viz as viz  # noqa: E402
from tbci.shared.coherence import coherence, exclusivity, topic_diversity  # noqa: E402
from tbci.shared.inspect import topic_table  # noqa: E402
from tbci.viz import adapters  # noqa: E402

import _all_models as am  # noqa: E402


@pytest.fixture(scope="module")
def fixture_and_models():
    fx = am.make_fixture()
    models = {name: am.fit_model(name, fx) for name in am.MODEL_NAMES}
    return fx, models


def _top_words(model, phi):
    if isinstance(model, tbci.DTM):
        return [
            list(model.top_words(k, model.num_times - 1, 4))
            for k in range(phi.shape[0])
        ]
    value = getattr(model, "top_words", None)
    if callable(value):
        return [list(x) for x in value(4)]
    return [list(x) for x in value]


def test_catalog_has_53_unique_models():
    assert len(am.MODEL_NAMES) == 53
    assert len(set(am.MODEL_NAMES)) == 53


@pytest.mark.parametrize("name", am.MODEL_NAMES)
def test_output_contract_metrics_and_topic_table(name, fixture_and_models):
    fx, models = fixture_and_models
    model = models[name]
    phi = adapters.topic_word(model)
    theta = adapters.doc_topic(model)
    vocab = adapters.vocabulary(model)
    cap = viz.capabilities(model)
    assert phi.ndim == 2 and phi.shape[0] >= 1 and phi.shape[1] == len(vocab)
    assert theta.ndim == 2 and theta.shape[0] == len(fx["docs"]) and theta.shape[1] >= 1
    assert np.isfinite(phi).all() and np.isfinite(theta).all()
    assert (phi >= -1e-8).all() and (theta >= -1e-8).all()
    if cap.word_simplex:
        assert np.allclose(phi.sum(axis=1), 1.0, atol=1e-5)
    if cap.soft_theta:
        assert np.allclose(theta.sum(axis=1), 1.0, atol=1e-5)

    tops = _top_words(model, phi)
    assert len(tops) == phi.shape[0]
    assert all(len(t) > 0 for t in tops)

    corpus_docs = fx["docs_x"] if name == "InfoCTM" else fx["docs"]
    coh = np.asarray(
        coherence(model, corpus_docs, coherence_type="u_mass", n=4), dtype=float
    )
    assert coh.shape[0] == phi.shape[0] and np.isfinite(coh).all()
    excl = np.asarray(exclusivity(model, n=4), dtype=float)
    assert excl.shape[0] == phi.shape[0] and np.isfinite(excl).all()
    div = float(topic_diversity(tops, topn=4))
    assert np.isfinite(div)

    table = topic_table(model, n=4)
    assert table is not None and len(table) > 0


def test_transform_downstream_for_every_supporting_model(fixture_and_models):
    fx, models = fixture_and_models
    for name in am.MODEL_NAMES:
        model = models[name]
        fn = getattr(model, "transform", None)
        if not callable(fn):
            continue
        subset = fx["docs"][:4]
        if name == "Scholar":
            mapped = fn(subset, covariates=fx["X"][:4])
        elif name == "PolylingualLDA":
            mapped = fn([subset, subset])
        elif name in ("FASTopic", "CombinedTM", "ZeroShotTM", "Top2Vec"):
            mapped = fn(subset, fx["D"][:4])
        else:
            mapped = fn(subset)
        arr = np.asarray(mapped, dtype=float)
        assert arr.ndim >= 2 and arr.shape[0] == 4, name
        assert np.isfinite(arr).all(), name


@pytest.mark.parametrize("name", am.MODEL_NAMES)
def test_visualization_panels_cover_every_model(name, fixture_and_models):
    fx, models = fixture_and_models
    model = models[name]
    panels = [
        viz.TermBarchart(model, topic=0, n=4),
        viz.TopicSimilarity(model),
        viz.TopicHealth(model),
        viz.WordCloud(model, topic=0, n=12),
        viz.TopicDocumentHistogram(model),
        viz.TopicBubble(model),
        viz.CoherenceFrontier(model, fx["docs"], n=4),
    ]
    cap = viz.capabilities(model)
    if cap.soft_theta and getattr(model, "num_topics", 1) > 1:
        panels.append(viz.TopicCorrelation(model, method="clr"))
    for panel in panels:
        frame = panel.to_frame()
        assert frame is not None and len(frame) > 0


@pytest.mark.parametrize("name", am.MODEL_NAMES)
def test_term_barchart_png_renders_for_every_model(name, fixture_and_models, tmp_path):
    _, models = fixture_and_models
    out = tmp_path / f"{name}.png"
    figure = viz.TermBarchart(models[name], topic=0, n=4).to_png(out)
    try:
        assert out.exists() and out.stat().st_size > 1000
    finally:
        import matplotlib.pyplot as plt
        plt.close(figure)


def test_special_model_visualizations(fixture_and_models):
    fx, models = fixture_and_models
    for name in ("DTM", "CFDTM"):
        frame = viz.DynamicTermEvolution(models[name]).to_frame()
        assert len(frame) > 0
    for name in ("PolylingualLDA", "InfoCTM"):
        frame = viz.CrossLingualTermComparison(models[name]).to_frame()
        assert len(frame) > 0
    frame = viz.HierarchicalTopicMatrix(models["PA"]).to_frame()
    assert len(frame) > 0
    for name in ("LabeledLDA", "GSDMM", "TopicGPT"):
        hist = viz.TopicDocumentHistogram(models[name]).to_frame()
        assert int(hist["documents"].sum()) == len(fx["docs"])


def test_special_model_visualizations_render_png(fixture_and_models, tmp_path):
    import matplotlib.pyplot as plt

    fx, models = fixture_and_models
    panels = [
        ("cross_lingual", viz.CrossLingualTermComparison(models["PolylingualLDA"])),
        ("hierarchical", viz.HierarchicalTopicMatrix(models["PA"])),
        ("dynamic", viz.DynamicTermEvolution(models["CFDTM"])),
    ]
    for label, panel in panels:
        out = tmp_path / f"{label}.png"
        figure = panel.to_png(out)
        try:
            assert out.exists() and out.stat().st_size > 1000
        finally:
            plt.close(figure)


def test_capability_flags_for_special_models(fixture_and_models):
    _, models = fixture_and_models
    for name in ("BERTopic", "Top2Vec", "TopicGPT"):
        cap = viz.capabilities(models[name])
        assert cap.word_simplex is False
    assert viz.capabilities(models["GSDMM"]).soft_theta is False
    assert viz.capabilities(models["TopicGPT"]).soft_theta is True


def test_fit_is_seed_reproducible_for_every_model(fixture_and_models):
    fx, models = fixture_and_models
    for name in am.MODEL_NAMES:
        again = am.fit_model(name, fx)
        first, second = models[name], again
        d_phi = np.max(
            np.abs(adapters.topic_word(first) - adapters.topic_word(second))
        )
        d_theta = np.max(
            np.abs(adapters.doc_topic(first) - adapters.doc_topic(second))
        )
        assert max(float(d_phi), float(d_theta)) <= 1e-6, name