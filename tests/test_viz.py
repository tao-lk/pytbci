"""Visualization contracts on the 13-model scope."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import tbci
import tbci.viz as viz
from tbci.viz import theme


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


def test_palette_registry_switch_and_categorical_order():
    original = viz.get_palette()
    assert viz.available_palettes() == [
        "dawn", "autumn", "ggstyle", "ocean", "colorblind",
    ]
    try:
        for name in viz.available_palettes():
            assert viz.set_palette(name) == name
            assert viz.get_palette() == name
        viz.set_palette("ocean")
        # Saturated teal comes first; the pale mint tint is a later topic color.
        assert theme.topic_colors(3)[0] == "#53999d"
        assert theme.topic_colors(3)[2] == "#bfdfd2"
        viz.set_palette("colorblind")
        assert theme.topic_colors(3) == ["#0072b2", "#d55e00", "#009e73"]
        with pytest.raises(ValueError):
            viz.set_palette("not-a-palette")
    finally:
        viz.set_palette(original)


def test_existing_panel_honours_runtime_palette(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    panel = viz.TermBarchart(lda, topic=0, n=4)
    original = viz.get_palette()
    try:
        for name in viz.available_palettes():
            viz.set_palette(name)
            fig = panel.to_png(None)
            assert fig is not None
            plt.close(fig)
    finally:
        viz.set_palette(original)


def test_document_inspector_renders_cjk_tokens_without_missing_glyphs(lda, docs):
    plt = pytest.importorskip("matplotlib.pyplot")
    cjk_docs = [[f"词{token}" for token in doc] for doc in docs]
    panel = viz.DocumentInspector(lda, cjk_docs, doc=0)
    frame = panel.to_frame()
    assert list(frame.columns) == [
        "pos", "word", "in_vocab", "dominant_topic", "p_topic",
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig = panel.to_png(None)
        plt.close(fig)
    assert not [w for w in caught if "Glyph" in str(w.message)]


def test_predicted_prevalence_and_permutation_panels_render(lda, docs):
    plt = pytest.importorskip("matplotlib.pyplot")
    grp = np.array([float(i % 2) for i in range(len(docs))])
    results = tbci.shared.predicted_prevalence(
        lda, X=grp.reshape(-1, 1), feature_names=["grp"],
        contrast={"grp": [0.0, 1.0]}, nsims=2, n_sim=30, seed=0,
    )
    prevalence_panel = viz.predicted_prevalence_plot(lda, results=results)
    assert not prevalence_panel.to_frame().empty
    fig = prevalence_panel.to_png(None)
    plt.close(fig)

    perm = tbci.shared.permutation_test(
        lda, docs, grp.astype(int), n_perm=2, topn=4, seed=0, iters=5,
    )
    perm_panel = viz.PermutationTestPlot(perm, covariate_name="grp")
    assert not perm_panel.to_frame().empty
    fig = perm_panel.to_png(None)
    plt.close(fig)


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


def test_document_map_umap_backend_compatibility(lda, docs, monkeypatch):
    import sys
    import types

    d = len(docs)
    emb = np.arange(d * 4, dtype=np.float64).reshape(d, 4) * 0.1

    for has_compat in (True, False):
        calls = []

        if has_compat:
            class FakeUMAP:
                def __init__(self, n_components=2, n_neighbors=15,
                             random_state=None, compatibility_layout=None):
                    calls.append({
                        "n_components": n_components,
                        "n_neighbors": n_neighbors,
                        "random_state": random_state,
                        "compatibility_layout": compatibility_layout,
                    })

                def fit_transform(self, coords):
                    return coords[:, :2]
        else:
            class FakeUMAP:
                def __init__(self, n_components=2, n_neighbors=15,
                             random_state=None):
                    calls.append({
                        "n_components": n_components,
                        "n_neighbors": n_neighbors,
                        "random_state": random_state,
                    })

                def fit_transform(self, coords):
                    return coords[:, :2]

        monkeypatch.setitem(
            sys.modules, "umap", types.SimpleNamespace(UMAP=FakeUMAP)
        )
        panel = viz.DocumentMap(
            lda, doc_embeddings=emb, method="umap", n_neighbors=8, seed=3
        )
        assert panel.to_frame().shape[0] == d
        assert calls[0]["n_components"] == 2
        assert calls[0]["n_neighbors"] == 8
        assert calls[0]["random_state"] == 3
        if has_compat:
            assert calls[0]["compatibility_layout"] is True
        else:
            assert "compatibility_layout" not in calls[0]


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


def test_supervised_crossval_calibration_legend_stays_outside_axes():
    from tbci.validation import CrossValResult

    plt = pytest.importorskip("matplotlib.pyplot")

    class _Folds:
        strategy = "kfold"

    result = CrossValResult(
        per_fold=[
            {"rmse": 1.1, "r2": 0.2},
            {"rmse": 1.3, "r2": -0.1},
            {"rmse": 1.2, "r2": 0.05},
        ],
        aggregate={"calibration_slope": 0.9, "calibration_intercept": 0.2},
        folds=_Folds(),
        kind="supervised",
        calibration_table={
            "mean_pred": [1.0, 1.5, 2.0, 2.4],
            "mean_obs": [1.1, 1.7, 2.1, 2.3],
            "n": [4.0, 8.0, 6.0, 3.0],
        },
    )
    fig = viz.CrossValidationPlot(result).to_png(None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    axes_box = ax.get_window_extent(renderer)
    legend_box = ax.get_legend().get_window_extent(renderer)
    assert legend_box.y1 <= axes_box.y0
    stats = [text for text in ax.texts if "slope" in text.get_text()]
    assert stats
    assert stats[0].get_bbox_patch() is None
    plt.close(fig)


def test_dashboard_assembles_for_lda_and_stm(lda, stm):
    for model in (lda, stm):
        dash = viz.Dashboard(model)
        assert isinstance(dash, viz.Dashboard)
        assert isinstance(dash.to_frame(), dict)
        for name in ("similarity", "terms", "health", "correlation"):
            assert name in dash.panels
        assert dash.panels["similarity"].to_frame().shape == (2, 2)


def test_dashboard_html_is_academic_and_single_language(lda, tmp_path):
    original_lang = viz.get_language()
    original_palette = viz.get_palette()
    try:
        viz.set_palette("dawn")
        viz.set_language("zh")
        path = tmp_path / "dashboard_zh.html"
        viz.Dashboard(lda).to_html(str(path))
        text = path.read_text(encoding="utf-8")
        assert "<html lang='zh-CN'>" in text
        assert "主题模型诊断图版" in text
        assert "晨海朝曦" in text
        for banned in ("TBCI", "诊断报告", "设计系统配色", "kpi-grid",
                       "hero", "palette-panel", "class='card", "Leading words",
                       "Topic 0", "P(w | topic)"):
            assert banned not in text
        assert "id='lightbox'" in text
        assert "querySelectorAll('.fig img')" in text

        viz.set_language("en")
        path_en = tmp_path / "dashboard_en.html"
        viz.Dashboard(lda).to_html(str(path_en))
        text_en = path_en.read_text(encoding="utf-8")
        assert "<html lang='en'>" in text_en
        assert "topic model diagnostic plate" in text_en
        assert "Morning Sea" in text_en
        for banned in ("主题模型", "图1", "晨海朝曦", "设计系统配色", "kpi-grid"):
            assert banned not in text_en
    finally:
        viz.set_language(original_lang)
        viz.set_palette(original_palette)


def test_language_registry_validates_and_restores():
    original = viz.get_language()
    try:
        assert viz.available_languages() == ["en", "zh"]
        assert viz.set_language("zh-cn") == "zh"
        assert viz.get_language() == "zh"
        assert theme.tr("English", "中文") == "中文"
        assert viz.set_language("en") == "en"
        assert theme.tr("English", "中文") == "English"
        with pytest.raises(ValueError):
            viz.set_language("fr")
    finally:
        viz.set_language(original)


def test_causal_panels_render_and_localize():
    import matplotlib
    from matplotlib.text import Text

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tbci.empirical as emp

    rng = np.random.default_rng(11)
    n = 90
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x = np.column_stack([x1, x2])
    treatment = (rng.uniform(size=n) < 0.5).astype(float)
    y = 0.6 * x1 + 1.5 * treatment + rng.normal(scale=0.6, size=n)
    ols = emp.OLS(y, x, add_constant=True, columns=["x1", "x2"]).fit(cov_type="robust")
    original_lang = viz.get_language()
    try:
        viz.set_language("zh")
        fig = viz.coef_plot(ols).to_png()
        texts = [t.get_text() for t in fig.findobj(Text)]
        assert "系数估计" in texts
        assert viz.coef_plot(ols).to_frame().shape[0] == 2
        plt.close(fig)

        propensity = emp.propensity_score(x, treatment, columns=["x1", "x2"])
        panel = viz.propensity_overlap_plot(propensity, treatment)
        frame = panel.to_frame()
        assert list(frame.columns) == ["propensity", "treatment"]
        fig = panel.to_png()
        texts = [t.get_text() for t in fig.findobj(Text)]
        assert "倾向得分重叠" in texts
        plt.close(fig)

        match = emp.nearest_neighbor_match(
            y, treatment, propensity.scores, covariates=x, columns=["x1", "x2"],
        )
        before = emp.standardized_mean_differences(x, treatment, columns=["x1", "x2"])
        balance = viz.balance_plot(match, before=before, names=["x1", "x2"])
        assert balance.to_frame().shape[0] == 2
        fig = balance.to_png()
        texts = [t.get_text() for t in fig.findobj(Text)]
        assert "协变量平衡" in texts
        plt.close(fig)

        learner = emp.DRLearner(
            model_propensity="logistic", model_regression="linear",
            model_final="linear", n_folds=3, random_state=3,
        ).fit(y, treatment, x)
        cate = viz.cate_plot(learner, X=x, covariate=x1, covariate_name="x1")
        assert cate.to_frame().shape[0] == n
        fig = cate.to_png()
        plt.close(fig)
    finally:
        viz.set_language(original_lang)


def test_common_distribution_panels_cover_all_models(lda, docs):
    plt = pytest.importorskip("matplotlib.pyplot")
    cloud = viz.word_cloud(lda, topic=0, n=20)
    cloud_frame = cloud.to_frame()
    assert list(cloud_frame.columns) == ["term", "prob", "x", "y", "fontsize"]
    assert not cloud_frame.empty

    hist = viz.word_probability_histogram(lda, topic=0, n=20)
    hist_frame = hist.to_frame()
    assert list(hist_frame.columns) == ["term", "prob", "rank", "cum_share"]
    assert hist_frame["rank"].is_monotonic_increasing

    bubble = viz.topic_bubble(lda)
    bubble_frame = bubble.to_frame()
    assert list(bubble_frame.columns) == [
        "topic", "topic_name", "prevalence", "exclusivity", "dominant_docs",
    ]
    assert len(bubble_frame) == 2

    counts = viz.topic_document_histogram(lda)
    count_frame = counts.to_frame()
    assert list(count_frame.columns) == ["topic", "topic_name", "documents", "share"]
    assert int(count_frame["documents"].sum()) == len(docs)
    assert float(count_frame["share"].sum()) == pytest.approx(1.0)

    for panel in (cloud, hist, bubble, counts):
        fig = panel.to_png(None)
        assert fig is not None
        plt.close(fig)


def test_stm_model_views_and_unsupported_content_variation(lda, stm, docs):
    plt = pytest.importorskip("matplotlib.pyplot")
    heat = viz.effect_heatmap(stm)
    assert list(heat.to_frame().columns) == ["row", "column", "value"]
    assert not heat.to_frame().empty
    fig = heat.to_png(None)
    plt.close(fig)

    n = len(docs)
    X = np.column_stack([np.ones(n), np.array([float(i % 2) for i in range(n)])])
    groups = np.array(["g0" if i % 2 == 0 else "g1" for i in range(n)])
    content_model = tbci.STM(num_topics=2, seed=1)
    content_model.fit(docs, prevalence=X, content=groups, iters=8)
    variation = viz.content_variation(content_model, topic=0, n=4)
    frame = variation.to_frame()
    assert list(frame.columns) == ["term", "group", "prob"]
    assert not frame.empty
    fig = variation.to_png(None)
    plt.close(fig)

    with pytest.raises(RuntimeError):
        viz.content_variation(lda, topic=0)


def test_dynamic_and_metadata_panels_with_public_attributes():
    plt = pytest.importorskip("matplotlib.pyplot")

    class DTM:
        num_topics = 2
        num_times = 4
        topic_names = ["t0", "t1"]
        vocabulary = ["a", "b", "c", "d", "e"]
        doc_topic = _theta(8, 2)
        beta_over_time = np.linspace(0.05, 0.45, 4 * 2 * 5).reshape(4, 2, 5)

    evolution = viz.dynamic_term_evolution(DTM(), topic=0, n=3).to_frame()
    assert list(evolution.columns) == ["term", "time", "prob"]
    assert set(evolution["time"]) == {0, 1, 2, 3}

    class TopicsOverTime:
        num_topics = 3
        topic_names = ["t0", "t1", "t2"]
        topic_time = np.array([[2.0, 4.0], [1.5, 2.5], [3.0, 3.0]])
        time_range = (0.0, 1.0)

    density = viz.topic_time_density(TopicsOverTime(), topics=[2], points=30)
    density_frame = density.to_frame()
    assert list(density_frame.columns) == ["topic", "time_norm", "time", "density"]
    assert set(density_frame["topic"]) == {2}
    fig = density.to_png(None)
    plt.close(fig)

    class GDMR:
        num_topics = 2
        topic_names = ["t0", "t1"]
        metadata_range = [(0.0, 1.0), (0.0, 2.0)]
        metadata_names = ["m0", "m1"]

        def tdf_linspace(self, lo, hi, n):
            grid = np.linspace(lo, hi, n)
            return np.column_stack([grid, 1.0 - grid])

        def tdf(self, pts):
            return np.column_stack([pts[:, 1] / 2.0, 1.0 - pts[:, 1] / 2.0])

    response = viz.gdmr_response(GDMR(), covariate=1, points=25)
    response_frame = response.to_frame()
    assert list(response_frame.columns) == ["m1", "topic", "prevalence"]
    assert len(response_frame) == 25 * 2

    class DynamicKeyATM:
        time_prevalence = np.array([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]])
        time_labels = ["s0", "s1", "s2"]

    dynamic = viz.dynamic_prevalence(DynamicKeyATM()).to_frame()
    assert list(dynamic.columns) == ["time", "topic", "prevalence"]
    assert len(dynamic) == 6


def test_effect_dispatch_across_remaining_models():
    class DMR:
        num_topics = 2
        topic_names = ["t0", "t1"]
        feature_effects = np.array([[0.4, -0.2, 0.1], [-0.3, 0.5, 0.2]])
        feature_names = ["intercept", "x1", "x2"]

    class KeyATM(DMR):
        pass

    class Scholar:
        num_topics = 2
        topic_names = ["t0", "t1"]
        covariate_effects = np.array([[0.2, -0.1], [0.5, 0.3]])
        covariate_names = ["c1", "c2"]

    class SupervisedLDA:
        num_topics = 2
        topic_names = ["t0", "t1"]
        coefficients = np.array([0.3, -0.4])
        coefficient_se = np.array([0.05, 0.08])

    class STS:
        num_topics = 2
        topic_names = ["t0", "t1"]
        feature_names = ["intercept", "x1"]
        prevalence_effects = np.array([[0.2, -0.1], [0.4, 0.3]])
        sentiment_effects = np.array([[0.1, 0.2], [-0.2, 0.4]])
        sentiment = _theta(10, 2)
        vocabulary = ["a", "b", "c", "d", "e"]

        def topic_word_at(self, level):
            base = np.array([[0.4, 0.3, 0.15, 0.1, 0.05], [0.2, 0.2, 0.2, 0.2, 0.2]])
            scale = float(level)
            out = base.copy()
            out[:, 0] += 0.1 * scale
            return out

    assert not viz.effect_heatmap(DMR()).to_frame().empty
    assert not viz.effect_heatmap(KeyATM()).to_frame().empty
    assert not viz.effect_heatmap(Scholar()).to_frame().empty
    bar = viz.effect_heatmap(SupervisedLDA())
    assert isinstance(bar, viz.CoefficientBar)
    assert not bar.to_frame().empty
    assert not viz.effect_heatmap(STS(), kind="prevalence").to_frame().empty
    assert not viz.effect_heatmap(STS(), kind="sentiment").to_frame().empty
    wording = viz.sentiment_wording(STS(), topic=0, n=4)
    assert list(wording.to_frame().columns) == ["sentiment_level", "term", "prob"]
    assert not wording.to_frame().empty


def test_panel_titles_are_centered_and_large(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = viz.term_barchart(lda, topic=0, n=5).to_png(None)
    ax = fig.axes[0]
    assert ax.title.get_fontsize() >= 14.5
    assert abs(float(ax.title.get_position()[0]) - 0.5) < 1e-6
    assert ax.title.get_fontweight() >= 600
    plt.close(fig)


def test_every_subplot_heading_is_centered():
    import ast
    from pathlib import Path

    root = Path(viz.__file__).parent
    offenders = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr != "set_title":
                continue
            for keyword in node.keywords:
                if (
                    keyword.arg == "loc"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value == "left"
                ):
                    offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders

    plt = pytest.importorskip("matplotlib.pyplot")
    rows = [
        {"k": 2, "coherence": -12.0, "exclusivity": 5.0, "perplexity": 100.0},
        {"k": 4, "coherence": -10.0, "exclusivity": 6.0, "perplexity": 95.0},
    ]
    fig = viz.search_k(rows).to_png(None)
    titled = [ax for ax in fig.axes if ax.get_title()]
    assert titled
    assert all(abs(float(ax.title.get_position()[0]) - 0.5) < 1e-6 for ax in titled)
    plt.close(fig)


def test_auto_legend_anchors_inside_axes_away_from_lines():
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = plt.subplots(figsize=(5.0, 3.4), layout="constrained")
    x = np.linspace(0.0, 1.0, 40)
    ax.plot(x, 0.75 * x + 0.1, label="treated")
    ax.plot(x, 0.75 * x + 0.2, label="control")
    legend = theme.auto_legend(ax, frameon=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    legend_box = legend.get_window_extent(renderer)
    assert axes_box.x0 - 1.0 <= legend_box.x0
    assert legend_box.x1 <= axes_box.x1 + 1.0
    assert axes_box.y0 - 1.0 <= legend_box.y0
    assert legend_box.y1 <= axes_box.y1 + 1.0
    plt.close(fig)


def test_title_and_subtitle_keep_vertical_separation():
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = plt.figure(figsize=(6.4, 4.2), layout="constrained")
    ax = fig.add_subplot(111)
    theme.left_title(ax, "Panel title", "Panel subtitle")
    theme.figure_title(fig, "Figure title", "Figure subtitle")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_title = ax.title.get_window_extent(renderer)
    axes_subtitle = next(t for t in ax.texts if t.get_text() == "Panel subtitle")
    sub_box = axes_subtitle.get_window_extent(renderer)
    assert axes_title.y0 - sub_box.y1 >= 4.0
    figure_title = fig._suptitle.get_window_extent(renderer)
    figure_subtitle = next(t for t in fig.texts if t.get_text() == "Figure subtitle")
    fig_sub_box = figure_subtitle.get_window_extent(renderer)
    assert figure_title.y0 - fig_sub_box.y1 >= 4.0
    plt.close(fig)


def test_word_cloud_uses_canvas_and_keeps_terms_separated(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    panel = viz.WordCloud(lda, topic=0, n=min(24, len(lda.vocabulary)))
    fig = panel.to_png(None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    axes_box = ax.get_window_extent(renderer)
    terms = set(panel.to_frame()["term"])
    boxes = [
        text.get_window_extent(renderer)
        for text in ax.texts if text.get_text() in terms
    ]
    assert boxes
    for i, first in enumerate(boxes):
        for second in boxes[i + 1:]:
            assert not first.overlaps(second)
    left = min(box.x0 for box in boxes)
    right = max(box.x1 for box in boxes)
    bottom = min(box.y0 for box in boxes)
    top = max(box.y1 for box in boxes)
    assert (right - left) / axes_box.width >= 0.62
    assert (top - bottom) / axes_box.height >= 0.55
    plt.close(fig)


def test_word_probability_histogram_reserves_median_headroom(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    panel = viz.WordProbabilityHistogram(lda, topic=0, n=min(40, len(lda.vocabulary)))
    fig = panel.to_png(None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    heights = [patch.get_height() for patch in ax.patches if patch.get_height() > 0]
    assert heights
    assert ax.get_ylim()[1] >= max(heights) * 1.15
    median_text = next(
        text for text in ax.texts
        if text.get_text().startswith(("中位数", "median"))
    )
    median_box = median_text.get_window_extent(renderer)
    above_bars = ax.transData.transform((0.0, max(heights)))[1]
    assert median_box.y0 >= above_bars
    plt.close(fig)


def test_document_inspector_tokens_and_neighbors_stay_in_their_panels(lda, docs):
    plt = pytest.importorskip("matplotlib.pyplot")
    long_docs = [list(doc) * 6 for doc in docs]
    panel = viz.DocumentInspector(lda, long_docs, doc=0)
    fig = panel.to_png(None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert fig.get_size_inches()[1] > 7.0
    theta_ax, text_ax, neigh_ax = fig.axes
    assert theta_ax.get_position().y0 > text_ax.get_position().y0 > neigh_ax.get_position().y0
    text_box = text_ax.get_window_extent(renderer)
    term_texts = [
        text for text in text_ax.texts
        if text.get_text() in set(token for token, _topic, _prob in panel._tokens)
    ]
    assert len(term_texts) == len(panel._tokens)
    token_boxes = [text.get_window_extent(renderer) for text in term_texts]
    for box in token_boxes:
        assert box.x0 >= text_box.x0 - 1.0
        assert box.x1 <= text_box.x1 + 1.0
        assert box.y0 >= text_box.y0 - 1.0
        assert box.y1 <= text_box.y1 + 1.0
    for i, first in enumerate(token_boxes):
        for second in token_boxes[i + 1:]:
            assert not first.overlaps(second)
    neigh_box = neigh_ax.get_window_extent(renderer)
    for text in neigh_ax.texts:
        box = text.get_window_extent(renderer)
        if box.y0 <= neigh_box.y1:
            assert box.x1 <= neigh_box.x1 + 1.0
    plt.close(fig)

def test_style_custom_title_subtitle_caption_and_font(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    panel = viz.TermBarchart(
        lda, topic=0, n=4, title="自定义标题", subtitle="自定义副标题",
        caption="自定义图注", font="SimSun",
    )
    fig = panel.to_png(None)
    fig.canvas.draw()
    from matplotlib.text import Text
    texts = {t.get_text(): t for t in fig.findobj(Text) if t.get_text()}
    assert "自定义标题" in texts
    assert "自定义副标题" in texts
    assert "自定义图注" in texts
    for key in ("自定义标题", "自定义副标题", "自定义图注"):
        assert "SimSun" in texts[key].get_fontfamily()
    plt.close(fig)


def test_title_none_reclaims_header_height_and_hides_default_caption(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    from tbci.viz.captions import caption_for
    default_panel = viz.TermBarchart(lda, topic=0, n=4)
    hidden_panel = viz.TermBarchart(lda, topic=0, n=4, title=None, subtitle=None)
    fig_default = default_panel.to_png(None)
    fig_hidden = hidden_panel.to_png(None)
    fig_default.canvas.draw()
    fig_hidden.canvas.draw()
    height_default = fig_default.axes[0].get_position().height
    height_hidden = fig_hidden.axes[0].get_position().height
    assert height_hidden > height_default + 0.04
    default_caption = caption_for(default_panel)
    hidden_texts = [t.get_text() for t in fig_hidden.texts]
    assert default_caption not in hidden_texts
    assert not any(str(t).strip() for t in hidden_texts)
    plt.close(fig_default)
    plt.close(fig_hidden)


def test_caption_none_removes_note_and_custom_caption_survives_hidden_title(lda):
    plt = pytest.importorskip("matplotlib.pyplot")
    from tbci.viz.captions import caption_for
    base = viz.TermBarchart(lda, topic=0, n=4)
    plain = viz.TermBarchart(lda, topic=0, n=4, caption=None)
    explicit = viz.TermBarchart(lda, topic=0, n=4, title=None, caption="保留的图注")
    fig_plain = plain.to_png(None)
    fig_explicit = explicit.to_png(None)
    assert caption_for(base) not in [t.get_text() for t in fig_plain.texts]
    assert "保留的图注" in [t.get_text() for t in fig_explicit.texts]
    plt.close(fig_plain)
    plt.close(fig_explicit)


def test_plotly_document_map_style_override_and_hidden_header(lda):
    panel = viz.DocumentMap(
        lda, method="pca", title="地图标题", subtitle="地图副标题",
        caption="地图图注", font="SimSun",
    )
    fig = panel.to_html()
    assert fig.layout.title.text is not None
    assert "地图标题" in fig.layout.title.text
    assert "地图副标题" in fig.layout.title.text
    assert any("地图图注" in (a.text or "") for a in fig.layout.annotations)
    assert "SimSun" in fig.layout.font.family

    hidden = viz.DocumentMap(lda, method="pca", title=None, subtitle=None, caption=None)
    fig_hidden = hidden.to_html()
    assert not (fig_hidden.layout.title.text or "").strip()
    assert not any("图注" in (a.text or "") for a in fig_hidden.layout.annotations)
    assert fig_hidden.layout.margin.t <= 34


def test_caption_wrap_keeps_english_words_intact():
    from tbci.viz import theme

    text = (
        "Mean topic share within each group; cell values follow the fitted "
        "proportions. Intervals correspond to the 95% level."
    )
    wrapped = theme._wrap_display_text(text, 34)
    for word in ("proportions.", "Intervals", "correspond", "level."):
        assert word in wrapped
    for line in wrapped.splitlines():
        assert not line.startswith("ns.")
        assert not line.endswith("proportio")
        assert not line.endswith("corre")


def test_plotly_long_title_subtitle_wrap_and_responsive_html(lda, tmp_path):
    subtitle = (
        "document embeddings · PCA · 68% of variance in two axes · "
        "showing 480 of 480 documents · each point is one document"
    )
    title = "Document coordinate map with an intentionally long academic title"
    panel = viz.DocumentMap(
        lda, method="pca", title=title, subtitle=subtitle, caption="Map caption",
    )
    fig = panel.to_html()
    text = fig.layout.title.text or ""
    subtitle_lines = theme.plotly_text_lines(subtitle, 420, 12)
    assert len(subtitle_lines) >= 2
    assert all(theme._plotly_text_width(line, 12) <= 420 for line in subtitle_lines)
    assert "<br>" in text
    assert fig.layout.width is None
    assert fig.layout.margin.t >= 112
    path = tmp_path / "map.html"
    panel.to_html(str(path))
    html = path.read_text(encoding="utf-8")
    assert "responsive" in html
    assert "width:980px" not in html


def test_palette_extension_has_perceptual_separation_at_sixteen_topics():
    original = viz.get_palette()
    try:
        for name in viz.available_palettes():
            viz.set_palette(name)
            colors = theme.topic_colors(16)
            assert len(colors) == 16
            assert len(set(colors)) == 16
            labs = [
                theme._srgb_to_lab(theme._hex_to_rgb01(color)) for color in colors
            ]
            distances = [
                theme._lab_distance(labs[i], labs[j])
                for i in range(len(labs)) for j in range(i + 1, len(labs))
            ]
            assert min(distances) >= 10.0
    finally:
        viz.set_palette(original)


def test_dashboard_style_overrides_and_no_duplicate_html_caption(lda, tmp_path):
    original_lang = viz.get_language()
    try:
        viz.set_language("zh")
        path = tmp_path / "styled.html"
        dash = viz.Dashboard(
            lda, font="SimSun", title="自定义图版", subtitle="自定义图版副标题",
            caption="自定义图版图注",
        )
        dash.to_html(str(path))
        text = path.read_text(encoding="utf-8")
        assert "自定义图版" in text
        assert "自定义图版副标题" in text
        assert "自定义图版图注" in text
        assert "SimSun" in text
        assert text.count("自定义图版图注") == 1

        hidden_path = tmp_path / "hidden.html"
        viz.Dashboard(lda, title=None, subtitle=None, caption=None).to_html(str(hidden_path))
        hidden_text = hidden_path.read_text(encoding="utf-8")
        assert "topic model diagnostic plate" not in hidden_text
        assert "主题模型诊断图版" not in hidden_text
        assert "<header class='running-head'" not in hidden_text
        assert "class='footer'" not in hidden_text
    finally:
        viz.set_language(original_lang)


def test_journal_specs_and_export_contract(lda, tmp_path):
    assert "nature" in viz.available_journals()
    assert "general" in viz.available_journals()
    spec = viz.journal_spec("nature")
    assert spec["single_in"] == 3.5
    assert spec["double_in"] == 7.2
    assert spec["min_font_pt"] == 5.0
    with pytest.raises(ValueError):
        viz.journal_spec("unknown-journal")

    panel = viz.TermBarchart(lda, topic=0, n=4)
    result = panel.export(
        str(tmp_path / "term"), formats=("pdf", "svg", "png"),
        journal="general", column="double", grayscale_preview=True,
    )
    assert result.passed
    assert len(result.paths) == 4
    for name in ("term.pdf", "term.svg", "term.png", "term_grayscale.png"):
        assert (tmp_path / name).exists()
    assert result.issues == []
    assert abs(result.size_inches[0] - 7.0) < 1e-6

    from PIL import Image

    image = Image.open(tmp_path / "term.png")
    assert abs(image.size[0] - 2100) <= 2
    assert abs(float(image.info["dpi"][0]) - 300.0) < 1.0
    pdf = (tmp_path / "term.pdf").read_bytes()
    assert b"/Type3" not in pdf
    assert b"/FontFile2" in pdf
    svg = (tmp_path / "term.svg").read_text(encoding="utf-8")
    assert "data:image/png;base64" not in svg
    assert (tmp_path / "term_grayscale.png").exists()


def test_direct_vector_renderers_and_audit(tmp_path, lda):
    panel = viz.TermBarchart(lda, topic=0, n=4)
    assert panel.audit() == []
    panel.to_pdf(str(tmp_path / "direct.pdf"))
    panel.to_svg(str(tmp_path / "direct.svg"))
    panel.to_eps(str(tmp_path / "direct.eps"))
    assert (tmp_path / "direct.pdf").stat().st_size > 1000
    assert (tmp_path / "direct.svg").stat().st_size > 1000
    assert (tmp_path / "direct.eps").stat().st_size > 1000

    plt = pytest.importorskip("matplotlib.pyplot")
    bad = plt.figure(figsize=(4.0, 3.0))
    ax = bad.subplots()
    ax.imshow(np.eye(3))
    ax.text(0.2, 0.2, "tiny", fontsize=4.0)
    issues = viz.audit_figure(bad)
    messages = [message for _severity, message in issues]
    assert any("colorbar" in message for message in messages)
    assert any("font size" in message for message in messages)
    with pytest.raises(RuntimeError):
        viz.export_figure(bad, str(tmp_path / "strict_fail"), formats=("png",))
    plt.close(bad)

    three_d = plt.figure(figsize=(3.0, 3.0))
    three_d.add_subplot(111, projection="3d")
    issues_3d = viz.audit_figure(three_d)
    plt.close(three_d)
    assert any("3D" in message for _severity, message in issues_3d)
