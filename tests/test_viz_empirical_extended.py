"""Visualization contracts for measurement error, modern DID, SEM and diagnostics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

import tbci.viz as viz


def _render(panel):
    plt = pytest.importorskip("matplotlib.pyplot")
    frame = panel.to_frame()
    assert not frame.empty
    fig = panel.to_png(None)
    fig.canvas.draw()
    plt.close(fig)
    return frame


def test_measurement_error_panels_render_and_trace_frames():
    emp = pytest.importorskip("tbci.empirical")
    rng = np.random.default_rng(11)
    n = 160
    x = rng.normal(size=n)
    y = 0.6 * x + rng.normal(scale=0.7, size=n)
    proxy = x + rng.normal(scale=0.45, size=n)
    repeated = np.column_stack([
        y + rng.normal(scale=0.5, size=n),
        y + rng.normal(scale=0.5, size=n),
        y + rng.normal(scale=0.5, size=n),
    ])
    reliability = emp.reliability_ratio(repeated)
    frame = _render(viz.ReliabilityPlot(reliability))
    assert set(frame["item"]) == {"single measurement", "replicate average"}
    assert 0.0 < frame["value"].iloc[0] <= 1.0

    correction = emp.attenuation_correct(
        np.array([0.45]), np.array([0.75]), se=np.array([0.08]),
        names=["x"], nobs=n,
    )
    frame = _render(viz.AttenuationPlot(correction))
    assert frame["estimate_corrected"].iloc[0] > frame["estimate_uncorrected"].iloc[0]
    assert frame["low_corrected"].iloc[0] < frame["estimate_corrected"].iloc[0]

    frame = _render(viz.ReliabilityPlot(correction))
    assert np.all((frame["value"] > 0.0) & (frame["value"] <= 1.0))

    sensitivity = emp.measurement_error_sensitivity(
        np.array([0.45]), reliability_bounds=(0.55, 0.95),
        se=np.array([0.08]), n_grid=9,
    )
    frame = _render(viz.MeasurementErrorSensitivityPlot(sensitivity))
    assert frame["term"].nunique() == 1
    assert frame["grid"].nunique() == 9

    pooled = emp.pool_rubin(
        np.array([[0.48, 0.20], [0.51, 0.18], [0.47, 0.22], [0.50, 0.19]]),
        std_errors=np.array([[0.07, 0.05], [0.08, 0.05], [0.07, 0.06], [0.08, 0.05]]),
        names=["x", "z"], complete_df=150,
    )
    frame = _render(viz.RubinDiagnosticsPlot(pooled))
    assert np.all(frame["total_var"] >= frame["within_var"] + frame["between_var"] - 1e-12)
    assert np.all(frame["total_var"] >= frame["within_var"])


def test_validation_debiasing_panels_for_external_scores():
    emp = pytest.importorskip("tbci.empirical")
    rng = np.random.default_rng(5)
    labeled = 80
    unlabeled = 240
    y_lab = rng.normal(size=labeled)
    yhat_lab = 0.7 * y_lab + rng.normal(scale=0.5, size=labeled)
    yhat_unl = rng.normal(size=unlabeled)
    mean_result = emp.validation_debias_mean(y_lab, yhat_lab, yhat_unl)
    frame = _render(viz.ValidationDebiasingPlot(mean_result))
    assert len(frame) == 1
    assert np.isfinite(frame["lambda"].iloc[0])

    X_lab = rng.normal(size=(labeled, 1))
    X_unl = rng.normal(size=(unlabeled, 1))
    y_lab = 0.5 * X_lab[:, 0] + rng.normal(scale=0.6, size=labeled)
    yhat_lab = 0.5 * X_lab[:, 0] + rng.normal(scale=0.5, size=labeled)
    yhat_unl = rng.normal(size=unlabeled)
    ols_result = emp.validation_debias_ols(
        X_lab, y_lab, yhat_lab, X_unl, yhat_unl, names=["x"],
    )
    frame = _render(viz.ValidationDebiasingPlot(ols_result))
    assert "classical" in frame.columns
    assert "debiased" in frame.columns


def test_modern_did_panel_event_study_and_bootstrap_draws():
    result = SimpleNamespace(
        method="did_imputation",
        att=0.4, se=0.1, pvalue=0.01, ci=(0.2, 0.6),
        nobs=120, n_units=20, detail=[], metadata={},
        event_study=[
            {"relative_time": -2, "att": 0.02, "se": 0.08, "cohort": 3},
            {"relative_time": -1, "att": 0.0, "se": 0.0, "cohort": 3},
            {"relative_time": 0, "att": 0.41, "se": 0.11, "cohort": 3},
            {"relative_time": 1, "att": 0.55, "se": 0.12, "cohort": 3},
            {"relative_time": 0, "att": 0.33, "se": 0.09, "cohort": 5},
        ],
    )
    frame = _render(viz.ModernDIDPlot(result))
    assert len(frame) == 5
    assert frame["kind"].eq("event").all()
    assert frame["label"].nunique() == 2

    draws = np.linspace(-0.2, 0.5, 40)
    boot_result = SimpleNamespace(
        method="did_m", att=0.2, se=0.1, pvalue=0.05, ci=(-0.05, 0.45),
        nobs=100, n_units=25, event_study=[], detail=[],
        metadata={"bootstrap_draws": draws},
    )
    panel = viz.ModernDIDPlot(boot_result)
    frame = _render(panel)
    assert (frame["kind"] == "draw").sum() == draws.size
    assert (frame["kind"] == "summary").sum() == 1


def test_sem_path_and_summary_panels_for_cbsem_and_plssem():
    emp = pytest.importorskip("tbci.empirical")
    rng = np.random.default_rng(21)
    n = 180
    factor = rng.normal(size=n)
    x = rng.normal(size=n)
    mediator = 0.45 * factor + 0.35 * x + rng.normal(scale=0.7, size=n)
    outcome = 0.5 * mediator + 0.25 * factor + rng.normal(scale=0.7, size=n)
    data = {
        "t1": factor + rng.normal(scale=0.5, size=n),
        "t2": 0.9 * factor + rng.normal(scale=0.55, size=n),
        "t3": 0.85 * factor + rng.normal(scale=0.6, size=n),
        "m": mediator, "y": outcome, "x": x,
    }
    model = "skill =~ t1 + t2 + t3\nm ~ skill + x\ny ~ m + skill + x"
    cb = emp.cbsem(model, data)
    path_panel = viz.SEMPathPlot(cb)
    frame = _render(path_panel)
    assert {"structural", "loading"}.issubset(set(frame["kind"]))
    assert frame["source"].nunique() >= 3
    frame = _render(viz.SEMSummaryPlot(cb))
    assert "fit" in set(frame["panel"])
    assert "r2" in set(frame["panel"])

    resolved = viz.SEMPathPlot(cb, standardized=True)
    assert "display_value" in resolved.to_frame().columns

    pls = emp.plssem(model, data, n_boot=0)
    frame = _render(viz.SEMPathPlot(pls))
    assert "structural" in set(frame["kind"])
    assert "loading" in set(frame["kind"])
    frame = _render(viz.SEMSummaryPlot(pls))
    assert "reliability" in set(frame["panel"])
    assert "r2" in set(frame["panel"])


def test_causal_graph_panel_supports_pc_causallearn_and_matrix():
    source = SimpleNamespace(
        method="pc", n_obs=300, alpha=0.05, backend="rust",
        variables=["x", "m", "y"],
        edges=[("x", "m"), ("m", "y")],
        undirected_edges=[("x", "y")],
    )
    frame = _render(viz.CausalGraphPlot(source))
    assert frame["kind"].value_counts().to_dict() == {"directed": 2, "undirected": 1}

    matrix = np.array([
        [0, -1, 0],
        [1, 0, -1],
        [0, 1, 0],
    ])
    graph = SimpleNamespace(
        get_node_names=lambda: ["x", "m", "y"],
        graph=matrix,
    )
    frame = _render(viz.CausalGraphPlot(graph))
    pairs = {(row.source, row.target, row.kind) for row in frame.itertuples()}
    assert ("x", "m", "directed") in pairs
    assert ("m", "y", "directed") in pairs

    frame = _render(viz.CausalGraphPlot(np.array([[0, 1], [1, 0]]), variables=["a", "b"]))
    assert frame["kind"].iloc[0] == "undirected"

    from tbci.causallearn.graph.Edge import Edge
    from tbci.causallearn.graph.Endpoint import Endpoint
    from tbci.causallearn.graph.GeneralGraph import GeneralGraph
    from tbci.causallearn.graph.GraphNode import GraphNode

    nodes = [GraphNode("x"), GraphNode("m"), GraphNode("y")]
    real_graph = GeneralGraph(nodes)
    real_graph.add_directed_edge(nodes[0], nodes[1])
    real_graph.add_edge(Edge(nodes[0], nodes[2], Endpoint.TAIL, Endpoint.TAIL))
    frame = _render(viz.CausalGraphPlot(real_graph))
    pairs = {(row.source, row.target, row.kind) for row in frame.itertuples()}
    assert ("x", "m", "directed") in pairs
    assert ("x", "y", "undirected") in pairs


def test_heterogeneity_panels_cover_subgroup_gates_interaction_blp_and_summary():
    subgroup = SimpleNamespace(
        rows=[
            {"group": "low", "estimate": 0.2, "std_error": 0.08,
             "ci_lower": 0.04, "ci_upper": 0.36, "p_value": 0.01, "nobs": 50},
            {"group": "high", "estimate": 0.5, "std_error": 0.1,
             "ci_lower": 0.3, "ci_upper": 0.7, "p_value": 0.001, "nobs": 44},
        ],
        homogeneity=SimpleNamespace(pvalue=0.03),
        nobs=94,
    )
    frame = _render(viz.HeterogeneityPlot(subgroup))
    assert frame["kind"].eq("subgroup").all()
    assert len(frame) == 2

    gates = SimpleNamespace(
        rows=[
            {"group": 1, "estimate": 0.1, "std_error": 0.05,
             "ci_lower": 0.0, "ci_upper": 0.2, "p_value": 0.04, "nobs": 30},
            {"group": 2, "estimate": 0.4, "std_error": 0.07,
             "ci_lower": 0.26, "ci_upper": 0.54, "p_value": 0.001, "nobs": 30},
        ],
        homogeneity=SimpleNamespace(pvalue=0.002),
        overall_ate=0.25, nobs=60,
    )
    frame = _render(viz.HeterogeneityPlot(gates))
    assert frame["kind"].eq("gates").all()

    interaction = SimpleNamespace(
        terms=[
            {"moderator": "z", "estimate": 0.18, "std_error": 0.06,
             "ci_lower": 0.06, "ci_upper": 0.30, "p_value": 0.003},
        ],
        joint=SimpleNamespace(pvalue=0.003),
        nobs=120,
    )
    frame = _render(viz.HeterogeneityPlot(interaction))
    assert frame["term"].iloc[0] == "z"

    blp = SimpleNamespace(
        intercept=0.05, intercept_se=0.04,
        intercept_ci_lower=-0.03, intercept_ci_upper=0.13, intercept_pvalue=0.21,
        slope=0.92, slope_se=0.1, slope_ci_lower=0.72, slope_ci_upper=1.12,
        slope_pvalue=0.001, nobs=200,
    )
    frame = _render(viz.HeterogeneityPlot(blp))
    assert frame["kind"].eq("blp").all()
    assert set(frame["term"]) == {"intercept", "slope"}

    summary = SimpleNamespace(
        overall={"mean": 0.3, "median": 0.28, "q05": 0.05, "q95": 0.6,
                 "std": 0.16, "share_positive": 0.65, "nobs": 100},
        groups=[
            {"group": "A", "mean": 0.2, "median": 0.18, "q05": 0.0, "q95": 0.42,
             "std": 0.12, "nobs": 50},
            {"group": "B", "mean": 0.4, "median": 0.39, "q05": 0.2, "q95": 0.61,
             "std": 0.11, "nobs": 50},
        ],
        nobs=100,
    )
    frame = _render(viz.HeterogeneityPlot(summary))
    assert frame["kind"].eq("cate_summary").all()


def test_randomization_estimate_balance_and_placebo_panels():
    effect = SimpleNamespace(
        method="difference_in_means", estimate=0.31, std_error=0.08,
        ci_lower=0.15, ci_upper=0.47, pvalue=0.001,
        n_treated=60, n_control=62,
    )
    frame = _render(viz.EstimatePlot(effect))
    assert frame["estimate"].iloc[0] == pytest.approx(0.31)
    assert frame["nobs"].iloc[0] == 122

    balance = SimpleNamespace(
        normalized_diffs={"age": 0.04, "income": -0.16, "risk": 0.08},
        table=[
            {"variable": "age", "p_value": 0.6, "mean_treat": 1.0,
             "mean_control": 0.9, "diff": 0.1},
            {"variable": "income", "p_value": 0.03, "mean_treat": -0.2,
             "mean_control": 0.0, "diff": -0.2},
            {"variable": "risk", "p_value": 0.3, "mean_treat": 0.4,
             "mean_control": 0.35, "diff": 0.05},
        ],
        omnibus_f=2.3, omnibus_p=0.08, n_treat=60, n_control=62,
    )
    frame = _render(viz.RandomizationBalancePlot(balance))
    assert len(frame) == 3
    assert frame["variable"].iloc[0] == "income"

    rng = np.random.default_rng(3)
    inference = SimpleNamespace(
        permutation_distribution=rng.normal(size=200), observed=0.33,
        pvalue_two_sided=0.04, scheme="permutation", n_rep=200, exact=False,
    )
    frame = _render(viz.RandomizationInferencePlot(inference))
    assert (frame["kind"] == "null_draw").sum() == 200
    assert (frame["kind"] == "observed").sum() == 1

    placebo = SimpleNamespace(
        placebo=rng.normal(scale=0.1, size=120), observed=0.45,
        pvalue=0.02, n_rep=120, exact=False,
    )
    frame = _render(viz.RandomizationInferencePlot(placebo))
    assert len(frame) == 121


def test_iv_diagnostics_and_sensitivity_panels():
    ar = SimpleNamespace(bounded=True, intervals=[(0.15, 0.52), (0.7, 0.8)])
    robust_ar = SimpleNamespace(bounded=True, intervals=[(0.12, 0.55)])
    iv = SimpleNamespace(
        estimate=0.34, std_error=0.1, ci_lower=0.14, ci_upper=0.54,
        ar_ci=ar, ar_robust_ci=robust_ar,
        first_stage=SimpleNamespace(f_stat=24.5, threshold=10.0, pvalue=0.0, nobs=300),
        first_stage_robust=SimpleNamespace(f_stat=18.0, threshold=10.0, pvalue=0.0),
        effective_f=SimpleNamespace(f_eff=16.5, threshold=10.0, weak=False),
    )
    frame = _render(viz.IVDiagnosticsPlot(iv))
    assert set(frame["panel"]) == {"interval", "first_stage"}
    assert (frame["panel"] == "first_stage").sum() == 3

    stats = SimpleNamespace(
        estimate=0.2, se=0.05, dof=200, alpha=0.05, rv_q=0.08, rv_qa=0.04,
    )
    bounds = SimpleNamespace(
        stats=stats,
        bounds=[
            {"bound_label": "x1", "adjusted_estimate": 0.16,
             "adjusted_lower_CI": 0.07, "adjusted_upper_CI": 0.25},
            {"bound_label": "x2", "adjusted_estimate": 0.1,
             "adjusted_lower_CI": -0.01, "adjusted_upper_CI": 0.21},
        ],
    )
    frame = _render(viz.SensitivityPlot(bounds))
    assert frame["kind"].value_counts().to_dict() == {"bound": 2, "baseline": 1}

    dml = SimpleNamespace(
        theta=0.25, se=0.06, theta_lower=0.12, theta_upper=0.38,
        ci_lower=0.05, ci_upper=0.45, cf_y=0.1, cf_d=0.08, rv=0.06, rva=0.04,
    )
    frame = _render(viz.SensitivityPlot(dml))
    assert len(frame) == 3

    grid = SimpleNamespace(
        r2dz_x=np.linspace(0.0, 0.3, 7),
        r2yz_dx=np.linspace(0.0, 0.3, 6),
        adjusted_estimate=np.tile(np.linspace(0.2, -0.05, 6), (7, 1)),
        t_critical=1.96,
    )
    frame = _render(viz.SensitivityContourPlot(grid))
    assert len(frame) == 42
    assert {"r2dz_x", "r2yz_dx", "adjusted_estimate"} <= set(frame.columns)


def test_design_diagnostics_panel_for_did_density_and_rd_rows():
    did = SimpleNamespace(
        relative_times=[-3, -2, -1, 0, 1, 2],
        coefficients=[0.02, -0.01, 0.0, 0.3, 0.32, 0.29],
        pre_slope=0.01, pretrend_pvalue=0.72,
        raw_post_average=0.38, adjusted_post_average=0.31,
    )
    frame = _render(viz.DesignDiagnosticsPlot(did))
    assert (frame["kind"] == "event").sum() == 6
    assert (frame["kind"] == "summary").sum() == 2

    density = SimpleNamespace(
        n_left=420, n_right=380, density_ratio=1.12,
        z_statistic=0.85, pvalue=0.4,
    )
    frame = _render(viz.DesignDiagnosticsPlot(density))
    assert list(frame["label"]) == ["left", "right"]

    rows = [
        {"label": "cov1", "estimate": 0.02, "std_error": 0.05,
         "pvalue": 0.7, "ci_lower": -0.08, "ci_upper": 0.12},
        {"label": "cov2", "estimate": -0.03, "std_error": 0.06,
         "pvalue": 0.6, "ci_lower": -0.15, "ci_upper": 0.09},
    ]
    rd = SimpleNamespace(rows=rows, kind="balance")
    frame = _render(viz.DesignDiagnosticsPlot(rd))
    assert len(frame) == 2
    assert frame["kind"].eq("diagnostic").all()


def test_new_panels_have_captions_and_localize_titles():
    classes = [
        viz.ReliabilityPlot, viz.AttenuationPlot, viz.ValidationDebiasingPlot,
        viz.MeasurementErrorSensitivityPlot, viz.RubinDiagnosticsPlot,
        viz.ModernDIDPlot, viz.SEMPathPlot, viz.SEMSummaryPlot,
        viz.CausalGraphPlot, viz.HeterogeneityPlot, viz.EstimatePlot,
        viz.RandomizationInferencePlot, viz.RandomizationBalancePlot,
        viz.IVDiagnosticsPlot, viz.SensitivityPlot, viz.SensitivityContourPlot,
        viz.DesignDiagnosticsPlot,
    ]
    from tbci.viz.captions import caption_for
    from matplotlib.text import Text

    original = viz.get_language()
    try:
        viz.set_language("zh")
        chart = SimpleNamespace(
            method="did_m", att=0.2, se=0.1, pvalue=0.05, ci=(0.0, 0.4),
            nobs=100, n_units=20, event_study=[], detail=[],
            metadata={"bootstrap_draws": np.linspace(-0.2, 0.4, 20)},
        )
        fig = viz.ModernDIDPlot(chart).to_png(None)
        texts = {text.get_text() for text in fig.findobj(Text) if text.get_text()}
        assert "现代倍差法" in texts
        plt = pytest.importorskip("matplotlib.pyplot")
        plt.close(fig)
        instances = [object.__new__(cls) for cls in classes]
        viz.set_language("en")
        for instance in instances:
            assert caption_for(instance) != ""
        viz.set_language("zh")
        for instance in instances:
            assert caption_for(instance) != ""
    finally:
        viz.set_language(original)