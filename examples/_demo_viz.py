"""Shared visualization and export builders for the example checks."""

from __future__ import annotations

from pathlib import Path
import traceback
import time

import numpy as np

import tbci
import tbci.empirical as emp
from tbci import causal

from _demo_data import ROOT, _keyatm_keywords, int_column, numeric
from _demo_io import (
    artifact_label as _artifact_label,
    holdout_split as _holdout_split,
    save_html as _save_html,
    save_png as _save_png,
)

def run_causal_visualizations(rows, language, out_dir):
    """Render one academic figure for every empirical result family."""
    import tbci.viz as viz

    viz.set_language(language)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prefix = language + "_"
    unit = int_column(rows, "unit_id")
    period = int_column(rows, "time")
    x1 = numeric(rows, "x1")
    x2 = numeric(rows, "x2")
    score = numeric(rows, "text_score")
    x = np.column_stack([x1, x2, score])
    columns = ["x1", "x2", "text_score"]
    y = numeric(rows, "y_continuous")
    y_binary = numeric(rows, "y_binary")
    y_panel = numeric(rows, "y_panel")
    y_rd = numeric(rows, "y_rd")
    y_scm = numeric(rows, "y_scm")
    treatment = numeric(rows, "treatment")
    event_time = numeric(rows, "event_time")
    running = numeric(rows, "running")
    checks = []

    def record(name, build):
        started = time.time()
        try:
            artifacts = build()
            checks.append({
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in artifacts],
            })
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })

    ols = emp.OLS(y, x, add_constant=True, columns=columns).fit(cov_type="robust")
    record("viz_coef_plot", lambda: [_save_png(
        viz.coef_plot(ols), out_path / (prefix + "coef_plot.png"),
    )])

    event = emp.event_study(y_panel, unit, period, event_time, window=(-3, 3))
    record("viz_event_study", lambda: [_save_png(
        viz.event_study_plot(event), out_path / (prefix + "event_study.png"),
    )])

    rd = emp.rdrobust(y_rd, running, cutoff=0.0)
    record("viz_rd_plot", lambda: [_save_png(
        viz.rd_plot(rd, y_rd, running), out_path / (prefix + "rd_plot.png"),
    )])

    propensity = emp.propensity_score(x, treatment, columns=columns)
    record("viz_propensity_overlap", lambda: [_save_png(
        viz.propensity_overlap_plot(propensity, treatment),
        out_path / (prefix + "propensity_overlap.png"),
    )])

    match = emp.nearest_neighbor_match(
        y, treatment, propensity.scores, covariates=x, columns=columns,
    )
    before = emp.standardized_mean_differences(x, treatment, columns=columns)
    record("viz_balance_plot", lambda: [_save_png(
        viz.balance_plot(match, before=before, names=columns),
        out_path / (prefix + "balance_plot.png"),
    )])

    learner = emp.DRLearner(
        model_propensity="logistic", model_regression="linear",
        model_final="linear", n_folds=3, random_state=7,
    ).fit(y, treatment, x)
    record("viz_cate_plot", lambda: [_save_png(
        viz.cate_plot(learner, X=x, covariate=x1, covariate_name="x1"),
        out_path / (prefix + "cate_plot.png"),
    )])

    scm = emp.synthetic_control(
        y_scm, unit, period, treated_unit=0, treatment_time=3,
        placebo=False, max_iter=80,
    )
    record("viz_synthetic_control", lambda: [_save_png(
        viz.synthetic_control_plot(scm),
        out_path / (prefix + "synthetic_control.png"),
    )])
    _ = y_binary
    return checks


def run_export_tests(topic_data, fitted, language, out_dir):
    """Export every fitted model's common and model-specific result tables."""
    import tbci.export as export

    out_path = Path(out_dir) / language
    out_path.mkdir(parents=True, exist_ok=True)
    checks = []
    meta = {
        "doc_id": [row.get("doc_id", "") for row in topic_data.rows],
        "source_doc": [row.get("source_doc", "") for row in topic_data.rows],
        "group": [row.get("group", "") for row in topic_data.rows],
        "time": [row.get("time", "") for row in topic_data.rows],
    }
    for name, model in fitted.items():
        started = time.time()
        try:
            files = export.export_model(
                model, out_path / name, topn=15, long=True,
                include_draws=False, doc_meta=meta,
            )
            missing = [key for key, path in files.items() if not Path(path).is_file()]
            if missing:
                raise RuntimeError("missing export artifacts: %s" % ", ".join(missing))
            checks.append({
                "name": "export_%s" % name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in files.values()],
                "files": len(files),
            })
        except Exception as exc:
            checks.append({
                "name": "export_%s" % name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
    lda = fitted.get("LDA")
    if lda is not None:
        started = time.time()
        try:
            import tbci.viz as viz
            panel_dir = out_path / "panels"
            artifacts = []
            for filename, panel in (
                ("term_barchart.csv", viz.term_barchart(lda, topic=0, n=8)),
                ("word_cloud.csv", viz.word_cloud(lda, topic=0, n=40)),
                ("topic_bubble.csv", viz.topic_bubble(lda)),
                ("document_topic_histogram.csv", viz.topic_document_histogram(lda)),
            ):
                target = panel_dir / filename
                artifacts.append(export.export_panel(panel, str(target)))
            checks.append({
                "name": "export_panel_tables",
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in artifacts],
            })
        except Exception as exc:
            checks.append({
                "name": "export_panel_tables",
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
    return checks


def run_visualizations(topic_data, fitted, language, out_dir, quick=False):
    """Render native topic, K-selection, and cross-validation panels."""
    import tbci.viz as viz
    from tbci.shared import permutation_test, predicted_prevalence

    viz.set_language(language)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    checks = []

    def record(name, build):
        started = time.time()
        try:
            result = build()
            artifacts = result.get("artifacts", []) if isinstance(result, dict) else []
            entry = {
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in artifacts],
            }
            if isinstance(result, dict):
                for key, value in result.items():
                    if key != "artifacts":
                        entry[key] = value
            checks.append(entry)
            return result
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
            return None

    prefix = language + "_"
    lda = fitted.get("LDA")
    stm = fitted.get("STM")
    tot = fitted.get("TopicsOverTime")

    if lda is not None:
        record("lda_terms", lambda: {
            "artifacts": [_save_png(
                viz.term_barchart(lda, topic=0, n=8, mode="prob"),
                out_path / (prefix + "lda_terms_topic0.png"),
            )],
        })
        record("lda_word_cloud", lambda: {
            "artifacts": [_save_png(
                viz.word_cloud(lda, topic=0, n=60),
                out_path / (prefix + "lda_word_cloud.png"),
            )],
        })
        record("lda_word_probability_histogram", lambda: {
            "artifacts": [_save_png(
                viz.word_probability_histogram(lda, topic=0, n=60),
                out_path / (prefix + "lda_word_probability_histogram.png"),
            )],
        })
        record("lda_topic_bubble", lambda: {
            "artifacts": [_save_png(
                viz.topic_bubble(lda),
                out_path / (prefix + "lda_topic_bubble.png"),
            )],
        })
        record("lda_document_topic_histogram", lambda: {
            "artifacts": [_save_png(
                viz.topic_document_histogram(lda),
                out_path / (prefix + "lda_document_topic_histogram.png"),
            )],
        })
        record("lda_topic_similarity", lambda: {
            "artifacts": [_save_png(
                viz.topic_similarity(lda), out_path / (prefix + "lda_topic_similarity.png")
            )],
        })
        record("lda_topic_health", lambda: {
            "artifacts": [_save_png(
                viz.topic_health(lda), out_path / (prefix + "lda_topic_health.png")
            )],
        })
        record("lda_coherence_frontier", lambda: {
            "artifacts": [_save_png(
                viz.coherence_frontier(lda, topic_data.docs, coherence_type="c_v", n=8),
                out_path / (prefix + "lda_coherence_frontier.png"),
            )],
        })
        record("lda_prevalence_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.prevalence_heatmap(lda, topic_data.groups),
                out_path / (prefix + "lda_prevalence_heatmap.png"),
            )],
        })
        record("lda_topics_over_time", lambda: {
            "artifacts": [_save_png(
                viz.topics_over_time(lda, topic_data.timestamps),
                out_path / (prefix + "lda_topics_over_time.png"),
            )],
        })
        record("lda_topic_correlation", lambda: {
            "artifacts": [_save_png(
                viz.topic_correlation(lda),
                out_path / (prefix + "lda_topic_correlation.png"),
            )],
        })
        record("lda_document_map", lambda: {
            "artifacts": [
                _save_png(
                    viz.document_map(lda),
                    out_path / (prefix + "lda_document_map.png"),
                ),
                _save_html(
                    viz.document_map(lda),
                    out_path / (prefix + "lda_document_map.html"),
                ),
            ],
        })
        record("lda_document_inspector", lambda: {
            "artifacts": [_save_png(
                viz.document_inspector(lda, topic_data.docs, doc=0),
                out_path / (prefix + "lda_document_inspector.png"),
            )],
        })
        record("lda_permutation_test", lambda: {
            "artifacts": [_save_png(
                viz.permutation_test_plot(
                    permutation_test(
                        lda, topic_data.docs, topic_data.y_binary,
                        n_perm=6 if quick else 12, topn=8, seed=3,
                        iters=25 if quick else 40,
                    ),
                    covariate_name="y_binary",
                ),
                out_path / (prefix + "lda_permutation_test.png"),
            )],
        })
        record("lda_dashboard_html", lambda: {
            "artifacts": [_save_dashboard_html(lda, topic_data, out_path / (prefix + "lda_dashboard.html"))],
        })

        def build_search_k():
            train_docs, heldout_docs = _holdout_split(topic_data.docs)
            ks = [2, 3] if quick else [2, 3, 4]
            rows = tbci.select.search_k(
                train_docs,
                ks,
                model="lda",
                held_out=heldout_docs,
                iters=30 if quick else 60,
                num_samples=2,
                sample_interval=5,
                seed=13,
                coherence_n=8,
                coherence_type="u_mass",
            )
            image = _save_png(viz.search_k(rows), out_path / (prefix + "search_k.png"))
            table_path = out_path / (prefix + "search_k.csv")
            rows.to_frame().to_csv(table_path, index=False)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    best_k = int(rows.best_k(metric="frontier"))
                except ValueError:
                    best_k = int(rows.best_k())
            return {
                "artifacts": [image, str(table_path)],
                "scanned_k": [row["k"] for row in rows],
                "best_k": best_k,
                "selection_metric": "frontier",
            }

        record("search_k_curve", build_search_k)

        def build_cv_lda():
            result = tbci.validation.cross_validate(
                lambda seed_fold: tbci.LDA(3, seed=seed_fold),
                topic_data.docs,
                folds=3,
                seed=13,
                fit_kwargs={"iters": 30 if quick else 60},
                coherence_type="u_mass",
                topn=8,
            )
            image = _save_png(
                viz.plot_cv(result), out_path / (prefix + "crossval_lda.png")
            )
            return {
                "artifacts": [image],
                "kind": result.kind,
                "aggregate": result.aggregate,
            }

        record("crossval_topic_lda", build_cv_lda)

        def build_cv_supervised():
            result = tbci.validation.cross_validate(
                lambda seed_fold: tbci.SupervisedLDA(3, seed=seed_fold),
                topic_data.docs,
                y=topic_data.y,
                folds=3,
                seed=13,
                fit_kwargs={"iters": 4 if quick else 8, "var_iters": 4},
                coherence_type="u_mass",
                topn=8,
            )
            image = _save_png(
                viz.plot_cv(result),
                out_path / (prefix + "crossval_supervised_lda.png"),
            )
            return {
                "artifacts": [image],
                "kind": result.kind,
                "aggregate": {
                    key: value for key, value in result.aggregate.items()
                    if isinstance(value, (int, float))
                },
            }

        record("crossval_supervised_lda", build_cv_supervised)

    if stm is not None:
        record("stm_effect_x1", lambda: {
            "artifacts": [_save_png(
                viz.effect_plot(
                    stm,
                    topic_data.docs,
                    X=topic_data.prev,
                    feature_names=["x1", "x2", "treatment"],
                    feature="x1",
                    nsims=4 if quick else 10,
                    seed=0,
                ),
                out_path / (prefix + "stm_effect_x1.png"),
            )],
        })
        record("stm_content_covariate", lambda: {
            "artifacts": [_save_png(
                viz.content_covariate(stm, topic=0, n=6),
                out_path / (prefix + "stm_content_covariate_topic0.png"),
            )],
        })
        record("stm_effect_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.effect_heatmap(stm),
                out_path / (prefix + "stm_effect_heatmap.png"),
            )],
        })
        record("stm_content_variation", lambda: {
            "artifacts": [_save_png(
                viz.content_variation(stm, topic=0, n=8),
                out_path / (prefix + "stm_content_variation_topic0.png"),
            )],
        })
        record("stm_predicted_prevalence_contrast", lambda: {
            "artifacts": [_save_png(
                viz.predicted_prevalence_plot(
                    stm,
                    results=predicted_prevalence(
                        stm, X=topic_data.prev,
                        feature_names=["x1", "x2", "treatment"],
                        contrast={"treatment": [0.0, 1.0]},
                        nsims=4 if quick else 8, n_sim=200, seed=0,
                    ),
                ),
                out_path / (prefix + "stm_predicted_prevalence_contrast.png"),
            )],
        })
        record("stm_predicted_prevalence_curve", lambda: {
            "artifacts": [_save_png(
                viz.predicted_prevalence_plot(
                    stm,
                    results=predicted_prevalence(
                        stm, X=topic_data.prev,
                        feature_names=["x1", "x2", "treatment"],
                        continuous="x1", npoints=12,
                        nsims=3 if quick else 6, n_sim=200, seed=0,
                    ),
                ),
                out_path / (prefix + "stm_predicted_prevalence_curve.png"),
            )],
        })

    if tot is not None:
        record("tot_topics_over_time", lambda: {
            "artifacts": [_save_png(
                viz.topics_over_time(tot, topic_data.timestamps),
                out_path / (prefix + "tot_topics_over_time.png"),
            )],
        })
        record("tot_topic_time_density", lambda: {
            "artifacts": [_save_png(
                viz.topic_time_density(tot, topics=[0, 1]),
                out_path / (prefix + "tot_topic_time_density.png"),
            )],
        })

    dtm = fitted.get("DTM")
    if dtm is not None:
        record("dtm_dynamic_term_evolution", lambda: {
            "artifacts": [_save_png(
                viz.dynamic_term_evolution(dtm, topic=0, n=6),
                out_path / (prefix + "dtm_dynamic_term_evolution.png"),
            )],
        })
    detm = fitted.get("DETM")
    if detm is not None:
        record("detm_dynamic_term_evolution", lambda: {
            "artifacts": [_save_png(
                viz.dynamic_term_evolution(detm, topic=0, n=6),
                out_path / (prefix + "detm_dynamic_term_evolution.png"),
            )],
        })
    for model_name, filename in (
        ("DMR", "dmr_effect_heatmap"),
        ("GDMR", "gdmr_effect_heatmap"),
        ("KeyATM", "keyatm_effect_heatmap"),
        ("Scholar", "scholar_effect_heatmap"),
        ("SupervisedLDA", "supervised_lda_effect_heatmap"),
    ):
        model = fitted.get(model_name)
        if model is None:
            continue
        record(filename, lambda model=model, filename=filename: {
            "artifacts": [_save_png(
                viz.effect_heatmap(model),
                out_path / (prefix + filename + ".png"),
            )],
        })
    gdmr = fitted.get("GDMR")
    if gdmr is not None:
        record("gdmr_response", lambda: {
            "artifacts": [_save_png(
                viz.gdmr_response(gdmr, covariate=0, points=30),
                out_path / (prefix + "gdmr_response.png"),
            )],
        })
    sage = fitted.get("SAGE")
    if sage is not None:
        record("sage_content_variation", lambda: {
            "artifacts": [_save_png(
                viz.content_variation(sage, topic=0, n=8),
                out_path / (prefix + "sage_content_variation_topic0.png"),
            )],
        })
    sts = fitted.get("STS")
    if sts is not None:
        record("sts_prevalence_effect_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.effect_heatmap(sts, kind="prevalence"),
                out_path / (prefix + "sts_prevalence_effect_heatmap.png"),
            )],
        })
        record("sts_sentiment_effect_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.effect_heatmap(sts, kind="sentiment"),
                out_path / (prefix + "sts_sentiment_effect_heatmap.png"),
            )],
        })
        record("sts_sentiment_wording", lambda: {
            "artifacts": [_save_png(
                viz.sentiment_wording(sts, topic=0, n=8),
                out_path / (prefix + "sts_sentiment_wording.png"),
            )],
        })

    def build_keyatm_dynamic():
        base = fitted.get("KeyATM")
        keywords = getattr(base, "keywords", None)
        if not keywords:
            keywords = _keyatm_keywords(topic_data.docs, language)
        model = tbci.KeyATM(keywords, num_topics=2, seed=13)
        model.fit(
            topic_data.docs,
            timestamps=topic_data.timestamps,
            num_states=2,
            iters=30,
            burn_in=10,
            optimize_interval=0,
        )
        return {
            "artifacts": [_save_png(
                viz.dynamic_prevalence(model),
                out_path / (prefix + "keyatm_dynamic_prevalence.png"),
            )],
        }

    record("keyatm_dynamic_prevalence", build_keyatm_dynamic)
    return checks


def _save_dashboard_html(model, topic_data, path):
    import tbci.viz as viz
    import matplotlib.pyplot as plt

    dash = viz.dashboard(
        model,
        topic_data.docs,
        groups=topic_data.groups,
        timestamps=topic_data.timestamps,
    )
    dash.to_html(str(path))
    plt.close("all")
    return str(path)


def configure_viz(language, palette=None):
    from tbci.viz import available_palettes, set_language, set_palette

    set_language(language)
    if palette:
        known = available_palettes()
        if palette not in known:
            raise SystemExit(
                "--palette must be one of %s, got %r"
                % (", ".join(known), palette)
            )
        set_palette(palette)
