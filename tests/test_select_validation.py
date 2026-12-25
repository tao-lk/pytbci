"""Contracts for K selection, fold construction, and cross-validation."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import tbci
import tbci.select as select
import tbci.validation as validation
import tbci.viz as viz


def _docs(n=36, seed=0):
    rng = np.random.default_rng(seed)
    left = ["a%d" % i for i in range(7)]
    right = ["b%d" % i for i in range(7)]
    docs = []
    for i in range(n):
        pool = left if i % 2 == 0 else right
        docs.append([pool[int(rng.integers(len(pool)))] for _ in range(10)])
    return docs


def test_make_folds_kfold_is_reproducible_and_covers_each_document():
    first = validation.make_folds(23, folds=4, seed=11)
    second = validation.make_folds(23, folds=4, seed=11)
    assert first.strategy == "kfold"
    assert len(first) == 4
    assert first.fold_seeds == second.fold_seeds
    for (train, test), (train2, test2) in zip(first, second):
        np.testing.assert_array_equal(train, train2)
        np.testing.assert_array_equal(test, test2)
        assert train.dtype == np.int64 and test.dtype == np.int64
        assert np.intersect1d(train, test).size == 0
    tested = np.concatenate([test for _, test in first])
    assert np.unique(tested).size == 23
    assert int(first.oof_mask.sum()) == 23


def test_make_folds_grouped_keeps_groups_intact():
    groups = np.repeat(np.arange(9), 3)
    folds = validation.make_folds(len(groups), strategy="grouped", folds=3,
                                  groups=groups, seed=4)
    for train, test in folds:
        test_groups = set(groups[test])
        train_groups = set(groups[train])
        assert test_groups.isdisjoint(train_groups)
    with pytest.raises(ValueError):
        validation.make_folds(len(groups), strategy="grouped", folds=10, groups=groups)


def test_make_folds_temporal_never_leaks_future_or_ties():
    times = np.array([2018, 2018, 2019, 2020, 2020, 2021, 2022, 2022, 2023])
    folds = validation.make_folds(len(times), strategy="temporal", folds=3,
                                  times=times, seed=0)
    for train, test in folds:
        assert times[train].max() < times[test].min()
        assert np.intersect1d(train, test).size == 0
    rolling = validation.make_folds(len(times), strategy="temporal", folds=2,
                                    times=times, window=1, seed=0)
    for train, test in rolling:
        assert times[train].max() < times[test].min()
    with pytest.raises(ValueError):
        validation.make_folds(len(times), strategy="temporal", folds=9, times=times)


def test_search_k_lda_reports_diagnostics_and_rejects_unknown_builtin():
    docs = _docs()
    rows = select.search_k(docs, [2, 3], model="lda", iters=25, seed=13,
                           coherence_n=6, coherence_type="u_mass")
    assert [row["k"] for row in rows] == [2, 3]
    for row in rows:
        assert np.isfinite(row["coherence"])
        assert np.isfinite(row["exclusivity"])
        assert "dispersion" in row and "dispersion_pvalue" in row
    assert rows.best_k(metric="frontier") in (2, 3)
    assert rows.best_k(metric="exclusivity") in (2, 3)
    assert rows.directions["coherence"] == "maximize"
    frame = rows.to_frame()
    assert list(frame.columns[:3]) == ["k", "coherence", "coherence_metric"]

    held = docs[:6]
    with_held = select.search_k(docs[6:], [2, 3], model="lda", held_out=held,
                                iters=20, coherence_n=6)
    assert all(np.isfinite(row["perplexity"]) for row in with_held)
    assert with_held.best_k() in (2, 3)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        multi = select.search_k(docs, [2, 3], model="lda", iters=20,
                                coherence_n=6, num_seeds=2)
    assert "coherence_se" in multi[0] and "exclusivity_se" in multi[0]

    with pytest.raises(ValueError, match="built-ins"):
        select.search_k(docs, [2, 3], model="hdp")

    custom = select.search_k(docs, [2], fit=lambda k, seed: tbci.LDA(k, seed=seed).fit(
        docs, iters=20
    ), coherence_n=6)
    assert custom[0]["k"] == 2


def test_search_k_stm_uses_prevalence_and_semantic_coherence():
    docs = _docs(30, seed=3)
    n = len(docs)
    X = np.column_stack([np.ones(n), np.arange(n) % 2])
    rows = select.search_k(docs, [2], model="stm", prevalence=X, iters=15,
                           seed=13, coherence_n=6)
    assert rows[0]["coherence_metric"] == "semcoh"
    assert np.isfinite(rows[0]["coherence"])


def test_quality_frontier_per_topic_table():
    docs = _docs()
    model = tbci.LDA(2, seed=1).fit(docs, iters=25)
    front = select.quality_frontier(model, n=6)
    assert set(front) == {"topic", "coherence", "exclusivity", "prevalence"}
    assert front["topic"].shape == (2,)
    assert np.all(front["prevalence"] >= 0)


def test_cross_validate_topic_is_deterministic_and_reports_macro_metrics():
    docs = _docs()
    kwargs = dict(folds=3, seed=9, fit_kwargs={"iters": 25}, coherence_type="u_mass",
                  topn=6)
    first = validation.cross_validate(lambda seed_fold: tbci.LDA(2, seed=seed_fold),
                                      docs, **kwargs)
    second = validation.cross_validate(lambda seed_fold: tbci.LDA(2, seed=seed_fold),
                                       docs, **kwargs)
    assert first.kind == "topic"
    assert len(first.per_fold) == 3
    for key in ("perplexity", "coherence", "exclusivity"):
        assert key in first.aggregate
        assert np.isfinite(first.aggregate[key]["mean"])
    frame = first.to_frame()
    assert {"fold", "n_train", "n_test", "perplexity", "coherence", "exclusivity"} <= set(frame.columns)
    np.testing.assert_allclose(frame["perplexity"], second.to_frame()["perplexity"])
    assert "cross_validate" in first.summary()
    panel = viz.plot_cv(first)
    assert panel.to_frame().shape == (3, len(frame.columns))


def test_cross_validate_grouped_and_temporal_fold_objects():
    docs = _docs(30)
    groups = np.repeat(np.arange(6), 5)
    grouped = validation.cross_validate(
        lambda seed_fold: tbci.LDA(2, seed=seed_fold), docs,
        strategy="grouped", folds=3, groups=groups, seed=2,
        fit_kwargs={"iters": 20}, coherence_type="u_mass", topn=5,
    )
    for train, test in grouped.folds:
        assert set(groups[train]).isdisjoint(set(groups[test]))

    times = np.repeat(np.arange(6), 5)
    temporal = validation.cross_validate(
        lambda seed_fold: tbci.LDA(2, seed=seed_fold), docs,
        strategy="temporal", folds=2, times=times, seed=2,
        fit_kwargs={"iters": 20}, coherence_type="u_mass", topn=5,
    )
    for train, test in temporal.folds:
        assert times[train].max() < times[test].min()


def test_cross_validate_supervised_lda_calibration_and_spread():
    docs = _docs(45, seed=5)
    y = np.array([2.0 + (index % 5) * 0.4 + len(doc) * 0.01
                  for index, doc in enumerate(docs)])
    result = validation.cross_validate(
        lambda seed_fold: tbci.SupervisedLDA(2, seed=seed_fold),
        docs, y=y, folds=3, seed=13, fit_kwargs={"iters": 5, "var_iters": 4},
        coherence_type="u_mass", topn=6,
    )
    assert result.kind == "supervised"
    for key in ("rmse_pooled", "mae_pooled", "r2_pooled", "calibration_slope"):
        assert key in result.aggregate
        assert np.isfinite(result.aggregate[key])
    assert result.calibration_table is not None
    assert {"mean_pred", "mean_obs", "n"} <= set(result.calibration_table.columns)
    assert len(result.per_fold) == 3
    frame = result.to_frame()
    assert {"rmse", "mae", "r2"} <= set(frame.columns)
    assert "supervised" in result.summary()
    assert viz.plot_cv(result).to_frame().shape == frame.shape


def test_cross_validate_rejects_mismatched_arguments():
    docs = _docs(20)
    with pytest.raises(ValueError, match="length"):
        validation.cross_validate(lambda s: tbci.LDA(2, seed=s), docs,
                                  y=np.ones(3), folds=2)
    with pytest.raises(ValueError, match="fit_fn"):
        validation.cross_validate(lambda s: tbci.LDA(2, seed=s), docs, folds=2,
                                  fit_fn=lambda *args: None)
    with pytest.raises(ValueError, match="vocab"):
        validation.cross_validate(lambda s: tbci.LDA(2, seed=s), docs, folds=2,
                                  vocab="global")