"""Unit tests for design preparation, resampling and result helpers."""

from __future__ import annotations

import numpy as np
import pytest

from tbci.empirical._design import (
    add_constant,
    categorical_matrix,
    combine_groups,
    design_matrix,
    prepare_xy,
)
from tbci.empirical._resample import (
    KFold,
    cross_fit_indices,
    make_folds,
    repeated_folds,
    stratified_folds,
)
from tbci.empirical._result import TestStatistic


def test_add_constant_skips_existing_constant():
    x = np.array([[1.0, 2.0], [1.0, 3.0]])
    out, added = add_constant(x)
    assert not added
    np.testing.assert_allclose(out, x)
    y = np.array([[2.0], [3.0]])
    out2, added2 = add_constant(y)
    assert added2
    np.testing.assert_allclose(out2[:, 0], np.ones(2))
    np.testing.assert_allclose(out2[:, 1], y[:, 0])


def test_prepare_xy_drops_missing_and_normalizes_weights():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0], [6.0, 7.0]])
    w = np.array([1.0, 2.0, 3.0, 4.0])
    y2, x2, w2, info = prepare_xy(y, x, add_constant=True, weights=w)
    assert y2.shape == (3,)
    assert x2.shape == (3, 3)
    assert info.n_original == 4 and info.n_used == 3
    assert info.dropped_rows == [1]
    assert info.added_constant and info.constant_present
    assert info.names == ["const", "x1", "x2"]
    assert w2.mean() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        prepare_xy(y, x, add_constant=True, missing="raise")


def test_categorical_matrix_and_design_matrix():
    groups = np.array(["b", "a", "c", "a"])
    matrix, names, categories = categorical_matrix(groups, drop_first=True)
    assert categories == ["a", "b", "c"]
    assert names == ["cat_b", "cat_c"]
    np.testing.assert_allclose(matrix, [[1, 0], [0, 0], [0, 1], [0, 0]])
    design, design_names = design_matrix(
        [("x", np.arange(4.0), False), ("g", groups, True)],
        add_constant=True,
    )
    assert design.shape == (4, 4)
    assert design_names == ["const", "x", "g_b", "g_c"]


def test_combine_groups_encodes_one_and_two_way():
    g = np.array(["a", "b", "a", "b"])
    encoded = combine_groups(g, 4)
    assert encoded.shape == (4, 1)
    assert encoded[:2, 0].tolist() == [0, 1]
    enc2 = combine_groups([g, np.array([1, 1, 2, 2])], 4)
    assert enc2.shape == (4, 2)
    with pytest.raises(ValueError):
        combine_groups(g, 3)
    with pytest.raises(ValueError):
        combine_groups(np.zeros((4, 3)), 4)


def test_resampling_folds_partition_and_are_deterministic():
    folds1 = make_folds(23, n_splits=5, random_state=42)
    folds2 = make_folds(23, n_splits=5, random_state=42)
    np.testing.assert_array_equal(folds1, folds2)
    assert sorted(np.bincount(folds1).tolist()) == [4, 4, 5, 5, 5]
    splits = list(KFold(n_splits=5, random_state=42).split(23))
    assert len(splits) == 5
    for train, test in splits:
        assert set(train).isdisjoint(set(test))
        assert sorted(np.concatenate([train, test]).tolist()) == list(range(23))
    repeated = repeated_folds(12, n_splits=3, n_repeats=2, random_state=1)
    assert repeated.shape == (2, 12)
    assert len(list(cross_fit_indices(12, 3, 2, 1))) == 6
    stratified = stratified_folds(np.array([0] * 10 + [1] * 10), n_splits=4)
    assert np.bincount(stratified).tolist() == [5, 5, 5, 5]
    with pytest.raises(ValueError):
        make_folds(3, 5)


def test_test_statistic_summary_and_critical_values():
    stat = TestStatistic(3.84, 1, name="Example")
    assert stat.dist == "chi2"
    assert 0.0 <= stat.pvalue <= 1.0
    assert stat.critical_value(0.05) > 0.0
    assert "Example" in stat.summary()
    fstat = TestStatistic(4.0, 2, df_denom=30)
    assert fstat.dist == "F"
    assert 0.0 <= fstat.pvalue <= 1.0
    assert fstat.df_denom == 30