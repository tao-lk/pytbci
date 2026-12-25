import numpy as np
import pytest

from tbci.empirical import OLS
from tbci.empirical.diagnostics import (
    balance_table,
    condition_number,
    design_diagnostics,
    overlap_diagnostics,
    vif,
)
from tbci.empirical.interop import (
    as_arrays,
    from_statsmodels_result,
    to_result_dict,
)


def test_vif_and_condition_number_hand_computed():
    rng = np.random.default_rng(5)
    x1 = rng.normal(size=200)
    x2 = 0.8 * x1 + rng.normal(scale=0.5, size=200)
    x3 = rng.normal(size=200)
    x = np.column_stack([x1, x2, x3])
    values = vif(x, ["x1", "x2", "x3"])
    assert set(values) == {"x1", "x2", "x3"}
    for j, name in enumerate(["x1", "x2", "x3"]):
        others = np.delete(x, j, axis=1)
        design = np.column_stack([np.ones(x.shape[0]), others])
        coef = np.linalg.lstsq(design, x[:, j], rcond=None)[0]
        resid = x[:, j] - design @ coef
        r2 = 1.0 - float(resid @ resid) / float(np.sum((x[:, j] - x[:, j].mean()) ** 2))
        assert values[name] == pytest.approx(1.0 / (1.0 - r2), rel=1e-8)
    assert values["x1"] > values["x3"]

    design = np.column_stack([np.ones(x.shape[0]), x])
    scaled_design = design / np.linalg.norm(design, axis=0)
    expected = np.linalg.cond(scaled_design)
    assert condition_number(x, add_constant=True) == pytest.approx(expected, rel=1e-12)

    collinear = np.column_stack([x1, 2.0 * x1, x3])
    bad = vif(collinear)
    assert np.isinf(bad["x1"]) and np.isinf(bad["x2"])


def test_design_diagnostics_flags_and_summary():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(80, 2))
    ok = design_diagnostics(x, ["a", "b"])
    assert ok.full_rank
    assert ok.rank == 3
    assert ok.flags == []
    assert "Design diagnostics" in ok.summary()

    bad = design_diagnostics(np.column_stack([x, x[:, 0] + x[:, 1]]), ["a", "b", "c"])
    assert not bad.full_rank
    assert "rank_deficient" in bad.flags
    assert "high_vif" in bad.flags
    assert "c" in bad.high_vif_columns


def test_balance_table_matches_smd_and_flags_threshold():
    rng = np.random.default_rng(13)
    n = 160
    treat = (np.arange(n) % 5 == 0).astype(float)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n) + 0.02 * treat
    x3 = rng.normal(size=n) + 2.0 * treat
    x = np.column_stack([x1, x2, x3])
    table = balance_table(x, treat, columns=["x1", "x2", "x3"], threshold=0.1)
    assert table["x1"]["mean_treated"] == pytest.approx(x1[treat == 1].mean())
    assert table["x1"]["mean_control"] == pytest.approx(x1[treat == 0].mean())
    assert table["x2"]["imbalanced"] == 0.0
    assert table["x3"]["imbalanced"] == 1.0
    assert table["x3"]["smd"] > 0.1
    with pytest.raises(ValueError):
        balance_table(x, np.ones(n), columns=["x1", "x2", "x3"])


def test_overlap_diagnostics_identical_separated_and_extreme():
    n = 400
    treat = np.repeat([0.0, 1.0], n // 2)
    rng = np.random.default_rng(17)
    shared = rng.uniform(0.1, 0.9, size=n)
    same = overlap_diagnostics(shared, treat, bins=10)
    assert same.has_common_support
    p1 = shared[treat == 1.0]
    p0 = shared[treat == 0.0]
    assert same.common_lower == pytest.approx(max(float(p1.min()), float(p0.min())))
    assert same.common_upper == pytest.approx(min(float(p1.max()), float(p0.max())))
    assert same.overlap_coefficient > 0.6
    assert same.treated_outside < 0.05 and same.control_outside < 0.05

    p = np.concatenate([rng.uniform(0.0, 0.4, n // 2), rng.uniform(0.6, 1.0, n // 2)])
    apart = overlap_diagnostics(p, treat, bins=10)
    assert not apart.has_common_support
    assert "no_common_support" in apart.flags
    assert apart.overlap_coefficient <= 0.05
    assert apart.treated_outside == 1.0 and apart.control_outside == 1.0

    edge = np.concatenate([np.full(n // 2, 0.001), np.full(n // 2, 0.5)])
    extreme = overlap_diagnostics(edge, treat, trim=(0.02, 0.98), bins=5)
    assert extreme.share_extreme == pytest.approx(0.5)
    assert "extreme_scores" in extreme.flags

    with pytest.raises(ValueError):
        overlap_diagnostics(np.array([0.2, 0.5]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        overlap_diagnostics(np.array([-0.1, 0.5]), np.array([0.0, 1.0]))


def test_interop_array_conversion_and_result_dict():
    mapping = {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}
    arr, names = as_arrays(mapping)
    assert names == ["a", "b"]
    np.testing.assert_allclose(arr, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    arr2, names2 = as_arrays(mapping, ["b"], add_constant=True)
    assert names2 == ["const", "b"]
    np.testing.assert_allclose(arr2[:, 0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        as_arrays({"a": [1.0, np.nan]})
    with pytest.raises(KeyError):
        as_arrays(mapping, ["missing"])

    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame(mapping)
    arr3, names3 = as_arrays(frame, ["b", "a"])
    assert names3 == ["b", "a"]
    np.testing.assert_allclose(arr3, frame[["b", "a"]].to_numpy())

    y = np.array([1.0, 2.5, 3.2, 4.8, 6.1, 7.0])
    x = np.column_stack([np.ones(6), np.arange(6.0)])
    fit = OLS(y, x, columns=["const", "x"]).fit()
    out = to_result_dict(fit)
    assert out["params"]["x"] == pytest.approx(fit.params[1])
    assert out["nobs"] == 6
    assert len(out["conf_int"]["x"]) == 2


def test_from_statsmodels_result_matches_fit():
    pytest.importorskip("pandas")
    statsmodels = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(21)
    x = rng.normal(size=(90, 2))
    y = 0.5 + 1.2 * x[:, 0] - 0.4 * x[:, 1] + rng.normal(scale=0.3, size=90)
    exog = statsmodels.add_constant(x)
    ref = statsmodels.OLS(y, exog).fit()
    ours = from_statsmodels_result(ref)
    assert ours.names == ["const", "x1", "x2"]
    np.testing.assert_allclose(ours.params, ref.params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ours.cov, ref.cov_params(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ours.std_errors, ref.bse, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ours.pvalues, ref.pvalues, rtol=1e-9, atol=1e-12)
    assert ours.rsquared == pytest.approx(float(ref.rsquared), rel=1e-12)
    assert ours.rsquared_adj == pytest.approx(float(ref.rsquared_adj), rel=1e-12)
    assert ours.nobs == int(ref.nobs)