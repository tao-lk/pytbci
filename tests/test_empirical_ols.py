"""OLS and WLS equivalence tests against statsmodels and closed forms."""

from __future__ import annotations

import numpy as np
import pytest

from tbci.empirical import OLS, WLS, ols, wls
from tbci.empirical._linalg import pinv


def _sim_data(seed=2, n=80):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, 3))
    x_design = np.column_stack([np.ones(n), x])
    beta = np.array([1.0, 0.5, -0.2, 0.3])
    y = x_design @ beta + rng.normal(size=n) * (1.0 + np.abs(x[:, 0]))
    return y, x, x_design, beta


def test_ols_closed_form_matches_reference():
    y, x, x_design, beta = _sim_data()
    result = OLS(y, x_design, add_constant=False).fit()
    expected_beta = pinv(x_design) @ y
    residuals = y - x_design @ expected_beta
    expected_sigma2 = float(residuals @ residuals) / (y.shape[0] - x_design.shape[1])
    expected_cov = expected_sigma2 * (pinv(x_design) @ pinv(x_design).T)
    np.testing.assert_allclose(result.params, expected_beta, atol=1e-12)
    np.testing.assert_allclose(result.cov, expected_cov, atol=1e-12)
    assert result.nobs == y.shape[0]
    assert result.df_resid == y.shape[0] - x_design.shape[1]
    assert result.rank == x_design.shape[1]
    np.testing.assert_allclose(result.fitted, x_design @ expected_beta, atol=1e-12)


def test_ols_matches_statsmodels_classical_and_hc():
    statsmodels = pytest.importorskip("statsmodels.api")
    y, x, x_design, beta = _sim_data(seed=3, n=90)
    ours = OLS(y, x_design, add_constant=False).fit()
    ref = statsmodels.OLS(y, x_design).fit()
    np.testing.assert_allclose(ours.params, ref.params, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(ours.std_errors, ref.bse, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(ours.pvalues, ref.pvalues, atol=1e-12, rtol=1e-10)
    assert ours.rsquared == pytest.approx(ref.rsquared, abs=1e-12)
    assert ours.rsquared_adj == pytest.approx(ref.rsquared_adj, abs=1e-12)
    assert ours.f_statistic == pytest.approx(ref.fvalue, abs=1e-10)
    for cov_type in ("HC0", "HC1", "HC2", "HC3"):
        ours = OLS(y, x_design, add_constant=False).fit(cov_type=cov_type)
        ref = statsmodels.OLS(y, x_design).fit(cov_type=cov_type)
        np.testing.assert_allclose(ours.cov, ref.cov_params(), atol=1e-12, rtol=1e-9)
        np.testing.assert_allclose(ours.std_errors, ref.bse, atol=1e-12, rtol=1e-9)
        np.testing.assert_allclose(ours.pvalues, ref.pvalues, atol=1e-11, rtol=1e-9)


def test_ols_cluster_matches_statsmodels_one_and_two_way():
    statsmodels = pytest.importorskip("statsmodels.api")
    y, x, x_design, beta = _sim_data(seed=4, n=80)
    groups = np.repeat(np.arange(10), 8)
    groups2 = np.tile(np.arange(5), 16)
    for group_arg, group_ref in [
        (groups, groups),
        ([groups, groups2], np.column_stack([groups, groups2])),
    ]:
        ours = OLS(y, x_design, add_constant=False).fit(
            cov_type="cluster", groups=group_arg,
        )
        ref = statsmodels.OLS(y, x_design).fit(
            cov_type="cluster", cov_kwds={"groups": group_ref},
        )
        np.testing.assert_allclose(ours.cov, ref.cov_params(), atol=1e-11, rtol=1e-8)
        np.testing.assert_allclose(ours.std_errors, ref.bse, atol=1e-12, rtol=1e-8)
        np.testing.assert_allclose(ours.pvalues, ref.pvalues, atol=1e-12, rtol=1e-8)
        assert ours.df_inference == ref.df_resid_inference


def test_wls_matches_statsmodels_classical_and_robust():
    statsmodels = pytest.importorskip("statsmodels.api")
    y, x, x_design, beta = _sim_data(seed=5, n=70)
    weights = np.linspace(0.4, 2.5, y.shape[0])
    ours = WLS(y, x_design, weights=weights, add_constant=False).fit()
    ref = statsmodels.WLS(y, x_design, weights=weights).fit()
    np.testing.assert_allclose(ours.params, ref.params, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(ours.cov, ref.cov_params(), atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(ours.std_errors, ref.bse, atol=1e-12, rtol=1e-10)
    assert ours.rsquared == pytest.approx(ref.rsquared, abs=1e-12)
    assert ours.rsquared_adj == pytest.approx(ref.rsquared_adj, abs=1e-12)
    for cov_type in ("HC0", "HC1", "HC2", "HC3"):
        ours = WLS(y, x_design, weights=weights, add_constant=False).fit(
            cov_type=cov_type,
        )
        ref = statsmodels.WLS(y, x_design, weights=weights).fit(cov_type=cov_type)
        np.testing.assert_allclose(ours.cov, ref.cov_params(), atol=1e-11, rtol=1e-9)
        np.testing.assert_allclose(ours.pvalues, ref.pvalues, atol=1e-11, rtol=1e-9)


def test_add_constant_missing_drop_prediction_and_summary():
    y, x, x_design, beta = _sim_data(seed=6, n=50)
    y_missing = y.copy()
    y_missing[3] = np.nan
    result = OLS(y_missing, x, add_constant=True).fit()
    assert result.nobs == y.shape[0] - 1
    assert result.names[0] == "const"
    assert result.params.shape[0] == x.shape[1] + 1
    assert result.design_info.dropped_rows == [3]
    new_x = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 0.5]])
    predicted = result.predict(new_x)
    expected = np.column_stack([np.ones(2), new_x]) @ result.params
    np.testing.assert_allclose(predicted, expected, atol=1e-12)
    text = result.summary()
    assert "OLS Estimation Summary" in text
    assert "const" in text
    assert "P>|t|" in text
    with pytest.raises(ValueError):
        OLS(y_missing, x, add_constant=True, missing="raise").fit()


def test_linear_restriction_and_statistics():
    y, x, x_design, beta = _sim_data(seed=7, n=60)
    result = OLS(y, x_design, add_constant=False).fit()
    test = result.wald_test([0.0, 1.0, 0.0, 0.0], value=0.0)
    assert test.dist == "F"
    assert test.df == 1
    assert test.df_denom == y.shape[0] - x_design.shape[1]
    assert 0.0 <= test.pvalue <= 1.0
    assert result.critical_value(0.95) > 0.0
    ci = result.conf_int(0.95)
    assert ci.shape == (4, 2)
    assert np.all(ci[:, 0] < result.params)
    assert np.all(result.params < ci[:, 1])


def test_convenience_wrappers_and_rank_deficiency_flag():
    y, x, x_design, beta = _sim_data(seed=8, n=40)
    res = ols(y, x, add_constant=True)
    assert res.method == "ols"
    wres = wls(y, x, weights=np.ones_like(y), add_constant=True)
    assert wres.method == "wls"
    duplicate = np.column_stack([x_design, x_design[:, 1]])
    deficient = OLS(y, duplicate, add_constant=False).fit()
    assert deficient.rank == x_design.shape[1]
    assert deficient.df_resid == y.shape[0] - x_design.shape[1]
    assert np.all(np.isfinite(deficient.params))
    with pytest.raises(ValueError):
        OLS(y, x_design, add_constant=False).fit(cov_type="cluster")
    with pytest.raises(ValueError):
        OLS(y, x_design, add_constant=False).fit(cov_type="not-a-covariance")
    with pytest.raises(ValueError):
        WLS(y, x_design, weights=np.zeros_like(y), add_constant=False).fit()