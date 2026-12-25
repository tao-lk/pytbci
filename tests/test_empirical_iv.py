"""IV2SLS equivalence tests against linearmodels and diagnostic formulas."""

from __future__ import annotations

import numpy as np
import pytest

from tbci.empirical import IV2SLS
from tbci.empirical._linalg import column_full_rank, pinv


def _iv_data(seed=4, n=100):
    rng = np.random.RandomState(seed)
    instruments = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    x1 = rng.normal(size=n)
    endog = (
        0.8 * instruments[:, 0] + 0.3 * instruments[:, 1]
        + 0.5 * u + rng.normal(size=n)
    )
    exog = np.column_stack([np.ones(n), x1])
    y = (
        1.0 + 0.5 * x1 - 0.7 * endog + 0.6 * u + rng.normal(size=n)
    )
    return y, exog, endog, instruments


def test_iv2sls_point_estimate_matches_closed_form():
    y, exog, endog, instr = _iv_data(seed=11)
    x = np.column_stack([exog, endog])
    z = np.column_stack([exog, instr])
    xhat = z @ (pinv(z) @ x)
    beta = np.linalg.inv(xhat.T @ xhat) @ (xhat.T @ y)
    result = IV2SLS(y, exog, endog, instr).fit(cov_type="robust")
    np.testing.assert_allclose(result.params, beta, atol=1e-12)
    assert result.names == ["exog1", "exog2", "endog1"]
    assert result.kappa == 1.0
    assert result.fit_method == "pinv"


@pytest.mark.parametrize("cov_type", ["unadjusted", "robust"])
@pytest.mark.parametrize("debiased", [False, True])
def test_iv2sls_matches_linearmodels_classical_and_robust(cov_type, debiased):
    linearmodels_iv = pytest.importorskip("linearmodels.iv")
    y, exog, endog, instr = _iv_data(seed=12)
    ours = IV2SLS(y, exog, endog, instr).fit(
        cov_type=cov_type, debiased=debiased,
    )
    ref = linearmodels_iv.IV2SLS(y, exog, endog, instr).fit(
        cov_type=cov_type, debiased=debiased,
    )
    np.testing.assert_allclose(ours.params, ref.params.to_numpy(), atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(ours.cov, ref.cov, atol=1e-11, rtol=1e-8)
    np.testing.assert_allclose(ours.std_errors, ref.std_errors.to_numpy(), atol=1e-11, rtol=1e-8)
    np.testing.assert_allclose(ours.pvalues, ref.pvalues.to_numpy(), atol=1e-11, rtol=1e-8)
    assert ours.rsquared == pytest.approx(ref.rsquared, abs=1e-12)
    assert ours.rsquared_adj == pytest.approx(ref.rsquared_adj, abs=1e-12)
    assert ours.f_statistic == pytest.approx(ref.f_statistic.stat, abs=1e-9)


@pytest.mark.parametrize("debiased", [False, True])
def test_iv2sls_matches_linearmodels_clustered_one_and_two_way(debiased):
    linearmodels_iv = pytest.importorskip("linearmodels.iv")
    y, exog, endog, instr = _iv_data(seed=13)
    groups = np.repeat(np.arange(10), 10)
    groups2 = np.tile(np.arange(5), 20)
    for cluster_arg, cluster_ref in [
        (groups, groups),
        ([groups, groups2], np.column_stack([groups, groups2])),
    ]:
        ours = IV2SLS(y, exog, endog, instr).fit(
            cov_type="clustered", clusters=cluster_arg, debiased=debiased,
        )
        ref = linearmodels_iv.IV2SLS(y, exog, endog, instr).fit(
            cov_type="clustered", clusters=cluster_ref, debiased=debiased,
        )
        np.testing.assert_allclose(ours.cov, ref.cov, atol=1e-11, rtol=1e-8)
        np.testing.assert_allclose(ours.params, ref.params.to_numpy(), atol=1e-12)
        expected_counts = [10] if np.ndim(cluster_arg) == 1 else [10, 5, 50]
        assert ours.cluster_counts == expected_counts


def test_iv2sls_weights_and_missing_rows_match_linearmodels():
    linearmodels_iv = pytest.importorskip("linearmodels.iv")
    y, exog, endog, instr = _iv_data(seed=14)
    weights = np.linspace(0.5, 2.5, y.shape[0])
    ours = IV2SLS(y, exog, endog, instr, weights=weights).fit(cov_type="robust")
    ref = linearmodels_iv.IV2SLS(y, exog, endog, instr, weights=weights).fit(cov_type="robust")
    np.testing.assert_allclose(ours.params, ref.params.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(ours.cov, ref.cov, atol=1e-11, rtol=1e-8)
    assert ours.rsquared == pytest.approx(ref.rsquared, abs=1e-12)

    y_missing = y.copy()
    y_missing[7] = np.nan
    dropped = IV2SLS(y_missing, exog, endog, instr, missing="drop").fit()
    assert dropped.nobs == y.shape[0] - 1
    assert dropped.model.dropped_rows == [7]
    with pytest.raises(ValueError):
        IV2SLS(y_missing, exog, endog, instr, missing="raise")


@pytest.mark.parametrize("cov_type", ["unadjusted", "robust"])
@pytest.mark.parametrize("debiased", [False, True])
def test_first_stage_diagnostics_match_linearmodels(cov_type, debiased):
    linearmodels_iv = pytest.importorskip("linearmodels.iv")
    y, exog, endog, instr = _iv_data(seed=15)
    weights = np.linspace(0.5, 2.5, y.shape[0])
    for model_weights in (None, weights):
        ours = IV2SLS(y, exog, endog, instr, weights=model_weights).fit(
            cov_type=cov_type, debiased=debiased,
        )
        ref = linearmodels_iv.IV2SLS(y, exog, endog, instr, weights=model_weights).fit(
            cov_type=cov_type, debiased=debiased,
        )
        our_diag = ours.first_stage().diagnostics[0]
        ref_diag = ref.first_stage.diagnostics.iloc[0]
        np.testing.assert_allclose(our_diag["rsquared"], ref_diag["rsquared"], atol=1e-11)
        np.testing.assert_allclose(our_diag["partial.rsquared"], ref_diag["partial.rsquared"], atol=1e-11)
        np.testing.assert_allclose(our_diag["shea.rsquared"], ref_diag["shea.rsquared"], atol=1e-10)
        np.testing.assert_allclose(our_diag["f.stat"], ref_diag["f.stat"], atol=1e-9, rtol=1e-8)


def test_anderson_rubin_test_matches_auxiliary_regression():
    y, exog, endog, instr = _iv_data(seed=16)
    result = IV2SLS(y, exog, endog, instr).fit(cov_type="robust")
    test = result.ar_test(0.0)
    assert test.dist == "chi2"
    assert test.df == instr.shape[1]
    assert 0.0 <= test.pvalue <= 1.0
    # Compute the same quadratic form with the public OLS helper.
    from tbci.empirical import OLS
    aug = np.column_stack([exog, instr])
    aux = OLS(y, aug, add_constant=False).fit(cov_type="HC0", use_t=False)
    b = aux.params[-instr.shape[1]:]
    v = aux.cov[-instr.shape[1]:, -instr.shape[1]:]
    expected = float(b @ np.linalg.inv(v) @ b)
    assert test.stat == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_weak_instrument_summary_and_validation():
    y, exog, endog, instr = _iv_data(seed=17)
    result = IV2SLS(y, exog, endog, instr).fit(cov_type="robust")
    summary = result.weak_instrument_summary()
    assert len(summary) == 1
    assert summary[0]["endogenous"] == "endog1"
    assert summary[0]["f_stat"] >= 0.0
    assert set(summary[0]) >= {"weak", "passes_f_rule", "partial_r2", "shea_r2"}
    with pytest.raises(ValueError):
        IV2SLS(y, exog, endog, None)
    with pytest.raises(ValueError):
        rng = np.random.default_rng(19)
        endog2 = np.column_stack([endog, rng.normal(size=y.shape[0]), rng.normal(size=y.shape[0])])
        IV2SLS(y, exog, endog2, instr)
    with pytest.raises(ValueError):
        IV2SLS(y, exog, endog, instr).fit(cov_type="clustered")
    qr_result = IV2SLS(y, exog, endog, instr).fit(method="qr")
    pinv_result = IV2SLS(y, exog, endog, instr).fit(method="pinv")
    assert qr_result.fit_method == "qr"
    np.testing.assert_allclose(qr_result.params, pinv_result.params, atol=1e-10)
    np.testing.assert_allclose(qr_result.cov, pinv_result.cov, atol=1e-10)
    predicted = IV2SLS(y, exog, endog, instr).fit().predict(
        exog=exog[:4], endog=endog[:4]
    )
    np.testing.assert_allclose(predicted, (np.column_stack([exog, endog]) @ pinv_result.params)[:4], atol=1e-12)
    with pytest.raises(ValueError):
        IV2SLS(y, exog, endog, instr).fit(method="unknown")
    with pytest.raises(ValueError):
        IV2SLS(np.column_stack([y, y]), exog, endog, instr)


def test_rank_deficient_design_is_rejected_explicitly():
    y, exog, endog, instr = _iv_data(seed=18)
    with pytest.raises(ValueError):
        IV2SLS(y, exog, np.column_stack([endog, endog]), instr)
    with pytest.raises(ValueError):
        IV2SLS(y, exog, endog, np.column_stack([instr, instr]))
    assert not column_full_rank(np.column_stack([endog, endog]))