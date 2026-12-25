import math
import numpy as np
import pytest

from tbci.empirical.matching import (
    aipw,
    fit_logit,
    fit_probit,
    ipw,
    nearest_neighbor_match,
    propensity_score,
    ps_weights,
    standardized_mean_differences,
)
from tbci.empirical import UnsupportedOperation


def _binary_data(seed=31, n=400):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(0.4 + 0.8 * x1 - 0.5 * x2)))
    d = rng.binomial(1, p).astype(np.float64)
    y0 = 1.0 + 1.2 * x1 - 0.3 * x2 + rng.normal(size=n)
    y1 = y0 + 0.7 + 0.2 * x1
    y = np.where(d == 1.0, y1, y0)
    x = np.column_stack([x1, x2])
    return y, d, x, p


def test_logit_propensity_matches_statsmodels():
    statsmodels = pytest.importorskip("statsmodels.api")
    y, d, x, _ = _binary_data(seed=32, n=300)
    ours = propensity_score(x, d)
    results = statsmodels.Logit(d, statsmodels.add_constant(x)).fit(disp=0, method="newton", maxiter=100, tol=1e-12)
    np.testing.assert_allclose(ours.params, results.params, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(ours.scores, results.predict(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(ours.cov, results.cov_params(), rtol=1e-6, atol=1e-8)
    assert ours.converged
    assert ours.omitted == []
    assert ours.names == ["const", "x1", "x2"]


def test_logit_omits_collinear_and_constant_columns():
    y, d, x, _ = _binary_data(seed=33, n=250)
    design = np.column_stack([x[:, 0], np.ones(x.shape[0]), 2.0 * x[:, 0], np.zeros(x.shape[0])])
    fit = fit_logit(design, d)
    assert fit["omitted"] == [1, 2, 3]
    np.testing.assert_allclose(fit["beta"][2:], 0.0)
    # Score is identical whether a redundant column is included or not.
    reduced = fit_logit(design[:, [0]], d)
    np.testing.assert_allclose(fit["fitted"], reduced["fitted"], rtol=1e-10, atol=1e-12)


def test_ps_weights_all_estimands_and_truncation():
    e = np.array([0.2, 0.4, 0.7, 0.9])
    t = np.array([1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(ps_weights(e, t, estimand="ATE"), [1 / 0.2, 1 / 0.4, 1 / 0.3, 1 / 0.1])
    np.testing.assert_allclose(ps_weights(e, t, estimand="ATT"), [1.0, 1.0, 0.7 / 0.3, 0.9 / 0.1])
    np.testing.assert_allclose(ps_weights(e, t, estimand="ATC"), [0.8 / 0.2, 0.6 / 0.4, 1.0, 1.0])
    np.testing.assert_allclose(ps_weights(e, t, estimand="ATO"), [0.8, 0.6, 0.7, 0.9])
    np.testing.assert_allclose(ps_weights(e, t, estimand="ATM"), [0.2 / 0.2, 0.4 / 0.4, 0.3 / 0.3, 0.1 / 0.1])
    stabilized = ps_weights(e, t, estimand="ATE", stabilize=True)
    p = 0.5
    np.testing.assert_allclose(stabilized, [p / 0.2, p / 0.4, (1 - p) / 0.3, (1 - p) / 0.1])
    clipped = ps_weights(e, t, estimand="ATE", truncate=(0.25, 0.8))
    np.testing.assert_allclose(clipped, [1 / 0.25, 1 / 0.4, 1 / 0.3, 1 / 0.2])
    with pytest.raises(ValueError):
        ps_weights(e, t, estimand="ATT", stabilize=True)
    with pytest.raises(ValueError):
        ps_weights(np.array([0.0, 0.5, 0.5, 0.9]), t)
    with pytest.raises(ValueError):
        ps_weights(e, t, truncate=0.5)


def test_ipw_ate_and_att_match_manual_formulas():
    y, d, x, _ = _binary_data(seed=34, n=350)
    e = propensity_score(x, d).scores
    result = ipw(y, d, e, estimand="ATE")
    w = np.where(d == 1.0, 1.0 / e, 1.0 / (1.0 - e))
    treated = d == 1.0
    manual = np.sum(w[treated] * y[treated]) / np.sum(w[treated]) - np.sum(w[~treated] * y[~treated]) / np.sum(w[~treated])
    assert result.estimate == pytest.approx(manual, rel=1e-12)
    manual_psi = (
        treated * w * (y - np.sum(w[treated] * y[treated]) / np.sum(w[treated])) / np.sum(w[treated])
        - (~treated) * w * (y - np.sum(w[~treated] * y[~treated]) / np.sum(w[~treated])) / np.sum(w[~treated])
    )
    assert result.se == pytest.approx(math.sqrt(np.var(manual_psi, ddof=1) / y.shape[0]), rel=1e-12)
    att = ipw(y, d, e, estimand="ATT")
    w_att = np.where(d == 1.0, 1.0, e / (1.0 - e))
    manual_att = np.mean(y[treated]) - np.sum(w_att[~treated] * y[~treated]) / np.sum(w_att[~treated])
    assert att.estimate == pytest.approx(manual_att, rel=1e-12)
    assert 0.0 <= att.pvalue <= 1.0


def test_aipw_no_cross_fit_matches_manual_and_influence():
    y, d, x, _ = _binary_data(seed=35, n=450)
    result = aipw(y, d, x, estimand="ATE", cross_fit=False, trim=0.0)
    fit = propensity_score(x, d)
    e = fit.scores
    treated = d == 1.0
    mu1 = np.empty_like(y)
    mu0 = np.empty_like(y)
    for arm, target in ((1.0, mu1), (0.0, mu0)):
        design = np.column_stack([np.ones(y.shape[0]), x])
        beta = np.linalg.lstsq(design[treated if arm == 1.0 else ~treated], y[treated if arm == 1.0 else ~treated], rcond=None)[0]
        target[:] = design @ beta
    phi1 = mu1 + d * (y - mu1) / e
    phi0 = mu0 + (1.0 - d) * (y - mu0) / (1.0 - e)
    psi = phi1 - phi0
    assert result.estimate == pytest.approx(float(np.mean(psi)), rel=1e-12)
    assert result.se == pytest.approx(math.sqrt(np.var(psi, ddof=1) / y.shape[0]), rel=1e-12)
    assert result.n_folds == 1
    assert result.n_clipped == 0
    np.testing.assert_allclose(result.propensity, e, rtol=1e-10)
    np.testing.assert_allclose(result.mu0, mu0, rtol=1e-10)
    np.testing.assert_allclose(result.mu1, mu1, rtol=1e-10)
    ci = result.conf_int()
    assert ci[0] == pytest.approx(result.estimate - 1.959963984540054 * result.se, rel=1e-10)
    assert ci[1] == pytest.approx(result.estimate + 1.959963984540054 * result.se, rel=1e-10)


def test_aipw_att_and_cross_fit_fold_assignment_match_definition():
    y, d, x, _ = _binary_data(seed=36, n=500)
    att = aipw(y, d, x, estimand="ATT", cross_fit=False, trim=0.0)
    fit = propensity_score(x, d)
    e = fit.scores
    treated = d == 1.0
    design = np.column_stack([np.ones(y.shape[0]), x])
    mu0 = design @ np.linalg.lstsq(design[~treated], y[~treated], rcond=None)[0]
    p_t = float(np.mean(d))
    psi = d * (y - mu0) / p_t - (1.0 - d) * e * (y - mu0) / ((1.0 - e) * p_t)
    centered = psi - float(np.mean(psi)) * d / p_t
    assert att.estimate == pytest.approx(float(np.mean(psi)), rel=1e-12)
    assert att.se == pytest.approx(math.sqrt(np.var(centered, ddof=1) / y.shape[0]), rel=1e-12)

    cross = aipw(y, d, x, estimand="ATE", cross_fit=True, n_folds=4, seed=123, trim=0.0)
    expected_folds = np.random.default_rng(123).choice(4, size=y.shape[0])
    np.testing.assert_array_equal(cross.fold_ids, expected_folds)
    assert cross.n_folds == 4
    assert np.all((cross.propensity > 0.0) & (cross.propensity < 1.0))
    assert 0.0 <= cross.pvalue <= 1.0


def test_aipw_trimming_records_clipped_scores():
    y, d, x, _ = _binary_data(seed=37, n=300)
    result = aipw(y, d, x, cross_fit=False, trim=(0.1, 0.9))
    assert np.all(result.propensity >= 0.1)
    assert np.all(result.propensity <= 0.9)
    assert result.n_clipped >= 0
    with pytest.raises(ValueError):
        aipw(y, d, x, estimand="ATC")
    y_binary = (y > np.median(y)).astype(np.float64)
    logit = aipw(y_binary, d, x, outcome_model="logit", cross_fit=False)
    assert logit.extras["outcome_model"] == "logit"
    assert np.all((logit.mu1 >= 0.0) & (logit.mu1 <= 1.0))
    probit = aipw(
        y_binary, d, x, outcome_model="probit", ps_model="probit", cross_fit=False
    )
    assert probit.extras["ps_model"] == "probit"
    assert np.all((probit.propensity > 0.0) & (probit.propensity < 1.0))
    poisson = aipw(
        np.maximum(y, 0.0), d, x, outcome_model="poisson", cross_fit=False
    )
    assert np.all(poisson.mu1 >= 0.0)
    refused = aipw(y, d, x, ps_model="cloglog")
    assert isinstance(refused, UnsupportedOperation)
    assert refused.supported is False
    assert "logit" in refused.to_dict()["supported_options"]


def test_standardized_differences_and_nearest_neighbor_matching():
    y, d, x, _ = _binary_data(seed=38, n=300)
    smd = standardized_mean_differences(x, d)
    treated = d == 1.0
    for j in range(2):
        mt, mc = x[treated, j].mean(), x[~treated, j].mean()
        sdp = math.sqrt((x[treated, j].var(ddof=1) + x[~treated, j].var(ddof=1)) / 2.0)
        assert smd[j] == pytest.approx((mt - mc) / sdp, rel=1e-12)
    score = propensity_score(x, d).scores
    result = nearest_neighbor_match(y, d, score, k=1, replace=True, covariates=x)
    assert result.n_matched == int(treated.sum())
    assert result.n_dropped == 0
    # Verify every selected control minimizes the propensity distance.
    controls = np.flatnonzero(~treated)
    for t_idx, c_idx in zip(result.matched_treated, result.matched_control):
        dists = np.abs(score[controls] - score[t_idx])
        best = controls[np.lexsort((controls, dists))[0]]
        assert c_idx == best
    assert result.estimate == pytest.approx(np.mean(y[result.matched_treated] - y[result.matched_control]))
    assert result.se == pytest.approx(
        np.std(y[result.matched_treated] - y[result.matched_control], ddof=1) / math.sqrt(result.n_matched)
    )


def test_matching_without_replacement_caliper_exact_and_k():
    y = np.array([10.0, 11.0, 20.0, 21.0, 100.0, 101.0])
    d = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    score = np.array([0.10, 0.12, 0.70, 0.11, 0.69, 0.90])
    exact = np.array([1, 1, 1, 1, 1, 1])
    result = nearest_neighbor_match(y, d, score, k=1, caliper=0.05, replace=False, exact=exact)
    assert result.matched_control.tolist() == [3, 4]
    assert result.matched_treated.tolist() == [0, 2]
    assert result.n_dropped == 1
    result_k = nearest_neighbor_match(y, d, score, k=2, replace=True)
    assert result_k.matched_control.tolist() == [3, 4, 3, 4, 4, 5]
    assert result_k.n_matched == 3
    expected = np.mean([
        y[0] - np.mean([y[3], y[4]]),
        y[1] - np.mean([y[3], y[4]]),
        y[2] - np.mean([y[4], y[5]]),
    ])
    assert result_k.estimate == pytest.approx(expected)
    with pytest.raises(ValueError):
        nearest_neighbor_match(y, d, score, k=0)
    with pytest.raises(ValueError):
        nearest_neighbor_match(y, d, score, k=2, caliper=0.001, replace=True)