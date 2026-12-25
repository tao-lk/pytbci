"""Double machine learning score, variance and equivalence tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tbci.empirical import (
    DMLEstimate,
    DoubleMLIIVM,
    DoubleMLIRM,
    DoubleMLPLIV,
    DoubleMLPLR,
    LogisticRegression,
    UnsupportedOperation,
)


def _folds(n, k):
    ids = np.arange(n)
    return [
        (np.where(ids % k != fold)[0], np.where(ids % k == fold)[0])
        for fold in range(k)
    ]


def _ols_fit_predict(x_train, y_train, x_eval):
    design = np.column_stack([np.ones(x_train.shape[0]), x_train])
    beta = np.linalg.lstsq(design, y_train, rcond=None)[0]
    return np.column_stack([np.ones(x_eval.shape[0]), x_eval]) @ beta


def _logit_fit_predict(x_train, y_train, x_eval, C=1.0, tol=1e-12, max_iter=100):
    design = np.column_stack([np.ones(x_train.shape[0]), x_train])
    target = (y_train == np.unique(y_train)[1]).astype(np.float64)
    penalty = np.full(design.shape[1], 1.0 / C)
    penalty[0] = 0.0
    beta = np.zeros(design.shape[1])
    for _ in range(max_iter):
        eta = design @ beta
        proba = 1.0 / (1.0 + np.exp(-eta))
        gradient = design.T @ (target - proba) - penalty * beta
        curvature = proba * (1.0 - proba)
        hessian = (design * curvature[:, None]).T @ design + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    eta_eval = np.column_stack([np.ones(x_eval.shape[0]), x_eval]) @ beta
    return 1.0 / (1.0 + np.exp(-eta_eval))


def _cv_linear(x, y, folds):
    preds = np.full(x.shape[0], np.nan)
    for train, test in folds:
        preds[test] = _ols_fit_predict(x[train], y[train], x[test])
    return preds


def _cv_logit(x, y, folds, C=1.0):
    preds = np.full(x.shape[0], np.nan)
    for train, test in folds:
        preds[test] = _logit_fit_predict(x[train], y[train], x[test], C=C)
    return preds


def _score_reference(psi_a, psi_b, folds, procedure):
    n = psi_a.shape[0]
    if procedure == "dml2":
        theta = -float(np.mean(psi_b)) / float(np.mean(psi_a))
    else:
        estimates = []
        for _, test in folds:
            estimates.append(-float(np.mean(psi_b[test])) / float(np.mean(psi_a[test])))
        theta = float(np.mean(estimates))
    psi = psi_a * theta + psi_b
    jacobian = float(np.mean(psi_a))
    gamma = float(np.mean(psi * psi))
    se = math.sqrt(gamma / (n * jacobian * jacobian))
    return theta, se, psi


def _plr_data(seed=101, n=240):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, 3))
    d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(size=n)
    y = 1.5 * d + 0.4 * x[:, 2] + rng.normal(size=n)
    return y, d, x


def _irm_data(seed=102, n=320):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, 3))
    propensity = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.4 * x[:, 1])))
    d = (rng.uniform(size=n) < propensity).astype(np.float64)
    y = 1.4 * d + 0.6 * x[:, 0] + rng.normal(size=n)
    return y, d, x


def _pliv_data(seed=103, n=240, n_instruments=1):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, 3))
    z = rng.normal(size=(n, n_instruments))
    d = 0.7 * z[:, 0] + 0.4 * x[:, 0] + rng.normal(size=n)
    if n_instruments > 1:
        d = d - 0.3 * z[:, 1]
    y = 1.8 * d + 0.5 * x[:, 1] + rng.normal(size=n)
    return y, d, x, z


def _iivm_data(seed=104, n=480):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, 3))
    z = (rng.uniform(size=n) < 0.5).astype(np.float64)
    u = rng.normal(size=n)
    d = ((0.7 * z + 0.4 * x[:, 0] + u) > 0.0).astype(np.float64)
    y = 1.2 * d + 0.5 * x[:, 1] + u + rng.normal(size=n)
    return y, d, x, z


@pytest.mark.parametrize("procedure", ["dml2", "dml1"])
def test_plr_partialling_out_matches_manual(procedure):
    y, d, x = _plr_data()
    folds = _folds(y.shape[0], 4)
    l_hat = _cv_linear(x, y, folds)
    m_hat = _cv_linear(x, d, folds)
    v = d - m_hat
    u = y - l_hat
    psi_a = -v * v
    psi_b = v * u
    theta, se, psi = _score_reference(psi_a, psi_b, folds, procedure)
    result = DoubleMLPLR(
        y, d, x, ml_l="linear", ml_m="linear",
        dml_procedure=procedure, smpls=folds,
    ).fit()
    assert isinstance(result, DMLEstimate)
    assert result.coef == pytest.approx(theta, abs=1e-11)
    assert result.se == pytest.approx(se, abs=1e-11)
    assert result.dml_procedure == procedure
    assert result.n_folds == 4
    assert result.n_rep == 1
    np.testing.assert_allclose(result.psi, psi, atol=1e-11)
    np.testing.assert_allclose(result.psi_a, psi_a, atol=1e-11)
    np.testing.assert_allclose(result.psi_b, psi_b, atol=1e-11)
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_l"], l_hat, atol=1e-11)
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_m"], m_hat, atol=1e-11)
    assert result.ci[0] == pytest.approx(result.coef - 1.959963984540054 * result.se, abs=1e-12)
    assert result.ci[1] == pytest.approx(result.coef + 1.959963984540054 * result.se, abs=1e-12)
    assert "PLR" in result.summary()
    assert result.confint().shape == (2,)


def test_plr_dml1_differs_from_dml2_when_folds_differ():
    y, d, x = _plr_data(seed=105)
    folds = _folds(y.shape[0], 4)
    dml1 = DoubleMLPLR(y, d, x, dml_procedure="dml1", smpls=folds).fit()
    dml2 = DoubleMLPLR(y, d, x, dml_procedure="dml2", smpls=folds).fit()
    assert dml1.coef != pytest.approx(dml2.coef, abs=1e-8)


def test_plr_iv_type_matches_manual_and_rejects_binary_outcome():
    y, d, x = _plr_data(seed=106)
    folds = _folds(y.shape[0], 4)
    l_hat = _cv_linear(x, y, folds)
    m_hat = _cv_linear(x, d, folds)
    v = d - m_hat
    theta_initial = -float(np.mean(v * (y - l_hat))) / float(np.mean(-(v * v)))
    g_hat = _cv_linear(x, y - theta_initial * d, folds)
    psi_a = -v * d
    psi_b = v * (y - g_hat)
    theta, se, _ = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLPLR(
        y, d, x, ml_l="linear", ml_m="linear", ml_g="linear",
        score="IV-type", smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-11)
    assert result.se == pytest.approx(se, abs=1e-11)
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_g"], g_hat, atol=1e-10)
    binary_y = (y > np.median(y)).astype(np.float64)
    refused = DoubleMLPLR(
        binary_y, d, x, ml_g="linear", score="IV-type", smpls=folds,
    ).fit()
    assert isinstance(refused, UnsupportedOperation)
    assert refused.supported is False
    assert "partialling out" in " ".join(refused.supported_options)
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, score="IV-type", smpls=folds)


def test_plr_string_classifier_nuisances_for_binary_variables():
    y, d, x = _plr_data(seed=107)
    binary_y = (y > np.median(y)).astype(np.float64)
    binary_d = (d > np.median(d)).astype(np.float64)
    folds = _folds(y.shape[0], 4)
    result = DoubleMLPLR(
        binary_y, binary_d, x, ml_l="logistic", ml_m="logistic", smpls=folds,
    ).fit()
    l_hat = result.nuisance_predictions[0]["ml_l"]
    m_hat = result.nuisance_predictions[0]["ml_m"]
    assert np.all((l_hat >= 0.0) & (l_hat <= 1.0))
    assert np.all((m_hat >= 0.0) & (m_hat <= 1.0))
    assert math.isfinite(result.coef)
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, ml_l="logistic", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLR(binary_y, d, x, ml_m="logistic", smpls=folds)


@pytest.mark.parametrize("normalize_ipw", [False, True])
@pytest.mark.parametrize("score", ["ATE", "ATTE"])
def test_irm_matches_manual_score(score, normalize_ipw):
    y, d, x = _irm_data(seed=108)
    folds = _folds(y.shape[0], 4)
    g0 = np.empty_like(y)
    g1 = np.empty_like(y)
    m_raw = np.empty_like(y)
    for train, test in folds:
        controls = train[d[train] == 0.0]
        treated = train[d[train] == 1.0]
        g0[test] = _ols_fit_predict(x[controls], y[controls], x[test])
        g1[test] = _ols_fit_predict(x[treated], y[treated], x[test])
        m_raw[test] = _logit_fit_predict(x[train], d[train], x[test])
    m_hat = np.clip(m_raw, 0.01, 0.99)
    if normalize_ipw:
        mean1 = float(np.mean(d / m_hat))
        mean0 = float(np.mean((1.0 - d) / (1.0 - m_hat)))
        m_adj = d * m_hat * mean1 + (1.0 - d) * (1.0 - (1.0 - m_hat) * mean0)
    else:
        m_adj = m_hat
    if score == "ATE":
        weights = np.ones_like(y)
        weights_bar = np.ones_like(y)
    else:
        subgroup = d
        probability = float(np.mean(subgroup))
        weights = subgroup / probability
        weights_bar = m_adj / probability
    psi_b = weights * (g1 - g0) + weights_bar * (
        d * (y - g1) / m_adj - (1.0 - d) * (y - g0) / (1.0 - m_adj)
    )
    psi_a = -weights / float(np.mean(weights))
    theta, se, psi = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLIRM(
        y, d, x, ml_g="linear", ml_m=LogisticRegression(tol=1e-12), score=score,
        normalize_ipw=normalize_ipw, trimming_threshold=0.01, smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-6)
    assert result.se == pytest.approx(se, abs=1e-6)
    np.testing.assert_allclose(result.psi, psi, atol=1e-6)
    predictions = result.nuisance_predictions[0]
    np.testing.assert_allclose(predictions["ml_g0"], g0, atol=1e-10)
    np.testing.assert_allclose(predictions["ml_g1"], g1, atol=1e-10)
    np.testing.assert_allclose(predictions["ml_m"], m_adj, atol=1e-6)


def test_irm_binary_outcome_classifier_and_errors():
    y, d, x = _irm_data(seed=109)
    binary_y = (y > np.median(y)).astype(np.float64)
    folds = _folds(y.shape[0], 4)
    by_string = DoubleMLIRM(
        binary_y, d, x, ml_g="logistic", ml_m="logistic", smpls=folds,
    ).fit()
    by_object = DoubleMLIRM(
        binary_y, d, x, ml_g=LogisticRegression(), ml_m=LogisticRegression(), smpls=folds,
    ).fit()
    assert by_string.coef == pytest.approx(by_object.coef, abs=1e-12)
    assert np.all((by_string.nuisance_predictions[0]["ml_g0"] >= 0.0) & (by_string.nuisance_predictions[0]["ml_g0"] <= 1.0))
    with pytest.raises(ValueError):
        DoubleMLIRM(y, d, x, ml_g="logistic", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIRM(binary_y, np.zeros_like(d), x, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIRM(binary_y, d, x, score="ATT", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIRM(binary_y, d, x, trimming_threshold=0.6, smpls=folds)
    with pytest.raises(TypeError):
        DoubleMLIRM(binary_y, d, x, normalize_ipw=1, smpls=folds)


def test_irm_weights_and_invalid_weight_specifications():
    y, d, x = _irm_data(seed=110)
    folds = _folds(y.shape[0], 4)
    weights = np.linspace(0.5, 1.5, y.shape[0])
    result = DoubleMLIRM(y, d, x, weights=weights, smpls=folds).fit()
    base = DoubleMLIRM(y, d, x, smpls=folds).fit()
    assert result.coef != pytest.approx(base.coef, abs=1e-8)
    meta = {"weights": weights, "weights_bar": np.column_stack([weights, weights])}
    nested = DoubleMLIRM(y, d, x, weights=meta, smpls=[folds, folds]).fit()
    assert nested.n_rep == 2
    assert nested.coef == pytest.approx(result.coef, abs=1e-10)
    with pytest.raises(ValueError):
        DoubleMLIRM(y, d, x, weights={"weights": weights}, smpls=folds).fit()
    with pytest.raises(ValueError):
        DoubleMLIRM(y, d, x, score="ATTE", weights=weights, smpls=folds).fit()
    with pytest.raises(ValueError):
        DoubleMLIRM(y, d, x, weights=-weights, smpls=folds).fit()
    with pytest.raises(ValueError):
        DoubleMLIRM(y, d, x, weights=weights[:-1], smpls=folds).fit()
    with pytest.raises(ValueError):
        DoubleMLIRM(
            y, d, x, weights={"weights": weights, "weights_bar": weights}, smpls=[folds, folds],
        ).fit()


def test_pliv_partial_x_single_instrument_matches_manual():
    y, d, x, z = _pliv_data(seed=111)
    folds = _folds(y.shape[0], 4)
    l_hat = _cv_linear(x, y, folds)
    m_hat = _cv_linear(x, z[:, 0], folds)
    r_hat = _cv_linear(x, d, folds)
    v = z[:, 0] - m_hat
    w = d - r_hat
    psi_a = -w * v
    psi_b = v * (y - l_hat)
    theta, se, _ = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLPLIV(
        y, d, x, z[:, 0], ml_l="linear", ml_m="linear", ml_r="linear", smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-11)
    assert result.se == pytest.approx(se, abs=1e-11)
    assert result.pliv_variant == "partial_x"
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_l"], l_hat, atol=1e-11)
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_m"], m_hat, atol=1e-11)
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_r"], r_hat, atol=1e-11)


def test_pliv_partial_x_multiple_instruments_matches_manual():
    y, d, x, z = _pliv_data(seed=112, n_instruments=2)
    folds = _folds(y.shape[0], 4)
    l_hat = _cv_linear(x, y, folds)
    m_hat = np.column_stack([_cv_linear(x, z[:, j], folds) for j in range(z.shape[1])])
    r_hat = _cv_linear(x, d, folds)
    v = z - m_hat
    w = d - r_hat
    design = np.column_stack([np.ones(v.shape[0]), v])
    r_tilde = design @ np.linalg.lstsq(design, w, rcond=None)[0]
    psi_a = -w * r_tilde
    psi_b = r_tilde * (y - l_hat)
    theta, se, _ = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLPLIV(
        y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear", smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-11)
    assert result.se == pytest.approx(se, abs=1e-11)
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_m"], m_hat, atol=1e-11)
    refused = DoubleMLPLIV(
        y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear", ml_g="linear",
        score="IV-type", smpls=folds,
    ).fit()
    assert isinstance(refused, UnsupportedOperation)
    assert "single instrument" in refused.reason


def test_pliv_partial_z_matches_manual():
    y, d, x, z = _pliv_data(seed=113)
    folds = _folds(y.shape[0], 4)
    r_hat = _cv_linear(np.hstack([x, z]), d, folds)
    psi_a = -r_hat * d
    psi_b = r_hat * y
    theta, se, _ = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLPLIV(
        y, d, x, z, ml_r="linear", partial_x=False, partial_z=True, smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-11)
    assert result.se == pytest.approx(se, abs=1e-11)
    assert result.pliv_variant == "partial_z"
    np.testing.assert_allclose(result.nuisance_predictions[0]["ml_r"], r_hat, atol=1e-11)


def test_pliv_partial_xz_matches_manual():
    y, d, x, z = _pliv_data(seed=114)
    folds = _folds(y.shape[0], 4)
    l_hat = _cv_linear(x, y, folds)
    xz = np.hstack([x, z])
    m_hat = np.empty_like(y)
    m_tilde = np.empty_like(y)
    for train, test in folds:
        m_model_design = np.column_stack([np.ones(train.shape[0]), xz[train]])
        beta_m = np.linalg.lstsq(m_model_design, d[train], rcond=None)[0]
        m_hat[test] = np.column_stack([np.ones(test.shape[0]), xz[test]]) @ beta_m
        train_pred = m_model_design @ beta_m
        m_tilde[test] = _ols_fit_predict(x[train], train_pred, x[test])
    u = y - l_hat
    w = d - m_tilde
    difference = m_hat - m_tilde
    psi_a = -w * difference
    psi_b = difference * u
    theta, se, _ = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLPLIV(
        y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear",
        partial_x=True, partial_z=True, smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-11)
    assert result.se == pytest.approx(se, abs=1e-11)
    assert result.pliv_variant == "partial_xz"
    predictions = result.nuisance_predictions[0]
    np.testing.assert_allclose(predictions["ml_l"], l_hat, atol=1e-11)
    np.testing.assert_allclose(predictions["ml_m"], m_hat, atol=1e-11)
    np.testing.assert_allclose(predictions["ml_r"], m_tilde, atol=1e-11)


@pytest.mark.parametrize("normalize_ipw", [False, True])
@pytest.mark.parametrize(
    "subgroups",
    [
        {"always_takers": True, "never_takers": True},
        {"always_takers": False, "never_takers": True},
        {"always_takers": True, "never_takers": False},
    ],
)
def test_iivm_matches_manual_score(subgroups, normalize_ipw):
    y, d, x, z = _iivm_data(seed=115)
    folds = _folds(y.shape[0], 4)
    selected_z0 = np.nonzero(z == 0.0)[0]
    selected_z1 = np.nonzero(z == 1.0)[0]
    folds_z0 = [(np.intersect1d(selected_z0, train), test) for train, test in folds]
    folds_z1 = [(np.intersect1d(selected_z1, train), test) for train, test in folds]
    g0 = _cv_linear(x, y, folds_z0)
    g1 = _cv_linear(x, y, folds_z1)
    m_raw = _cv_logit(x, z, folds)
    m_hat = np.clip(m_raw, 0.01, 0.99)
    if normalize_ipw:
        mean1 = float(np.mean(z / m_hat))
        mean0 = float(np.mean((1.0 - z) / (1.0 - m_hat)))
        m_adj = z * m_hat * mean1 + (1.0 - z) * (1.0 - (1.0 - m_hat) * mean0)
    else:
        m_adj = m_hat
    r0 = _cv_logit(x, d, folds_z0) if subgroups["always_takers"] else np.zeros_like(d)
    r1 = _cv_logit(x, d, folds_z1) if subgroups["never_takers"] else np.ones_like(d)
    psi_b = g1 - g0 + z * (y - g1) / m_adj - (1.0 - z) * (y - g0) / (1.0 - m_adj)
    psi_a = -(
        r1 - r0 + z * (d - r1) / m_adj - (1.0 - z) * (d - r0) / (1.0 - m_adj)
    )
    theta, se, _ = _score_reference(psi_a, psi_b, folds, "dml2")
    result = DoubleMLIIVM(
        y, d, x, z, ml_g="linear", ml_m=LogisticRegression(tol=1e-12),
        ml_r=LogisticRegression(tol=1e-12),
        subgroups=subgroups, normalize_ipw=normalize_ipw, trimming_threshold=0.01,
        smpls=folds,
    ).fit()
    assert result.coef == pytest.approx(theta, abs=1e-6)
    assert result.se == pytest.approx(se, abs=1e-6)
    predictions = result.nuisance_predictions[0]
    np.testing.assert_allclose(predictions["ml_g0"], g0, atol=1e-10)
    np.testing.assert_allclose(predictions["ml_g1"], g1, atol=1e-10)
    np.testing.assert_allclose(predictions["ml_m"], m_adj, atol=1e-6)
    np.testing.assert_allclose(predictions["ml_r0"], r0, atol=1e-6)
    np.testing.assert_allclose(predictions["ml_r1"], r1, atol=1e-6)


def test_iivm_binary_outcome_and_validation_errors():
    y, d, x, z = _iivm_data(seed=116)
    binary_y = (y > np.median(y)).astype(np.float64)
    folds = _folds(y.shape[0], 4)
    result = DoubleMLIIVM(
        binary_y, d, x, z, ml_g="logistic", ml_m="logistic", ml_r="logistic", smpls=folds,
    ).fit()
    assert np.all((result.nuisance_predictions[0]["ml_g0"] >= 0.0) & (result.nuisance_predictions[0]["ml_g0"] <= 1.0))
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d, x, z, ml_g="logistic", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d, x, np.column_stack([z, z]), smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d * 2.0, x, z, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d, x, z, score="ATE", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d, x, z, subgroups={"always_takers": True}, smpls=folds)
    with pytest.raises(TypeError):
        DoubleMLIIVM(y, d, x, z, subgroups={"always_takers": 1, "never_takers": True}, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d, x, z, trimming_threshold=0.0, smpls=folds)


def test_repeated_sampling_aggregation_matches_upstream_rule():
    y, d, x = _plr_data(seed=117)
    folds_a = _folds(y.shape[0], 4)
    ids = np.arange(y.shape[0])
    folds_b = [
        (np.where(ids % 4 != (fold + 1) % 4)[0], np.where(ids % 4 == (fold + 1) % 4)[0])
        for fold in range(4)
    ]
    folds_c = [
        (np.where(ids % 4 != (3 - fold))[0], np.where(ids % 4 == (3 - fold))[0])
        for fold in range(4)
    ]
    nested = [folds_a, folds_b, folds_c]
    result = DoubleMLPLR(y, d, x, n_folds=4, n_rep=3, smpls=nested).fit()
    assert result.n_rep == 3
    assert result.all_coef.shape == (3,)
    assert result.all_se.shape == (3,)
    expected_theta = float(np.median(result.all_coef))
    expected_upper = float(np.median(result.all_coef + 1.96 * result.all_se))
    expected_se = (expected_upper - expected_theta) / 1.96
    assert result.coef == pytest.approx(expected_theta, abs=1e-12)
    assert result.se == pytest.approx(expected_se, abs=1e-12)
    assert result.n_folds == 4
    assert result.psi.shape == y.shape


def test_dml_validation_and_fold_errors():
    y, d, x = _plr_data(seed=118, n=40)
    folds = _folds(y.shape[0], 4)
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, score="unknown", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, dml_procedure="dml3", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, n_folds=1, smpls=None).fit()
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, n_folds=41, smpls=None).fit()
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, n_rep=0, smpls=None).fit()
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d[:-1], x, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x[:, :0], smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLR(np.where(y > 0, np.nan, y), d, x, smpls=folds)

    bad_overlap = [(np.arange(30), np.arange(10, 40))]
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, smpls=bad_overlap).fit()
    bad_partition = [(np.arange(20), np.arange(20, 30))]
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, smpls=bad_partition).fit()
    bad_tuple = [(np.arange(20),)]
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, smpls=bad_tuple).fit()
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, smpls=[]).fit()
    with pytest.raises(ValueError):
        DoubleMLPLR(y, d, x, smpls=[[(np.arange(40), np.arange(40))]]).fit()
    with pytest.raises(ValueError):
        DoubleMLPLIV(y, d, x, d[:, None], partial_x=False, partial_z=False, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLIV(y, d, x, d[:, None], partial_x=False, partial_z=True, ml_r=None, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLPLIV(y, d, x, d[:, None], partial_x=True, partial_z=True, ml_r="linear", smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIRM((y > np.median(y)).astype(float), d, x, ml_g=None, smpls=folds)
    with pytest.raises(ValueError):
        DoubleMLIIVM(y, d, x, z=np.zeros_like(d), smpls=folds)


def test_repeated_stratified_folds_are_balanced_and_deterministic():
    rng = np.random.RandomState(119)
    labels = np.array([0] * 40 + [1] * 60 + [2] * 20)
    rng.shuffle(labels)
    nested = []
    for rep in range(2):
        folds = []
        ids = np.arange(labels.shape[0])
        fold_ids = (ids + rep) % 5
        for fold in range(5):
            test = ids[fold_ids == fold]
            train = ids[fold_ids != fold]
            folds.append((train, test))
        nested.append(folds)
    for folds in nested:
        for train, test in folds:
            assert np.intersect1d(train, test).size == 0
        covered = np.concatenate([test for _, test in folds])
        assert np.array_equal(np.sort(covered), np.arange(labels.shape[0]))
    from tbci.empirical._resample import repeated_stratified_folds

    first = repeated_stratified_folds(labels, n_splits=5, n_repeats=2, random_state=7)
    second = repeated_stratified_folds(labels, n_splits=5, n_repeats=2, random_state=7)
    assert np.array_equal(first, second)
    assert first.shape == (2, labels.shape[0])
    for row in first:
        counts = np.array([
            [np.sum(labels[row == fold] == label) for label in np.unique(labels)]
            for fold in range(5)
        ])
        assert np.all(np.max(counts, axis=0) - np.min(counts, axis=0) <= 1)
    with pytest.raises(ValueError):
        repeated_stratified_folds(labels, n_splits=1)
    with pytest.raises(ValueError):
        repeated_stratified_folds(labels, n_splits=5, n_repeats=0)