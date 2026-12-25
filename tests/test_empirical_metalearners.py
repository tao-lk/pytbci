"""Meta-learner formula, encoding and boundary tests."""

from __future__ import annotations

import numpy as np
import pytest

from tbci.empirical import (
    DRLearner,
    LinearRegression,
    LogisticRegression,
    Ridge,
    SLearner,
    TLearner,
    UnsupportedOperation,
    XLearner,
)


def _folds(n, k):
    ids = np.arange(n)
    return [
        (np.where(ids % k != fold)[0], np.where(ids % k == fold)[0])
        for fold in range(k)
    ]


def _ols_fit(x, y):
    design = np.column_stack([np.ones(x.shape[0]), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def _ols_predict(beta, x):
    return np.column_stack([np.ones(x.shape[0]), x]) @ beta


def _ols_fit_predict(x_train, y_train, x_eval):
    return _ols_predict(_ols_fit(x_train, y_train), x_eval)


def _logit_proba(x_train, y_train, x_eval, C=1.0, tol=1e-13, max_iter=100):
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
        if 0.5 * float(gradient @ step) <= tol:
            break
    return 1.0 / (1.0 + np.exp(-_ols_predict(beta, x_eval)))


def _meta_data(seed=201, n=300):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, 3))
    propensity = 1.0 / (1.0 + np.exp(-(0.3 * x[:, 0] - 0.2 * x[:, 1])))
    t = (rng.uniform(size=n) < propensity).astype(np.float64)
    y = 1.5 * t + 0.8 * x[:, 0] + 0.4 * t * x[:, 0] + rng.normal(size=n)
    x_test = rng.normal(size=(25, 3))
    return y, t, x, x_test


def test_t_learner_matches_manual_arm_regressions():
    y, t, x, x_test = _meta_data(seed=202)
    model = TLearner(models=LinearRegression()).fit(y, t, x)
    beta0 = _ols_fit(x[t == 0.0], y[t == 0.0])
    beta1 = _ols_fit(x[t == 1.0], y[t == 1.0])
    expected = _ols_predict(beta1, x_test) - _ols_predict(beta0, x_test)
    np.testing.assert_allclose(model.effect(x_test), expected, atol=1e-11)
    np.testing.assert_allclose(model.predict(x_test), expected, atol=1e-11)
    assert model.ate(x_test) == pytest.approx(float(np.mean(expected)), abs=1e-11)
    np.testing.assert_allclose(model.effect(), model.effect(x), atol=1e-12)
    assert model.ate() == pytest.approx(float(np.mean(model.effect(x))), abs=1e-12)
    assert model.n_features_in_ == 3
    assert len(model.models_) == 2


def test_s_learner_matches_manual_interaction_design():
    y, t, x, x_test = _meta_data(seed=203)
    model = SLearner(overall_model=LinearRegression()).fit(y, t, x)
    design = np.column_stack([x, 1.0 - t, t])
    beta = _ols_fit(design, y)
    treated = np.column_stack([x_test, np.zeros(x_test.shape[0]), np.ones(x_test.shape[0])])
    control = np.column_stack([x_test, np.ones(x_test.shape[0]), np.zeros(x_test.shape[0])])
    expected = _ols_predict(beta, treated) - _ols_predict(beta, control)
    np.testing.assert_allclose(model.effect(x_test), expected, atol=1e-11)
    assert model.ate(x_test) == pytest.approx(float(np.mean(expected)), abs=1e-11)

    no_x = SLearner().fit(y, t)
    design0 = np.column_stack([np.zeros(y.shape[0]), 1.0 - t, t])
    beta0 = _ols_fit(design0, y)
    zeros = np.zeros(y.shape[0])
    expected0 = (
        _ols_predict(beta0, np.column_stack([zeros, zeros, np.ones(y.shape[0])]))
        - _ols_predict(beta0, np.column_stack([zeros, np.ones(y.shape[0]), zeros]))
    )
    np.testing.assert_allclose(no_x.effect(), expected0, atol=1e-11)
    with pytest.raises(ValueError):
        no_x.effect(np.ones((4, 2)))


def test_x_learner_matches_econml_formula():
    y, t, x, x_test = _meta_data(seed=204)
    model = XLearner(
        models=LinearRegression(),
        cate_models=LinearRegression(),
        propensity_model=LogisticRegression(tol=1e-12),
    ).fit(y, t, x)
    control = t == 0.0
    treated = t == 1.0
    beta0 = _ols_fit(x[control], y[control])
    beta1 = _ols_fit(x[treated], y[treated])
    tau0_beta = _ols_fit(x[control], _ols_predict(beta1, x[control]) - y[control])
    tau1_beta = _ols_fit(x[treated], y[treated] - _ols_predict(beta0, x[treated]))
    x_concat = np.concatenate([x[control], x[treated]], axis=0)
    t_concat = np.concatenate([t[control], t[treated]], axis=0)
    propensity = _logit_proba(x_concat, t_concat, x_test)
    expected = (
        propensity * _ols_predict(tau0_beta, x_test)
        + (1.0 - propensity) * _ols_predict(tau1_beta, x_test)
    )
    np.testing.assert_allclose(model.effect(x_test), expected, atol=1e-8)
    assert model.ate(x_test) == pytest.approx(float(np.mean(expected)), abs=1e-8)
    assert len(model.cate_controls_models) == 1
    assert len(model.cate_treated_models) == 1
    assert len(model.propensity_models) == 1


def test_dr_learner_matches_manual_crossfit():
    y, t, x, x_test = _meta_data(seed=205)
    folds = _folds(y.shape[0], 3)
    model = DRLearner(
        model_propensity=LogisticRegression(tol=1e-12),
        model_regression=LinearRegression(),
        model_final=LinearRegression(),
        smpls=folds,
        min_propensity=1e-6,
    ).fit(y, t, x)
    raw = np.empty_like(y)
    mu0 = np.empty_like(y)
    mu1 = np.empty_like(y)
    for train, test in folds:
        raw[test] = _logit_proba(x[train], t[train], x[test])
        regression_design = np.column_stack([x[train], t[train]])
        beta = _ols_fit(regression_design, y[train])
        mu0[test] = _ols_predict(beta, np.column_stack([x[test], np.zeros(test.shape[0])]))
        mu1[test] = _ols_predict(beta, np.column_stack([x[test], np.ones(test.shape[0])]))
    propensity = np.clip(raw, 1e-6, 1.0 - 1e-6)
    pseudo = (
        mu1 + t * (y - mu1) / propensity
        - mu0 - (1.0 - t) * (y - mu0) / (1.0 - propensity)
    )
    final_beta = _ols_fit(x, pseudo)
    expected = _ols_predict(final_beta, x_test)
    np.testing.assert_allclose(model.propensity_, propensity, atol=1e-11)
    np.testing.assert_allclose(model.propensity_raw_, raw, atol=1e-11)
    np.testing.assert_allclose(model.mu0_, mu0, atol=1e-11)
    np.testing.assert_allclose(model.mu1_, mu1, atol=1e-11)
    np.testing.assert_allclose(model.pseudo_outcomes_, pseudo, atol=1e-7)
    np.testing.assert_allclose(model.effect(x_test), expected, atol=1e-7)
    assert model.ate(x_test) == pytest.approx(float(np.mean(expected)), abs=1e-7)
    assert model.n_samples_original_ == y.shape[0]
    assert model.n_samples_trimmed_ == 0
    np.testing.assert_allclose(model.nuisance_predictions_["ml_g0"], mu0, atol=1e-11)
    np.testing.assert_allclose(model.nuisance_predictions_["ml_g1"], mu1, atol=1e-11)
    np.testing.assert_allclose(model.nuisance_predictions_["ml_m"], propensity, atol=1e-11)
    assert model.trim_mask_.dtype == bool
    assert np.all(model.trim_mask_)


def test_dr_learner_trimming_and_min_propensity():
    y, t, x, x_test = _meta_data(seed=206)
    folds = _folds(y.shape[0], 3)
    model = DRLearner(
        model_propensity=LogisticRegression(tol=1e-12),
        trimming_threshold=0.2,
        min_propensity=0.05,
        smpls=folds,
    ).fit(y, t, x)
    keep = (model.propensity_raw_ >= 0.2) & (model.propensity_raw_ <= 0.8)
    np.testing.assert_array_equal(model.trim_mask_, keep)
    assert model.n_samples_trimmed_ == int(np.sum(~keep))
    assert model.n_samples_original_ == y.shape[0]
    assert model.effect(x_test).shape == (x_test.shape[0],)
    assert np.all((model.propensity_ >= 0.05) & (model.propensity_ <= 0.95))
    auto = DRLearner(
        model_propensity=LogisticRegression(tol=1e-12),
        trimming_threshold="auto",
        min_propensity=0.05,
        smpls=folds,
    ).fit(y, t, x)
    prop_sorted = np.sort(model.propensity_raw_ * (1.0 - model.propensity_raw_))[::-1]
    inv = 1.0 / (prop_sorted + (prop_sorted == 0.0))
    cum_avg = np.cumsum(inv) / np.arange(1, prop_sorted.size + 1)
    index = prop_sorted.size - 1
    for position in range(prop_sorted.size):
        if prop_sorted[position] == 0.0:
            index = prop_sorted.size - 1
            break
        if inv[position] >= 2.0 * cum_avg[position]:
            index = position
            break
    expected_threshold = max(
        0.0, 0.5 - np.sqrt(max(0.0, 0.25 - prop_sorted[index])) - 1e-10
    )
    expected_keep = (
        (model.propensity_raw_ >= expected_threshold)
        & (model.propensity_raw_ <= 1.0 - expected_threshold)
    )
    assert auto.trimming_threshold_ == pytest.approx(expected_threshold, abs=1e-12)
    np.testing.assert_array_equal(auto.trim_mask_, expected_keep)
    assert auto.n_samples_trimmed_ == int(np.sum(~expected_keep))
    assert auto.effect(x_test).shape == (x_test.shape[0],)
    with pytest.raises(ValueError):
        DRLearner(trimming_threshold=0.6).fit(y, t, x)
    with pytest.raises(ValueError):
        DRLearner(min_propensity=0.0).fit(y, t, x)
    with pytest.raises(ValueError):
        DRLearner(min_propensity=0.6).fit(y, t, x)
    with pytest.raises(TypeError):
        DRLearner(trimming_threshold=True).fit(y, t, x)


def test_meta_learner_default_numpy_learners_and_reproducibility():
    y, t, x, x_test = _meta_data(seed=207)
    for cls in (TLearner, SLearner, XLearner, DRLearner):
        first = cls(random_state=9).fit(y, t, x) if cls is DRLearner else cls().fit(y, t, x)
        value = first.effect(x_test)
        assert value.shape == (x_test.shape[0],)
        assert np.all(np.isfinite(value))
        if cls is DRLearner:
            second = cls(random_state=9).fit(y, t, x)
            np.testing.assert_allclose(first.effect(x_test), second.effect(x_test), atol=1e-12)
            assert first.n_folds == 2
    dr = DRLearner(random_state=9).fit(y, t, x)
    assert dr.model_final_ is not None
    np.testing.assert_allclose(dr.predict(x_test), dr.effect(x_test), atol=1e-12)
    assert dr.model_final_.coef_.ravel().shape == (x.shape[1],)


def test_treatment_encoding_accepts_two_arbitrary_labels():
    y, t, x, x_test = _meta_data(seed=208)
    encoded = np.where(t == 1.0, 2.0, -1.0)
    first = TLearner().fit(y, encoded, x)
    second = TLearner().fit(y, t, x)
    np.testing.assert_allclose(first.effect(x_test), second.effect(x_test), atol=1e-12)
    assert list(first.classes_) == [-1.0, 2.0]


def test_meta_learner_validation_errors():
    y, t, x, x_test = _meta_data(seed=209)
    single_refusal = TLearner().fit(y, np.ones_like(t), x)
    assert isinstance(single_refusal, UnsupportedOperation)
    assert single_refusal.supported is False
    assert "two" in single_refusal.reason
    assert isinstance(single_refusal.effect(x_test), UnsupportedOperation)
    multi_refusal = TLearner().fit(y, np.arange(y.shape[0]) % 3, x)
    assert isinstance(multi_refusal, UnsupportedOperation)
    assert multi_refusal.to_dict()["status"] == "unsupported"
    with pytest.raises(ValueError):
        TLearner().fit(y, t, x[:-1])
    with pytest.raises(ValueError):
        TLearner().fit(np.column_stack([y, y]), t, x)
    with pytest.raises(ValueError):
        TLearner().fit(np.where(y > 0, np.nan, y), t, x)
    with pytest.raises(ValueError):
        TLearner().fit(y, np.where(t > 0, np.nan, t), x)
    with pytest.raises(ValueError):
        TLearner().fit(y, t, np.where(x > 2, np.nan, x))
    model = TLearner().fit(y, t, x)
    with pytest.raises(ValueError):
        model.effect(x_test[:, :2])
    with pytest.raises(ValueError):
        TLearner(models=LogisticRegression()).fit(y, t, x)
    with pytest.raises(ValueError):
        SLearner(overall_model=LogisticRegression()).fit(y, t, x)
    with pytest.raises(ValueError):
        TLearner(models=[LinearRegression()]).fit(y, t, x)
    with pytest.raises(ValueError):
        XLearner(cate_models=[LinearRegression()]).fit(y, t, x)
    with pytest.raises(ValueError):
        TLearner(models="unknown").fit(y, t, x)
    with pytest.raises(ValueError):
        XLearner(propensity_model="linear").fit(y, t, x)
    with pytest.raises(ValueError):
        DRLearner(model_final=LogisticRegression()).fit(y, t, x)

    single = np.ones_like(t)
    single[0] = 0.0
    with pytest.raises(ValueError):
        TLearner().fit(y, single, x)
    with pytest.raises(ValueError):
        XLearner().fit(y, single, x)


def test_meta_learner_arm_regressions_accept_ridge_and_pair_models():
    y, t, x, x_test = _meta_data(seed=210)
    model = TLearner(models=[Ridge(alpha=0.3), LinearRegression()]).fit(y, t, x)
    beta1 = _ols_fit(x[t == 1.0], y[t == 1.0])
    expected1 = _ols_predict(beta1, x_test)
    ridge = Ridge(alpha=0.3).fit(x[t == 0.0], y[t == 0.0])
    expected = expected1 - ridge.predict(x_test)
    np.testing.assert_allclose(model.effect(x_test), expected, atol=1e-7)


def test_meta_learner_score_matches_manual_mse():
    y, t, x, x_test = _meta_data(seed=211)
    model = TLearner().fit(y, t, x)
    tau = model.effect(x)
    control = t == 0.0
    treated = t == 1.0
    mu0 = float(np.mean(y[control] - tau[control]))
    mu1 = float(np.mean(y[treated] - tau[treated]))
    expected = 0.5 * (
        float(np.mean((y[control] - mu0) ** 2))
        + float(np.mean((y[treated] - mu1) ** 2))
    )
    assert model.score(y, t, x) == pytest.approx(expected, abs=1e-10)
    with pytest.raises(ValueError):
        model.score(y[:10], t[:10], x[:9])
    refused_score = model.score(y, np.zeros_like(t), x)
    assert isinstance(refused_score, UnsupportedOperation)
    assert model.effect(x).shape == (x.shape[0],)

def test_drlearner_repeated_cross_fitting_matches_averaged_nuisance():
    y, t, x, x_test = _meta_data(seed=212)
    n = y.shape[0]
    rng = np.random.default_rng(212)
    smpls = []
    for _ in range(2):
        order = rng.permutation(n)
        fold_ids = np.empty(n, dtype=int)
        fold_ids[order] = np.arange(n) % 2
        smpls.append([
            (np.where(fold_ids != fold)[0], np.where(fold_ids == fold)[0])
            for fold in range(2)
        ])

    model = DRLearner(n_folds=2, n_rep=2, agg="mean", smpls=smpls).fit(y, t, x)
    first = DRLearner(smpls=smpls[0]).fit(y, t, x)
    second = DRLearner(smpls=smpls[1]).fit(y, t, x)
    raw_prop = 0.5 * (first.propensity_raw_ + second.propensity_raw_)
    mu0 = 0.5 * (first.mu0_ + second.mu0_)
    mu1 = 0.5 * (first.mu1_ + second.mu1_)
    prop = np.clip(raw_prop, model.min_propensity, 1.0 - model.min_propensity)
    y0 = mu0 + (1.0 - t) * (y - mu0) / (1.0 - prop)
    y1 = mu1 + t * (y - mu1) / prop
    pseudo = y1 - y0
    final = LinearRegression().fit(x, pseudo)
    np.testing.assert_allclose(model.propensity_raw_, raw_prop, atol=1e-12)
    np.testing.assert_allclose(model.mu0_, mu0, atol=1e-12)
    np.testing.assert_allclose(model.mu1_, mu1, atol=1e-12)
    np.testing.assert_allclose(model.pseudo_outcomes_, pseudo, atol=1e-12)
    np.testing.assert_allclose(model.effect(x_test), final.predict(x_test), atol=1e-10)
    assert model.n_rep_ == 2
    assert model.all_nuisance_predictions_["ml_m"].shape == (2, n)
    assert model.nuisance_predictions_["ml_m"].shape == (n,)

    median = DRLearner(
        n_folds=2, n_rep=2, mc_agg="median", smpls=smpls
    ).fit(y, t, x)
    med_prop_raw = np.median(
        np.vstack([first.propensity_raw_, second.propensity_raw_]), axis=0
    )
    med_mu0 = np.median(np.vstack([first.mu0_, second.mu0_]), axis=0)
    med_mu1 = np.median(np.vstack([first.mu1_, second.mu1_]), axis=0)
    med_prop = np.clip(med_prop_raw, median.min_propensity, 1.0 - median.min_propensity)
    med_pseudo = (
        med_mu1 + t * (y - med_mu1) / med_prop
        - med_mu0 - (1.0 - t) * (y - med_mu0) / (1.0 - med_prop)
    )
    med_final = LinearRegression().fit(x, med_pseudo)
    np.testing.assert_allclose(median.propensity_raw_, med_prop_raw, atol=1e-12)
    np.testing.assert_allclose(median.mu0_, med_mu0, atol=1e-12)
    np.testing.assert_allclose(median.mu1_, med_mu1, atol=1e-12)
    np.testing.assert_allclose(median.effect(x_test), med_final.predict(x_test), atol=1e-10)
    assert median.agg == "median"

    automatic = DRLearner(n_folds=3, n_rep=3, random_state=7).fit(y, t, x)
    assert automatic.n_rep_ == 3
    assert automatic.all_nuisance_predictions_["ml_g0"].shape == (3, n)
    assert automatic.effect(x_test).shape == (n_test_shape := x_test.shape[0],)
    assert DRLearner(n_folds=3, n_rep=2, random_state=7).fit(y, t, x).effect(x_test).shape == (n_test_shape,)

    with pytest.raises(ValueError):
        DRLearner(n_rep=0).fit(y, t, x)
    with pytest.raises(ValueError):
        DRLearner(n_rep=1.5).fit(y, t, x)
    with pytest.raises(ValueError):
        DRLearner(agg="mode")
    with pytest.raises(ValueError):
        DRLearner(n_rep=3, smpls=smpls).fit(y, t, x)
