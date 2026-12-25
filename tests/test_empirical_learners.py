"""NumPy learners used by double machine learning and meta-learners."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from tbci.empirical import (
    LinearRegression,
    LogisticRegression,
    Ridge,
    clone_estimator,
    resolve_learner,
)


def _data(seed=41, n=240, k=4):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, k))
    weights = rng.uniform(0.2, 2.0, size=n)
    y = x @ np.array([0.4, -1.2, 0.7, 0.3][:k]) + 0.8 + rng.normal(size=n)
    logits = 0.8 + 0.6 * x[:, 0] - 0.4 * x[:, 1]
    y_binary = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    return x, y, y_binary, weights


def _wls(x, y, weights, intercept):
    if intercept:
        design = np.column_stack([np.ones(x.shape[0]), x])
    else:
        design = x
    root = np.sqrt(weights)
    beta = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
    if intercept:
        return beta[0], beta[1:]
    return 0.0, beta


def test_linear_regression_matches_weighted_normal_equations():
    x, y, _, weights = _data(seed=42)
    for fit_intercept in (True, False):
        for sample_weight in (None, weights):
            model = LinearRegression(fit_intercept=fit_intercept)
            model.fit(x, y, sample_weight=sample_weight)
            effective = np.ones_like(y) if sample_weight is None else sample_weight
            intercept, coef = _wls(x, y, effective, fit_intercept)
            np.testing.assert_allclose(model.coef_.ravel(), coef, atol=1e-11, rtol=1e-10)
            assert model.intercept_[0] == pytest.approx(intercept, abs=1e-11)
            np.testing.assert_allclose(model.predict(x), intercept + x @ coef, atol=1e-11)


def test_ridge_matches_closed_form_and_alpha_zero_matches_ols():
    x, y, _, weights = _data(seed=43)
    for fit_intercept in (True, False):
        for alpha in (0.0, 0.7, np.array([0.1, 0.2, 0.3, 0.4])):
            model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
            model.fit(x, y, sample_weight=weights)
            root = np.sqrt(weights)
            if fit_intercept:
                total = float(np.sum(weights))
                x_mean = np.sum(x * weights[:, None], axis=0) / total
                y_mean = float(np.sum(weights * y)) / total
                xc = (x - x_mean) * root[:, None]
                yc = (y - y_mean) * root
            else:
                x_mean = np.zeros(x.shape[1])
                y_mean = 0.0
                xc = x * root[:, None]
                yc = y * root
            penalty = np.full(x.shape[1], float(alpha)) if np.ndim(alpha) == 0 else np.asarray(alpha)
            coef = np.linalg.solve(xc.T @ xc + np.diag(penalty), xc.T @ yc)
            intercept = y_mean - x_mean @ coef if fit_intercept else 0.0
            np.testing.assert_allclose(model.coef_.ravel(), coef, atol=1e-10, rtol=1e-9)
            np.testing.assert_allclose(model.predict(x), intercept + x @ coef, atol=1e-9)
    ols = LinearRegression().fit(x, y, sample_weight=weights)
    ridge_zero = Ridge(alpha=0.0).fit(x, y, sample_weight=weights)
    np.testing.assert_allclose(ridge_zero.predict(x), ols.predict(x), atol=1e-10)


def test_linear_and_ridge_match_sklearn():
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    x, y, _, weights = _data(seed=44)
    for fit_intercept in (True, False):
        ours = LinearRegression(fit_intercept=fit_intercept).fit(x, y, sample_weight=weights)
        ref = sklearn_linear.LinearRegression(fit_intercept=fit_intercept).fit(
            x, y, sample_weight=weights,
        )
        np.testing.assert_allclose(ours.predict(x), ref.predict(x), atol=1e-10, rtol=1e-9)
        np.testing.assert_allclose(ours.coef_.ravel(), ref.coef_, atol=1e-10, rtol=1e-9)
        ours = Ridge(alpha=2.5, fit_intercept=fit_intercept).fit(x, y, sample_weight=weights)
        ref = sklearn_linear.Ridge(alpha=2.5, fit_intercept=fit_intercept).fit(
            x, y, sample_weight=weights,
        )
        np.testing.assert_allclose(ours.predict(x), ref.predict(x), atol=1e-9, rtol=1e-8)
        np.testing.assert_allclose(ours.coef_.ravel(), ref.coef_, atol=1e-9, rtol=1e-8)


def test_ridge_matches_sklearn_default_without_weights():
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    x, y, _, _ = _data(seed=45)
    ours = Ridge(alpha=1.3).fit(x, y)
    ref = sklearn_linear.Ridge(alpha=1.3).fit(x, y)
    np.testing.assert_allclose(ours.coef_.ravel(), ref.coef_, atol=1e-9, rtol=1e-8)
    assert ours.intercept_[0] == pytest.approx(float(ref.intercept_), abs=1e-9)


def test_logistic_regression_matches_sklearn_penalized_objective():
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    x, _, y_binary, weights = _data(seed=46)
    for C in (0.5, 1.0, 10.0):
        for sample_weight in (None, weights):
            ours = LogisticRegression(C=C, tol=1e-12).fit(
                x, y_binary, sample_weight=sample_weight,
            )
            ref = sklearn_linear.LogisticRegression(
                C=C, tol=1e-12, max_iter=5000, solver="newton-cholesky",
            ).fit(x, y_binary, sample_weight=sample_weight)
            np.testing.assert_allclose(
                ours.predict_proba(x), ref.predict_proba(x), atol=2e-6, rtol=1e-5,
            )
            np.testing.assert_allclose(
                ours.decision_function(x), ref.decision_function(x), atol=2e-6, rtol=1e-5,
            )


def test_logistic_regression_matches_sklearn_without_intercept():
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    x, _, y_binary, _ = _data(seed=47)
    ours = LogisticRegression(C=0.8, fit_intercept=False, tol=1e-12).fit(x, y_binary)
    ref = sklearn_linear.LogisticRegression(
        C=0.8, fit_intercept=False, tol=1e-12, max_iter=5000, solver="newton-cholesky",
    ).fit(x, y_binary)
    np.testing.assert_allclose(ours.predict_proba(x), ref.predict_proba(x), atol=2e-6, rtol=1e-5)
    assert float(ours.intercept_[0]) == 0.0


def test_logistic_unpenalized_optimum_has_small_gradient():
    x, _, y_binary, weights = _data(seed=48)
    model = LogisticRegression(penalty="none", tol=1e-12, max_iter=100).fit(
        x, y_binary, sample_weight=weights,
    )
    design = np.column_stack([np.ones(x.shape[0]), x])
    beta = np.r_[model.intercept_, model.coef_.ravel()]
    eta = design @ beta
    proba = 1.0 / (1.0 + np.exp(-eta))
    gradient = design.T @ (weights * (y_binary - proba))
    assert np.max(np.abs(gradient)) < 1e-6


def test_logistic_errors_and_non_012_classes():
    x, _, y_binary, _ = _data(seed=49)
    with pytest.raises(ValueError):
        LogisticRegression().fit(x, np.arange(x.shape[0]) % 3)
    with pytest.raises(ValueError):
        LogisticRegression(penalty="l1").fit(x, y_binary)
    with pytest.raises(ValueError):
        LogisticRegression(C=0.0).fit(x, y_binary)
    model = LogisticRegression().fit(x, np.where(y_binary > 0, 5.0, -1.0))
    assert list(model.classes_) == [-1.0, 5.0]
    prediction = model.predict(x)
    assert set(np.unique(prediction)).issubset({-1.0, 5.0})
    assert np.all((model.predict_proba(x) >= 0.0) & (model.predict_proba(x) <= 1.0))
    assert np.allclose(model.predict_proba(x).sum(axis=1), 1.0)


def test_learner_protocol_clone_and_params():
    model = Ridge(alpha=1.7, fit_intercept=False)
    assert model.get_params() == {"alpha": 1.7, "fit_intercept": False}
    model.set_params(alpha=0.4)
    assert model.alpha == 0.4
    with pytest.raises(ValueError):
        model.set_params(unknown=1)
    clone = clone_estimator(model)
    assert clone is not model
    assert clone.get_params() == model.get_params()
    cloned = copy.deepcopy(model)
    assert cloned.get_params() == model.get_params()
    logit = LogisticRegression(C=2.0)
    assert logit.get_params()["C"] == 2.0
    logit.set_params(C=3.0)
    assert logit.C == 3.0
    with pytest.raises(ValueError):
        logit.set_params(gamma=1)


def test_resolve_learner_rejects_wrong_protocols():
    linear = resolve_learner("linear", "regressor")
    ridge = resolve_learner("ridge", "regressor")
    logit = resolve_learner("logistic", "classifier")
    assert isinstance(linear, LinearRegression)
    assert isinstance(ridge, Ridge)
    assert isinstance(logit, LogisticRegression)
    with pytest.raises(ValueError):
        resolve_learner("logistic", "regressor")
    with pytest.raises(ValueError):
        resolve_learner("linear", "classifier")
    with pytest.raises(ValueError):
        resolve_learner(None, "regressor")
    with pytest.raises(ValueError):
        resolve_learner(LogisticRegression(), "regressor")
    with pytest.raises(ValueError):
        resolve_learner(LinearRegression(), "classifier")
    with pytest.raises(ValueError):
        resolve_learner("unknown", "regressor")

    class DuckClassifier(object):
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.zeros(x.shape[0])

        def predict_proba(self, x):
            return np.full((x.shape[0], 2), 0.5)

    duck = resolve_learner(DuckClassifier(), "classifier")
    assert isinstance(duck, DuckClassifier)


def test_learner_input_validation_and_scores():
    x, y, y_binary, _ = _data(seed=50, n=60)
    with pytest.raises(ValueError):
        LinearRegression().fit(x, y[:-1])
    with pytest.raises(ValueError):
        LinearRegression().fit(x, y, sample_weight=-np.ones(y.shape[0]))
    with pytest.raises(ValueError):
        LinearRegression().fit(x, y, sample_weight=np.zeros(y.shape[0]))
    with pytest.raises(ValueError):
        LinearRegression().fit(x, y, sample_weight=np.ones(y.shape[0] - 1))
    with pytest.raises(ValueError):
        LinearRegression().fit(x, y, sample_weight=np.r_[np.ones(y.shape[0] - 1), np.nan])
    with pytest.raises(ValueError):
        LinearRegression().fit(np.where(x > 2.0, np.nan, x), y)
    model = LinearRegression().fit(x, y)
    with pytest.raises(ValueError):
        model.predict(x[:, :2])
    expected = 1.0 - float(np.sum((y - model.predict(x)) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    assert model.score(x, y) == pytest.approx(expected, abs=1e-12)
    constant = LinearRegression().fit(x, np.full_like(y, 3.0))
    assert np.isnan(constant.score(x, np.full_like(y, 3.0)))
    logistic = LogisticRegression().fit(x, y_binary)
    assert 0.0 <= logistic.score(x, y_binary) <= 1.0
    with pytest.raises(ValueError):
        Ridge(alpha=-1.0).fit(x, y)
    with pytest.raises(ValueError):
        Ridge(alpha=np.ones(2)).fit(x, y)


def test_ridge_penalty_is_not_applied_to_intercept():
    x, y, _, _ = _data(seed=51)
    shifted = x + 100.0
    model = Ridge(alpha=5.0, fit_intercept=True).fit(shifted, y)
    prediction_with_intercept = model.predict(shifted)
    prediction_centered = Ridge(alpha=5.0, fit_intercept=True).fit(x, y).predict(x)
    np.testing.assert_allclose(prediction_with_intercept, prediction_centered, atol=1e-8)
    assert abs(model.intercept_[0]) > 1.0