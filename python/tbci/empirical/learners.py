"""NumPy learners used by double machine learning and meta-learners.

The learners follow the scikit-learn estimator protocol closely enough to be
used directly as external learners: ``fit``, ``predict``, ``predict_proba``,
``get_params`` and ``set_params``. They are intentionally small and depend only
on NumPy so that every estimator in ``tbci.empirical`` keeps the same runtime
dependency contract across Python 3.8 to 3.12.
"""

from __future__ import annotations

import copy
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d


def _check_xy(x, y, name="x"):
    x_arr = as_float_2d(x, name)
    y_arr = as_float_1d(y, "y")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("%s and y must have the same number of rows" % name)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("%s must contain only finite values" % name)
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y must contain only finite values")
    return x_arr, y_arr


def _check_weights(sample_weight, n):
    if sample_weight is None:
        return None
    weights = as_float_1d(sample_weight, "sample_weight")
    if weights.shape[0] != n:
        raise ValueError("sample_weight must have one entry per observation")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("sample_weight must be finite and nonnegative")
    if not np.any(weights > 0.0):
        raise ValueError("sample_weight must contain at least one positive entry")
    return weights


def clone_estimator(estimator):
    """Return an unfitted copy of a learner using its public parameters."""
    if hasattr(estimator, "get_params") and callable(estimator.get_params):
        try:
            params = estimator.get_params(deep=False)
            return type(estimator)(**params)
        except Exception:
            pass
    return copy.deepcopy(estimator)


def _predict_proba_positive(estimator, x):
    proba = np.asarray(estimator.predict_proba(x), dtype=np.float64)
    if proba.ndim == 1:
        return proba.reshape(-1)
    if proba.shape[1] == 1:
        return proba[:, 0]
    return proba[:, 1]


def _is_classifier(estimator):
    if hasattr(estimator, "_estimator_type"):
        return getattr(estimator, "_estimator_type", None) == "classifier"
    # scikit-learn 1.6 and later removed the private ``_estimator_type`` tag.
    return hasattr(estimator, "predict_proba") and callable(estimator.predict_proba)


class LinearRegression(object):
    """Ordinary least squares with optional intercept and observation weights."""

    _estimator_type = "regressor"

    def __init__(self, fit_intercept=True):
        self.fit_intercept = bool(fit_intercept)

    def get_params(self, deep=False):
        return {"fit_intercept": self.fit_intercept}

    def set_params(self, **params):
        for key, value in params.items():
            if key != "fit_intercept":
                raise ValueError("invalid parameter %r" % key)
            setattr(self, key, bool(value))
        return self

    def fit(self, x, y, sample_weight=None):
        x_arr, y_arr = _check_xy(x, y)
        weights = _check_weights(sample_weight, x_arr.shape[0])
        n, k = x_arr.shape
        if weights is None:
            root_w = None
            xw = x_arr
            yw = y_arr
        else:
            root_w = np.sqrt(weights)
            xw = x_arr * root_w[:, None]
            yw = y_arr * root_w
        if self.fit_intercept:
            if weights is None:
                x_mean = xw.mean(axis=0)
                y_mean = yw.mean()
            else:
                total = float(np.sum(weights))
                x_mean = np.sum(xw * root_w[:, None], axis=0) / total
                y_mean = float(np.sum(yw * root_w)) / total
            x_center = xw - root_w[:, None] * x_mean if weights is not None else xw - x_mean
            y_center = yw - (root_w * y_mean if weights is not None else y_mean)
            coef = np.linalg.lstsq(x_center, y_center, rcond=None)[0]
            intercept = float(y_mean - x_mean @ coef)
        else:
            coef = np.linalg.lstsq(xw, yw, rcond=None)[0]
            intercept = 0.0
        self.coef_ = np.asarray(coef, dtype=np.float64).reshape(1, k)
        self.intercept_ = np.asarray([intercept], dtype=np.float64)
        self.n_features_in_ = k
        return self

    def predict(self, x):
        x_arr = as_float_2d(x, "x")
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError("x has %d columns but the model expects %d" % (x_arr.shape[1], self.n_features_in_))
        return x_arr @ self.coef_.reshape(-1) + float(self.intercept_[0])

    def score(self, x, y):
        y_arr = as_float_1d(y, "y")
        residual = y_arr - self.predict(x)
        total = float(np.sum((y_arr - y_arr.mean()) ** 2))
        if total == 0.0:
            return float("nan")
        return 1.0 - float(np.sum(residual ** 2)) / total

    def __repr__(self):
        return "LinearRegression(fit_intercept=%r)" % self.fit_intercept


class Ridge(object):
    """L2-penalized least squares with an unpenalized intercept.

    The objective is ``sum_i w_i (y_i - a - x_i b)^2 + alpha * ||b||^2``.
    This matches the ridge objective without standardizing the predictors.
    """

    _estimator_type = "regressor"

    def __init__(self, alpha=1.0, fit_intercept=True):
        self.alpha = alpha
        self.fit_intercept = bool(fit_intercept)

    def get_params(self, deep=False):
        return {"alpha": self.alpha, "fit_intercept": self.fit_intercept}

    def set_params(self, **params):
        for key, value in params.items():
            if key not in ("alpha", "fit_intercept"):
                raise ValueError("invalid parameter %r" % key)
            setattr(self, key, value)
        return self

    def _penalty_vector(self, k):
        alpha = np.asarray(self.alpha, dtype=np.float64)
        if alpha.ndim == 0:
            value = float(alpha)
            if value < 0.0 or not math.isfinite(value):
                raise ValueError("alpha must be finite and nonnegative")
            return np.full(k, value, dtype=np.float64)
        if alpha.ndim == 1 and alpha.shape[0] == k:
            if np.any(alpha < 0.0) or not np.all(np.isfinite(alpha)):
                raise ValueError("alpha must be finite and nonnegative")
            return alpha
        raise ValueError("alpha must be a scalar or have one entry per feature")

    def fit(self, x, y, sample_weight=None):
        x_arr, y_arr = _check_xy(x, y)
        weights = _check_weights(sample_weight, x_arr.shape[0])
        n, k = x_arr.shape
        penalty = self._penalty_vector(k)
        if weights is None:
            root_w = np.ones(n, dtype=np.float64)
            total = float(n)
        else:
            root_w = np.sqrt(weights)
            total = float(np.sum(weights))
        xw = x_arr * root_w[:, None]
        yw = y_arr * root_w
        if self.fit_intercept:
            x_mean = np.sum(xw * root_w[:, None], axis=0) / total
            y_mean = float(np.sum(yw * root_w)) / total
            x_center = xw - root_w[:, None] * x_mean
            y_center = yw - root_w * y_mean
        else:
            x_mean = np.zeros(k, dtype=np.float64)
            y_mean = 0.0
            x_center = xw
            y_center = yw
        gram = x_center.T @ x_center + np.diag(penalty)
        rhs = x_center.T @ y_center
        if np.all(penalty == 0.0):
            coef = np.linalg.lstsq(x_center, y_center, rcond=None)[0]
        else:
            try:
                coef = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        intercept = float(y_mean - x_mean @ coef) if self.fit_intercept else 0.0
        self.coef_ = np.asarray(coef, dtype=np.float64).reshape(1, k)
        self.intercept_ = np.asarray([intercept], dtype=np.float64)
        self.n_features_in_ = k
        return self

    def predict(self, x):
        x_arr = as_float_2d(x, "x")
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError("x has %d columns but the model expects %d" % (x_arr.shape[1], self.n_features_in_))
        return x_arr @ self.coef_.reshape(-1) + float(self.intercept_[0])

    def score(self, x, y):
        y_arr = as_float_1d(y, "y")
        residual = y_arr - self.predict(x)
        total = float(np.sum((y_arr - y_arr.mean()) ** 2))
        if total == 0.0:
            return float("nan")
        return 1.0 - float(np.sum(residual ** 2)) / total

    def __repr__(self):
        return "Ridge(alpha=%r, fit_intercept=%r)" % (self.alpha, self.fit_intercept)


class LogisticRegression(object):
    """Binary logistic regression fitted by Newton-Raphson.

    The default objective matches scikit-learn's L2-penalized logistic loss
    ``sum(logloss) + 0.5 / C * ||coef||^2`` without penalizing the intercept.
    Set ``penalty="none"`` for unpenalized maximum likelihood.
    """

    _estimator_type = "classifier"

    def __init__(self, C=1.0, fit_intercept=True, penalty="l2", tol=1e-10, max_iter=200):
        self.C = C
        self.fit_intercept = bool(fit_intercept)
        self.penalty = str(penalty).lower()
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    def get_params(self, deep=False):
        return {
            "C": self.C,
            "fit_intercept": self.fit_intercept,
            "penalty": self.penalty,
            "tol": self.tol,
            "max_iter": self.max_iter,
        }

    def set_params(self, **params):
        valid = ("C", "fit_intercept", "penalty", "tol", "max_iter")
        for key, value in params.items():
            if key not in valid:
                raise ValueError("invalid parameter %r" % key)
            setattr(self, key, value)
        return self

    def _objective(self, design, y, beta, penalty_weight, obs_weight=None):
        eta = design @ beta
        losses = np.logaddexp(0.0, eta) - y * eta
        if obs_weight is None:
            loss = float(np.sum(losses))
        else:
            loss = float(np.sum(obs_weight * losses))
        if penalty_weight > 0.0:
            if self.fit_intercept:
                loss += 0.5 * penalty_weight * float(beta[1:] @ beta[1:])
            else:
                loss += 0.5 * penalty_weight * float(beta @ beta)
        return loss

    def fit(self, x, y, sample_weight=None):
        x_arr, y_arr = _check_xy(x, y)
        weights = _check_weights(sample_weight, x_arr.shape[0])
        if self.penalty not in ("l2", "none"):
            raise ValueError('penalty must be "l2" or "none"')
        if self.penalty == "l2":
            if not isinstance(self.C, (int, float)) or self.C <= 0.0:
                raise ValueError("C must be a positive number")
            penalty_weight = 1.0 / float(self.C)
        else:
            penalty_weight = 0.0
        classes = np.unique(y_arr)
        if classes.shape[0] != 2:
            raise ValueError("LogisticRegression supports binary outcomes only")
        target = (y_arr == classes[1]).astype(np.float64)
        n, k = x_arr.shape
        if self.fit_intercept:
            design = np.hstack([np.ones((n, 1), dtype=np.float64), x_arr])
            penalty = np.full(k + 1, penalty_weight, dtype=np.float64)
            penalty[0] = 0.0
        else:
            design = x_arr
            penalty = np.full(k, penalty_weight, dtype=np.float64)
        if weights is None:
            obs_weight = np.ones(n, dtype=np.float64)
        else:
            obs_weight = weights
        beta = np.zeros(design.shape[1], dtype=np.float64)
        converged = False
        iterations = 0
        for iteration in range(1, max(1, self.max_iter) + 1):
            iterations = iteration
            eta = design @ beta
            proba = np.empty(n, dtype=np.float64)
            pos = eta >= 0.0
            proba[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
            exp_eta = np.exp(eta[~pos])
            proba[~pos] = exp_eta / (1.0 + exp_eta)
            residual = obs_weight * (target - proba)
            gradient = design.T @ residual - penalty * beta
            curvature = obs_weight * proba * (1.0 - proba)
            hessian = (design * curvature[:, None]).T @ design + np.diag(penalty)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            decrement = float(gradient @ step)
            if 0.5 * decrement <= self.tol:
                converged = True
                break
            current = self._objective(design, target, beta, penalty_weight, obs_weight)
            scale = 1.0
            accepted = False
            for _ in range(50):
                trial = beta + scale * step
                candidate = self._objective(design, target, trial, penalty_weight, obs_weight)
                if np.isfinite(candidate) and candidate <= current + 1e-12 * (1.0 + abs(current)):
                    beta = trial
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                beta = beta + step
            if np.max(np.abs(scale * step)) < self.tol:
                converged = True
                break
        if not converged and penalty_weight == 0.0:
            raise ValueError("unpenalized logistic regression did not converge")
        if not converged:
            warnings.warn(
                "LogisticRegression did not reach tolerance %.3g in %d iterations" % (self.tol, self.max_iter),
                RuntimeWarning,
                stacklevel=2,
            )
        if self.fit_intercept:
            self.intercept_ = np.asarray([beta[0]], dtype=np.float64)
            self.coef_ = beta[1:].reshape(1, k)
        else:
            self.intercept_ = np.zeros(1, dtype=np.float64)
            self.coef_ = beta.reshape(1, k)
        self.classes_ = classes
        self.n_features_in_ = k
        self.n_iter_ = int(iterations)
        return self

    def decision_function(self, x):
        x_arr = as_float_2d(x, "x")
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError("x has %d columns but the model expects %d" % (x_arr.shape[1], self.n_features_in_))
        return x_arr @ self.coef_.reshape(-1) + float(self.intercept_[0])

    def predict_proba(self, x):
        eta = self.decision_function(x)
        proba = np.empty(eta.shape[0], dtype=np.float64)
        pos = eta >= 0.0
        proba[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
        exp_eta = np.exp(eta[~pos])
        proba[~pos] = exp_eta / (1.0 + exp_eta)
        return np.column_stack([1.0 - proba, proba])

    def predict(self, x):
        proba = self.predict_proba(x)[:, 1]
        return np.where(proba >= 0.5, self.classes_[1], self.classes_[0])

    def score(self, x, y):
        y_arr = as_float_1d(y, "y")
        return float(np.mean(self.predict(x) == y_arr))

    def __repr__(self):
        return "LogisticRegression(C=%r, fit_intercept=%r, penalty=%r, tol=%r, max_iter=%r)" % (
            self.C, self.fit_intercept, self.penalty, self.tol, self.max_iter
        )


def resolve_learner(learner, task):
    """Resolve a learner name or object into an unfitted estimator copy.

    Parameters
    ----------
    learner : str or object
        ``"linear"`` and ``"ridge"`` are regression shorthands;
        ``"logistic"`` and ``"logit"`` are classification shorthands.
        Objects implementing ``fit`` and ``predict`` are cloned.
    task : {"regressor", "classifier"}
        Required learner protocol.
    """
    if learner is None:
        raise ValueError("a learner must be supplied")
    if isinstance(learner, str):
        key = learner.lower()
        if key == "linear" and task == "regressor":
            return LinearRegression()
        if key == "ridge" and task == "regressor":
            return Ridge()
        if key in ("logistic", "logit") and task == "classifier":
            return LogisticRegression()
        raise ValueError("unknown %s learner shorthand %r" % (task, learner))
    if task == "classifier" and not (
        hasattr(learner, "predict_proba") and _is_classifier(learner)
    ):
        if hasattr(learner, "predict_proba") and not hasattr(learner, "_estimator_type"):
            pass
        else:
            raise ValueError("classifier learner must implement predict_proba")
    if task == "regressor" and _is_classifier(learner):
        raise ValueError("regressor learner cannot be a classifier")
    if not hasattr(learner, "fit") or not hasattr(learner, "predict"):
        raise ValueError("learner must implement fit and predict")
    return clone_estimator(learner)