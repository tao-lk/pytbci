"""Propensity scores, matching, IPW and augmented IPW estimators.

The logit propensity fit is a NumPy port of the StatsPAI binary-index
Newton routine: covariates are standardized, collinear columns are omitted
with zero coefficients, and backtracking guards each Newton step. Matching
and weighting routines are native and do not import pandas or SciPy.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d, names_for
from ._distributions import normal_ppf
from ._design import add_constant_for_prediction
from ._linalg import pinv, symmetrize

_COLLINEAR = 1e-9


def _expit(eta):
    arr = np.asarray(eta, dtype=np.float64)
    out = np.empty_like(arr)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _logit_pieces(eta, t):
    loglik = float(np.sum(t * eta - np.logaddexp(0.0, eta)))
    p = _expit(eta)
    return loglik, t - p, p * (1.0 - p)


def _independent_columns(design):
    r = np.linalg.qr(design, mode="r")
    length = np.sqrt(np.sum(design ** 2, axis=0))
    diag = np.abs(np.diag(r))
    return np.asarray(diag > _COLLINEAR * np.maximum(length, 1e-300))


def fit_logit(covariates, treatment, *, max_iter=200):
    """Fit a logit propensity model P(T=1|X)=expit(a+Xb).

    Mirrors StatsPAI's ``fit_binary_index`` for the logit link, including
    standardization, collinear-column omission, Newton backtracking and the
    observed-information covariance transformed back to original units.
    """
    x = np.asarray(covariates, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2:
        raise ValueError("covariates must be one- or two-dimensional")
    t = as_float_1d(treatment, "treatment")
    if x.shape[0] != t.shape[0]:
        raise ValueError("covariates and treatment must have the same length")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(t)):
        raise ValueError("covariates and treatment must be finite")
    if not np.all((t == 0.0) | (t == 1.0)):
        raise ValueError("treatment must be binary 0/1")
    if np.unique(t).size < 2:
        raise ValueError("treatment must contain both treated and control units")
    n, k = x.shape
    mean = x.mean(axis=0) if k else np.zeros(0)
    sd = x.std(axis=0) if k else np.zeros(0)
    varies = sd > 1e-12 * np.maximum(np.abs(mean), 1.0)
    scale = np.where(varies, sd, 1.0)
    z = (x - mean) / scale
    design = np.column_stack([np.ones(n), z])
    keep = np.concatenate([[True], varies])
    keep[keep] = _independent_columns(design[:, keep])
    keep[0] = True
    a_mat = design[:, keep]
    gamma = np.zeros(a_mat.shape[1])
    loglik, resid, curv = _logit_pieces(a_mat @ gamma, t)
    converged = False
    iterations = 0
    for iterations in range(1, int(max_iter) + 1):
        grad = a_mat.T @ resid
        hess = (a_mat * curv[:, None]).T @ a_mat
        try:
            delta = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(hess, grad, rcond=None)[0]
        decrement = float(grad @ delta)
        step = 1.0
        trial = gamma + delta
        new = _logit_pieces(a_mat @ trial, t)
        for _ in range(40):
            trial = gamma + step * delta
            new = _logit_pieces(a_mat @ trial, t)
            if np.isfinite(new[0]) and new[0] >= loglik - 1e-12 * abs(loglik):
                break
            step /= 2.0
        gain = new[0] - loglik
        gamma = trial
        loglik, resid, curv = new
        if abs(decrement) < 1e-10 or abs(gain) <= 1e-13 * (abs(loglik) + 1.0):
            converged = True
            break
    fitted = _expit(a_mat @ gamma)
    tiny = 10.0 * np.finfo(float).eps
    separated = bool(
        np.unique(t).size == 2
        and (
            np.array_equal((fitted >= 0.5).astype(int), t.astype(int))
            or np.any((fitted < tiny) | (fitted > 1.0 - tiny))
        )
    )
    if separated:
        converged = False
    elif not converged:
        warnings.warn(
            "the logit propensity model did not converge in %d Newton steps"
            % int(max_iter),
            RuntimeWarning,
            stacklevel=2,
        )
    kept = np.flatnonzero(keep[1:])
    back = np.zeros((k + 1, a_mat.shape[1]))
    back[0, 0] = 1.0
    for col, j in enumerate(kept, start=1):
        back[j + 1, col] = 1.0 / scale[j]
        back[0, col] = -mean[j] / scale[j]
    hess = (a_mat * curv[:, None]).T @ a_mat
    try:
        hess_inv = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        hess_inv = np.linalg.pinv(hess)
    beta = back @ gamma
    vcov = symmetrize(back @ hess_inv @ back.T)
    return {
        "beta": beta,
        "vcov": vcov,
        "fitted": fitted,
        "omitted": [j for j in range(k) if not keep[j + 1]],
        "loglik": loglik,
        "iterations": iterations,
        "converged": converged,
        "separated": separated,
    }


def _predict_logit(beta, covariates):
    x = np.asarray(covariates, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    linear = float(beta[0]) + x @ np.asarray(beta[1:], dtype=np.float64)
    return _expit(linear)


class PropensityScoreResult(object):
    """Container for a fitted logit propensity score model."""

    def __init__(self, *, scores, beta, vcov, omitted, loglik, iterations,
                 converged, separated, columns):
        self.scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        self.propensity = self.scores
        self.params = np.asarray(beta, dtype=np.float64).reshape(-1)
        self.beta = self.params
        self.cov = np.asarray(vcov, dtype=np.float64)
        self.omitted = list(omitted)
        self.loglik = float(loglik)
        self.iterations = int(iterations)
        self.converged = bool(converged)
        self.separated = bool(separated)
        self.names = ["const"] + list(columns)

    def predict(self, covariates):
        return _predict_logit(self.params, covariates)


def propensity_score(covariates, treatment, *, columns=None, max_iter=200):
    """Estimate P(T=1|X) by maximum-likelihood logit."""
    x = as_float_2d(covariates, "covariates")
    if columns is None:
        names = names_for(covariates, x.shape[1], "x")
    else:
        names = [str(name) for name in columns]
        if len(names) != x.shape[1]:
            raise ValueError("columns must name every covariate")
    fit = fit_logit(x, treatment, max_iter=max_iter)
    return PropensityScoreResult(
        scores=fit["fitted"], beta=fit["beta"], vcov=fit["vcov"],
        omitted=fit["omitted"], loglik=fit["loglik"],
        iterations=fit["iterations"], converged=fit["converged"],
        separated=fit["separated"], columns=names,
    )


def _parse_truncate(truncate):
    if truncate is None:
        return None
    if isinstance(truncate, (tuple, list)):
        if len(truncate) != 2:
            raise ValueError("truncate must be a scalar or a (lower, upper) pair")
        lower, upper = float(truncate[0]), float(truncate[1])
    else:
        lower, upper = float(truncate), 1.0 - float(truncate)
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError("truncate bounds must satisfy 0 <= lower < upper <= 1")
    return lower, upper


def ps_weights(ps, treat, *, estimand="ATE", stabilize=False, truncate=None):
    """Propensity-score weights for a target population.

    Implements the binary tilting weights of StatsPAI's ``ps_weights``:
    treated weight ``h(e)/e`` and control weight ``h(e)/(1-e)`` for
    ATE/ATT/ATC/ATO/ATM, with optional score truncation and ATE stabilization.
    """
    e = as_float_1d(ps, "ps")
    t = as_float_1d(treat, "treat")
    if e.shape != t.shape:
        raise ValueError("ps and treat must have the same length")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(t))):
        raise ValueError("ps and treat must not contain missing values")
    if not set(np.unique(t)).issubset({0.0, 1.0}):
        raise ValueError("treat must be binary 0/1")
    estimand = str(estimand).upper()
    if estimand == "ATU":
        estimand = "ATC"
    if estimand not in ("ATE", "ATT", "ATC", "ATO", "ATM"):
        raise ValueError("estimand must be ATE, ATT, ATC, ATO or ATM")
    if np.any((e <= 0.0) | (e >= 1.0)):
        raise ValueError("propensity scores must lie strictly between 0 and 1")
    bounds = _parse_truncate(truncate)
    if bounds is not None:
        e = np.clip(e, bounds[0], bounds[1])
    if stabilize and estimand != "ATE":
        raise ValueError("stabilize=True is defined for ATE weights only")
    if estimand == "ATE":
        tilt = np.ones_like(e)
    elif estimand == "ATT":
        tilt = e
    elif estimand == "ATC":
        tilt = 1.0 - e
    elif estimand == "ATO":
        tilt = e * (1.0 - e)
    else:
        tilt = np.minimum(e, 1.0 - e)
    w = tilt / np.where(t == 1.0, e, 1.0 - e)
    if stabilize:
        p = float(np.mean(t))
        w = w * np.where(t == 1.0, p, 1.0 - p)
    return w


def _weighted_mean_var(values, weights):
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if total <= 0.0:
        return float("nan"), float("nan")
    mean = float(np.sum(w * x) / total)
    denom = total - float(np.sum(w * w) / total)
    if denom <= 0.0:
        return mean, float("nan")
    var = float(np.sum(w * (x - mean) ** 2) / denom)
    return mean, var


def _smd(mean_t, mean_c, sd_pool):
    size = max(abs(mean_t), abs(mean_c))
    if np.isfinite(sd_pool) and sd_pool > 1e-12 * size:
        return float((mean_t - mean_c) / sd_pool)
    if not np.isfinite(sd_pool):
        return float("nan")
    if abs(mean_t - mean_c) <= 1e-12 * size:
        return 0.0
    return float(np.copysign(np.inf, mean_t - mean_c))


def standardized_mean_differences(covariates, treat, *, weights=None, columns=None):
    """Return per-covariate standardized mean differences.

    Uses ``sqrt((var_t + var_c)/2)`` as the pooled standard deviation, with
    each variance computed separately within arm. Unweighted variances use
    ``ddof=1``; weighted variances use the reliability-weight correction.
    """
    x = as_float_2d(covariates, "covariates")
    t = as_float_1d(treat, "treat")
    if x.shape[0] != t.shape[0]:
        raise ValueError("covariates and treat must have the same length")
    n, k = x.shape
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = as_float_1d(weights, "weights")
        if w.shape[0] != n or np.any(w < 0.0):
            raise ValueError("weights must be nonnegative with one entry per row")
    treated = t == 1.0
    control = t == 0.0
    if not np.any(treated) or not np.any(control):
        raise ValueError("both treatment arms must contain observations")
    out = np.empty(k, dtype=np.float64)
    for j in range(k):
        mt, vt = _weighted_mean_var(x[treated, j], w[treated])
        mc, vc = _weighted_mean_var(x[control, j], w[control])
        sd_pool = float(np.sqrt(0.5 * (vt + vc))) if np.isfinite(vt) and np.isfinite(vc) else float("nan")
        out[j] = _smd(mt, mc, sd_pool)
    return out


class EffectResult(object):
    """Influence-function result for IPW and AIPW estimators."""

    def __init__(self, *, estimand, estimate, se, psi, nobs, names=None,
                 propensity=None, mu0=None, mu1=None, n_clipped=0,
                 method="aipw", extras=None):
        self.estimand = str(estimand)
        self.estimate = float(estimate)
        self.att = self.estimate
        self.se = float(se)
        self.std_error = self.se
        self.psi = np.asarray(psi, dtype=np.float64).reshape(-1)
        self.nobs = int(nobs)
        self.propensity = None if propensity is None else np.asarray(propensity, dtype=np.float64)
        self.mu0 = None if mu0 is None else np.asarray(mu0, dtype=np.float64)
        self.mu1 = None if mu1 is None else np.asarray(mu1, dtype=np.float64)
        self.n_clipped = int(n_clipped)
        self.method = str(method)
        self.names = list(names or [])
        self.extras = dict(extras or {})
        if self.se > 0.0:
            self.z = self.estimate / self.se
            self.pvalue = float(math.erfc(abs(self.z) / math.sqrt(2.0)))
        else:
            self.z = float("nan") if self.se == 0.0 and self.estimate == 0.0 else float("inf")
            self.pvalue = float("nan") if not np.isfinite(self.z) else float(math.erfc(abs(self.z) / math.sqrt(2.0)))

    @property
    def tstat(self):
        return self.z

    @property
    def pvalues(self):
        return self.pvalue

    def conf_int(self, level=0.95):
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        crit = normal_ppf(0.5 + level / 2.0)
        return np.array([self.estimate - crit * self.se, self.estimate + crit * self.se])

    @property
    def ci(self):
        return self.conf_int(0.95)

    def summary(self):
        lo, hi = self.conf_int()
        return (
            "%s (%s)\nEstimate: %.6f\nStd. Error: %.6f\nz: %.4f\nP>|z|: %.4f\n"
            "95%% CI: [%.6f, %.6f]"
            % (self.method.upper(), self.estimand, self.estimate, self.se,
               self.z, self.pvalue, lo, hi)
        )

    def to_dict(self):
        return {
            "method": self.method,
            "estimand": self.estimand,
            "estimate": self.estimate,
            "se": self.se,
            "z": self.z,
            "pvalue": self.pvalue,
            "conf_int": self.conf_int(),
            "nobs": self.nobs,
            "n_clipped": self.n_clipped,
        }


def ipw(y, treat, score, *, estimand="ATE", stabilize=False, truncate=None):
    """Inverse-probability-weighted ATE, ATT, ATC, ATO or ATM estimate.

    ``score`` is a fitted propensity score. Weights follow :func:`ps_weights`;
    the influence-function standard error uses the weighted group means with
    their normalization, so ATE and ATT reduce to the usual closed forms.
    """
    y_arr = as_float_1d(y, "y")
    t_arr = as_float_1d(treat, "treat")
    e_arr = as_float_1d(score, "score")
    if not (y_arr.shape[0] == t_arr.shape[0] == e_arr.shape[0]):
        raise ValueError("y, treat and score must have the same length")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y must be finite")
    estimand = str(estimand).upper()
    if estimand == "ATU":
        estimand = "ATC"
    w = ps_weights(e_arr, t_arr, estimand=estimand, stabilize=stabilize, truncate=truncate)
    treated = t_arr == 1.0
    control = ~treated
    score_t = np.where(treated, w * y_arr, 0.0)
    score_c = np.where(control, w * y_arr, 0.0)
    norm_t = np.where(treated, w, 0.0)
    norm_c = np.where(control, w, 0.0)
    sum_t = float(np.sum(norm_t))
    sum_c = float(np.sum(norm_c))
    if sum_t <= 0.0 or sum_c <= 0.0:
        raise ValueError("both treatment arms must have positive total weight")
    m1 = float(np.sum(score_t) / sum_t)
    m0 = float(np.sum(score_c) / sum_c)
    estimate = m1 - m0
    # Influence function of the normalized (Hajek) weighted group means.
    psi = (
        treated * w * (y_arr - m1) / sum_t
        - control * w * (y_arr - m0) / sum_c
    )
    se = float(np.sqrt(np.var(psi, ddof=1) / float(y_arr.shape[0])))
    return EffectResult(
        estimand=estimand, estimate=estimate, se=se, psi=psi,
        nobs=y_arr.shape[0], propensity=e_arr, method="ipw",
    )


class AIPWResult(EffectResult):
    """Result container for the augmented IPW estimator."""

    def __init__(self, *, fold_ids=None, n_folds=None, **kwargs):
        super(AIPWResult, self).__init__(**kwargs)
        self.fold_ids = fold_ids
        self.n_folds = n_folds


def _fit_outcome_ols(x_train, y_train):
    design = np.column_stack([np.ones(x_train.shape[0], dtype=np.float64), x_train])
    coef = np.linalg.lstsq(design, y_train, rcond=None)[0]
    return coef


def _predict_outcome(coef, x_new):
    return float(coef[0]) + x_new @ coef[1:]


def _aipw_nuisance(x, y, t, train, test, outcome_x):
    if not np.any(train & (t == 1.0)) or not np.any(train & (t == 0.0)):
        raise ValueError("each cross-fitting training fold must contain both arms")
    ps_fit = fit_logit(x[train], t[train])
    e_test = _predict_logit(ps_fit["beta"], x[test])
    mu1 = np.empty(int(np.sum(test)), dtype=np.float64)
    mu0 = np.empty(int(np.sum(test)), dtype=np.float64)
    for arm, target in ((1.0, mu1), (0.0, mu0)):
        arm_train = train & (t == arm)
        if int(np.sum(arm_train)) < 3:
            target[:] = float(np.mean(y[arm_train]))
        else:
            coef = _fit_outcome_ols(outcome_x[arm_train], y[arm_train])
            target[:] = _predict_outcome(coef, outcome_x[test])
    return e_test, mu0, mu1


def aipw(y, treat, covariates, *, estimand="ATE", ps_covariates=None,
         outcome_covariates=None, cross_fit=True, n_folds=5, seed=42,
         trim=0.01, outcome_model="linear", ps_model="logit", columns=None):
    """Augmented inverse probability weighting estimator for ATE or ATT.

    Matches StatsPAI's default influence-function route: cross-fitting uses
    ``numpy.random.default_rng(seed).choice(n_folds, size=n)`` fold labels,
    nuisance models are logit propensity and per-arm linear outcome
    regressions, scores are clipped to the trim bounds, and standard errors
    are based on the efficient influence function.
    """
    y_arr = as_float_1d(y, "y")
    t_arr = as_float_1d(treat, "treat")
    x = as_float_2d(covariates, "covariates")
    if not (y_arr.shape[0] == t_arr.shape[0] == x.shape[0]):
        raise ValueError("y, treat and covariates must have the same length")
    n = y_arr.shape[0]
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(t_arr)) and np.all(np.isfinite(x))):
        raise ValueError("y, treat and covariates must be finite")
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must be binary 0/1")
    if np.unique(t_arr).size < 2:
        raise ValueError("treat must contain both treated and control units")
    estimand = str(estimand).upper()
    if estimand not in ("ATE", "ATT"):
        raise ValueError("estimand must be ATE or ATT")
    if str(outcome_model).lower() != "linear":
        raise NotImplementedError("only the linear outcome model is implemented")
    if str(ps_model).lower() != "logit":
        raise NotImplementedError("only the logit propensity model is implemented")
    if ps_covariates is None:
        xp = x
    else:
        xp = as_float_2d(ps_covariates, "ps_covariates")
        if xp.shape[0] != n or not np.all(np.isfinite(xp)):
            raise ValueError("ps_covariates must be finite with one row per observation")
    if outcome_covariates is None:
        xo = x
    else:
        xo = as_float_2d(outcome_covariates, "outcome_covariates")
        if xo.shape[0] != n or not np.all(np.isfinite(xo)):
            raise ValueError("outcome_covariates must be finite with one row per observation")

    bounds = _parse_truncate(trim)
    if bounds is None:
        bounds = (0.0, 1.0)
    lo, hi = bounds
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError("trim bounds must satisfy 0 <= lower < upper <= 1")

    e_hat = np.empty(n, dtype=np.float64)
    mu0_hat = np.empty(n, dtype=np.float64)
    mu1_hat = np.empty(n, dtype=np.float64)
    fold_ids = None
    if cross_fit:
        if int(n_folds) < 2:
            raise ValueError("cross-fitting needs n_folds >= 2")
        if n < int(n_folds):
            raise ValueError("n_folds cannot exceed the number of observations")
        rng = np.random.default_rng(None if seed is None else int(seed))
        fold_ids = rng.choice(int(n_folds), size=n)
        for fold in range(int(n_folds)):
            test = fold_ids == fold
            train = ~test
            e_test, m0_test, m1_test = _aipw_nuisance(xp, y_arr, t_arr, train, test, xo)
            e_hat[test] = e_test
            mu0_hat[test] = m0_test
            mu1_hat[test] = m1_test
    else:
        ps_fit = fit_logit(xp, t_arr)
        e_hat[:] = _predict_logit(ps_fit["beta"], xp)
        for arm, target in ((1.0, mu1_hat), (0.0, mu0_hat)):
            arm_mask = t_arr == arm
            if int(np.sum(arm_mask)) < 3:
                target[:] = float(np.mean(y_arr[arm_mask]))
            else:
                coef = _fit_outcome_ols(xo[arm_mask], y_arr[arm_mask])
                target[:] = _predict_outcome(coef, xo)

    n_clipped = int(np.sum((e_hat < lo) | (e_hat > hi)))
    if lo > 0.0 or hi < 1.0:
        e_hat = np.clip(e_hat, lo, hi)
    if np.any((e_hat <= 0.0) | (e_hat >= 1.0)):
        raise ValueError(
            "a fitted propensity score is exactly 0 or 1, so the inverse-probability term is undefined"
        )
    if n_clipped:
        warnings.warn(
            "%d fitted propensity scores were clipped to the trim bounds" % n_clipped,
            RuntimeWarning,
            stacklevel=2,
        )

    if estimand == "ATE":
        phi1 = mu1_hat + t_arr * (y_arr - mu1_hat) / e_hat
        phi0 = mu0_hat + (1.0 - t_arr) * (y_arr - mu0_hat) / (1.0 - e_hat)
        psi = phi1 - phi0
        estimate = float(np.mean(psi))
        se = float(np.sqrt(np.var(psi, ddof=1) / float(n)))
    else:
        p_treat = float(np.mean(t_arr))
        psi = (
            t_arr * (y_arr - mu0_hat) / p_treat
            - (1.0 - t_arr) * e_hat * (y_arr - mu0_hat) / ((1.0 - e_hat) * p_treat)
        )
        estimate = float(np.mean(psi))
        centered = psi - estimate * t_arr / p_treat
        se = float(np.sqrt(np.var(centered, ddof=1) / float(n)))
    names = None if columns is None else [str(name) for name in columns]
    return AIPWResult(
        estimand=estimand, estimate=estimate, se=se, psi=psi, nobs=n,
        names=names, propensity=e_hat, mu0=mu0_hat, mu1=mu1_hat,
        n_clipped=n_clipped, method="aipw", fold_ids=fold_ids,
        n_folds=int(n_folds) if cross_fit else 1,
        extras={
            "cross_fit": bool(cross_fit),
            "seed": seed,
            "trim": trim,
            "outcome_model": "linear",
            "ps_model": "logit",
        },
    )


class MatchResult(object):
    """Balanced 1:k propensity-score match result."""

    def __init__(self, *, estimate, se, matched_treated, matched_control,
                 match_weights, controls_per_treated, n_treated_input,
                 n_dropped, caliper, k, replace, balance):
        self.estimate = float(estimate)
        self.att = self.estimate
        self.se = float(se)
        self.std_error = self.se
        if self.se > 0.0:
            self.tstat = self.estimate / self.se
            self.pvalue = float(math.erfc(abs(self.tstat) / math.sqrt(2.0)))
        else:
            self.tstat = float("nan")
            self.pvalue = float("nan")
        self.matched_treated = np.asarray(matched_treated, dtype=np.int64)
        self.matched_control = np.asarray(matched_control, dtype=np.int64)
        self.match_weights = np.asarray(match_weights, dtype=np.float64)
        self.controls_per_treated = np.asarray(controls_per_treated, dtype=np.int64)
        self.n_treated_input = int(n_treated_input)
        self.n_dropped = int(n_dropped)
        self.n_matched = int(self.matched_treated.shape[0])
        self.caliper = None if caliper is None else float(caliper)
        self.k = int(k)
        self.replace = bool(replace)
        self.balance = None if balance is None else np.asarray(balance, dtype=np.float64)

    def conf_int(self, level=0.95):
        crit = normal_ppf(0.5 + float(level) / 2.0)
        return np.array([self.estimate - crit * self.se, self.estimate + crit * self.se])

    def summary(self):
        lo, hi = self.conf_int()
        return (
            "Nearest-neighbor matching\nMatched treated: %d of %d\n"
            "Dropped treated: %d\nEstimate: %.6f\nStd. Error: %.6f\n"
            "z: %.4f\nP>|z|: %.4f\n95%% CI: [%.6f, %.6f]"
            % (self.n_matched, self.n_treated_input, self.n_dropped,
               self.estimate, self.se, self.tstat, self.pvalue, lo, hi)
        )


def nearest_neighbor_match(y, treat, score, *, k=1, caliper=None, replace=True,
                           exact=None, covariates=None, distance=None,
                           columns=None):
    """Nearest-neighbor propensity-score matching for the ATT.

    Treated units are processed in input order. Without replacement, a
    control selected by an earlier treated unit is removed from later
    candidate sets. Ties in distance are broken by the lower control row
    index. A treated unit is dropped when no candidate, or fewer than ``k``
    candidates, satisfy the caliper and exact-match constraints.
    """
    y_arr = as_float_1d(y, "y")
    t_arr = as_float_1d(treat, "treat")
    s_arr = as_float_1d(score, "score")
    n = y_arr.shape[0]
    if not (t_arr.shape[0] == s_arr.shape[0] == n):
        raise ValueError("y, treat and score must have the same length")
    if int(k) < 1:
        raise ValueError("k must be a positive integer")
    k = int(k)
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(s_arr))):
        raise ValueError("y and score must be finite")
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must be binary 0/1")
    if caliper is not None:
        caliper = float(caliper)
        if caliper < 0.0 or not np.isfinite(caliper):
            raise ValueError("caliper must be a nonnegative finite number")
    if distance is not None:
        dist_mat = np.asarray(distance, dtype=np.float64)
        if dist_mat.shape != (n, n) or not np.all(np.isfinite(dist_mat)):
            raise ValueError("distance must be an n by n finite matrix")
    else:
        dist_mat = np.abs(s_arr[:, None] - s_arr[None, :])
    exact_arr = None if exact is None else np.asarray(exact)
    if exact_arr is not None and exact_arr.shape[0] != n:
        raise ValueError("exact must have one entry per observation")
    treated_idx = np.flatnonzero(t_arr == 1.0)
    control_idx = np.flatnonzero(t_arr == 0.0)
    if treated_idx.size == 0 or control_idx.size == 0:
        raise ValueError("both treatment arms must contain observations")
    used = np.zeros(n, dtype=bool)
    matched_t = []
    matched_c = []
    controls_per = []
    diff_rows = []
    for i in treated_idx:
        candidates = control_idx.copy()
        if exact_arr is not None:
            candidates = candidates[exact_arr[candidates] == exact_arr[i]]
        if not replace:
            candidates = candidates[~used[candidates]]
        if candidates.size == 0:
            continue
        dists = dist_mat[i, candidates]
        if caliper is not None:
            keep = dists <= caliper
            candidates = candidates[keep]
            dists = dists[keep]
        if candidates.size < k:
            continue
        order = np.lexsort((candidates, dists))[:k]
        chosen = candidates[order]
        matched_t.append(int(i))
        matched_c.extend(int(c) for c in chosen)
        controls_per.append(k)
        if not replace:
            used[chosen] = True
        diff_rows.append(float(y_arr[i] - np.mean(y_arr[chosen])))
    matched_t = np.asarray(matched_t)
    matched_c = np.asarray(matched_c, dtype=np.int64)
    controls_per = np.asarray(controls_per, dtype=np.int64)
    n_matched = matched_t.shape[0]
    if n_matched == 0:
        raise ValueError("no treated units could be matched under the constraints")
    att = float(np.mean(np.asarray(diff_rows, dtype=np.float64)))
    if n_matched > 1:
        se = float(np.std(np.asarray(diff_rows, dtype=np.float64), ddof=1) / math.sqrt(float(n_matched)))
    else:
        se = float("nan")
    balance = None
    if covariates is not None:
        x = as_float_2d(covariates, "covariates")
        if x.shape[0] != n:
            raise ValueError("covariates must have one row per observation")
        match_w = np.zeros(n, dtype=np.float64)
        match_w[matched_t] = 1.0
        counts = np.bincount(matched_c, minlength=n).astype(np.float64)
        match_w += counts / float(n_matched)
        balance = standardized_mean_differences(x, t_arr, weights=match_w, columns=columns)
    return MatchResult(
        estimate=att, se=se, matched_treated=matched_t, matched_control=matched_c,
        match_weights=np.ones(matched_c.shape[0], dtype=np.float64) / float(k),
        controls_per_treated=controls_per, n_treated_input=int(treated_idx.size),
        n_dropped=int(treated_idx.size - n_matched), caliper=caliper, k=k,
        replace=bool(replace), balance=balance,
    )