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
from numpy.polynomial.chebyshev import chebfit, chebval

from ._compat import as_float_1d, as_float_2d, names_for
from ._distributions import normal_ppf
from ._design import add_constant_for_prediction
from ._linalg import pinv, symmetrize
from ._unsupported import UnsupportedOperation

_COLLINEAR = 1e-9

# Piecewise Chebyshev approximants for erfcx(z) = exp(z^2) erfc(z) on
# [0, 8]. Evaluating erfc through this representation is vectorized over the
# whole sample and matches math.erfc to about 1e-15.
_ERFCX_SEGMENTS = ((0.0, 1.0, 16), (1.0, 2.0, 18), (2.0, 4.0, 20), (4.0, 8.0, 24))
_ERFCX_COEFFS = None


def _erfcx_coefficients():
    global _ERFCX_COEFFS
    if _ERFCX_COEFFS is None:
        coeffs = []
        for lower, upper, degree in _ERFCX_SEGMENTS:
            k = np.arange(degree + 1)
            nodes_t = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * (degree + 1)))
            nodes_z = 0.5 * (lower + upper) + 0.5 * (upper - lower) * nodes_t
            values = np.array(
                [math.erfc(float(z)) * math.exp(float(z) * float(z)) for z in nodes_z],
                dtype=np.float64,
            )
            coeffs.append(chebfit(nodes_t, values, degree))
        _ERFCX_COEFFS = tuple(coeffs)
    return _ERFCX_COEFFS


def _erfcx_array(z):
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    for (lower, upper, _), coeffs in zip(_ERFCX_SEGMENTS, _erfcx_coefficients()):
        if upper < 8.0:
            mask = (z_arr >= lower) & (z_arr < upper)
        else:
            mask = (z_arr >= lower) & (z_arr <= upper)
        if np.any(mask):
            scaled = (2.0 * z_arr[mask] - (lower + upper)) / (upper - lower)
            out[mask] = chebval(scaled, coeffs)
    tail_mask = z_arr > 8.0
    if np.any(tail_mask):
        z_tail = z_arr[tail_mask]
        inv_sq = 1.0 / (2.0 * z_tail * z_tail)
        series = np.ones_like(z_tail)
        term = np.ones_like(z_tail)
        for k in range(1, 20):
            term = term * (-(2 * k - 1)) * inv_sq
            series = series + term
        out[tail_mask] = series / (math.sqrt(math.pi) * z_tail)
    return out


def _normal_cdf_pair(values):
    eta = np.asarray(values, dtype=np.float64)
    z = np.abs(eta) / math.sqrt(2.0)
    tail = 0.5 * np.exp(-z * z) * _erfcx_array(z)
    negative = eta < 0.0
    cdf = np.where(negative, tail, 1.0 - tail)
    cdf_neg = np.where(negative, 1.0 - tail, tail)
    return cdf, cdf_neg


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


def _normal_cdf_array(values):
    cdf, _ = _normal_cdf_pair(values)
    return cdf


def _normal_pdf_array(values):
    arr = np.asarray(values, dtype=np.float64)
    return np.exp(-0.5 * arr * arr) / math.sqrt(2.0 * math.pi)


def _probit_pieces(eta, t):
    cdf_vals, cdf_neg_vals = _normal_cdf_pair(eta)
    cdf = np.clip(cdf_vals, 1e-300, 1.0 - 1e-16)
    cdf_neg = np.clip(cdf_neg_vals, 1e-300, 1.0 - 1e-16)
    loglik = float(np.sum(t * np.log(cdf) + (1.0 - t) * np.log(cdf_neg)))
    pdf = _normal_pdf_array(eta)
    denom = np.maximum(cdf * (1.0 - cdf), 1e-300)
    score = (t - cdf) * pdf / denom
    weight = pdf * pdf / denom
    return loglik, score, weight


def fit_probit(covariates, treatment, *, max_iter=200):
    """Fit a probit propensity model P(T=1|X)=Phi(a+Xb) by Fisher scoring.

    Uses the same standardization and collinear-column omission as
    :func:`fit_logit`, with step halving to keep the log likelihood monotone.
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
    loglik, score, weight = _probit_pieces(a_mat @ gamma, t)
    converged = False
    iterations = 0
    for iterations in range(1, int(max_iter) + 1):
        grad = a_mat.T @ score
        info = (a_mat * weight[:, None]).T @ a_mat
        try:
            delta = np.linalg.solve(info, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(info, grad, rcond=None)[0]
        decrement = float(grad @ delta)
        step = 1.0
        for _ in range(40):
            trial = gamma + step * delta
            new = _probit_pieces(a_mat @ trial, t)
            if np.isfinite(new[0]) and new[0] >= loglik - 1e-12 * abs(loglik):
                break
            step /= 2.0
        gain = new[0] - loglik
        gamma = trial
        loglik, score, weight = new
        if abs(decrement) < 1e-10 or abs(gain) <= 1e-13 * (abs(loglik) + 1.0):
            converged = True
            break
    fitted = _normal_cdf_array(a_mat @ gamma)
    if not converged:
        warnings.warn(
            "the probit propensity model did not converge in %d Fisher steps"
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
    beta = back @ gamma
    return {
        "beta": beta,
        "fitted": fitted,
        "omitted": [j for j in range(k) if not keep[j + 1]],
        "loglik": loglik,
        "iterations": iterations,
        "converged": converged,
    }


def _predict_probit(beta, covariates):
    x = np.asarray(covariates, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    linear = float(beta[0]) + x @ np.asarray(beta[1:], dtype=np.float64)
    return _normal_cdf_array(linear)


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


def _glm_loglik(eta, y, model):
    if model == "logit":
        mu = np.clip(_expit(eta), 1e-300, 1.0 - 1e-16)
        return float(np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))
    if model == "probit":
        cdf = np.clip(_normal_cdf_array(eta), 1e-300, 1.0 - 1e-16)
        cdf_neg = np.clip(_normal_cdf_array(-eta), 1e-300, 1.0 - 1e-16)
        return float(np.sum(y * np.log(cdf) + (1.0 - y) * np.log(cdf_neg)))
    mu = np.exp(np.clip(eta, -50.0, 50.0))
    return float(np.sum(y * np.log(mu) - mu))


def _glm_pieces(eta, y, model):
    if model == "logit":
        mu = _expit(eta)
        return mu, y - mu, mu * (1.0 - mu)
    if model == "probit":
        cdf = np.clip(_normal_cdf_array(eta), 1e-300, 1.0 - 1e-16)
        pdf = _normal_pdf_array(eta)
        denom = np.maximum(cdf * (1.0 - cdf), 1e-300)
        return cdf, (y - cdf) * pdf / denom, pdf * pdf / denom
    mu = np.exp(np.clip(eta, -50.0, 50.0))
    return mu, y - mu, mu


def _glm_predict_eta(eta, model):
    if model == "logit":
        return _expit(eta)
    if model == "probit":
        return _normal_cdf_array(eta)
    return np.exp(np.clip(eta, -50.0, 50.0))


def _fit_outcome_glm(x_train, y_train, model, *, max_iter=300, tol=1e-12):
    design = np.column_stack([np.ones(x_train.shape[0], dtype=np.float64), x_train])
    beta = np.zeros(design.shape[1], dtype=np.float64)
    if model == "poisson":
        beta[0] = math.log(max(float(np.mean(y_train)), 1e-3))
    else:
        mean_y = float(np.clip(np.mean(y_train), 1e-6, 1.0 - 1e-6))
        if model == "logit":
            beta[0] = math.log(mean_y / (1.0 - mean_y))
        else:
            beta[0] = 0.0
    eta = design @ beta
    loglik = _glm_loglik(eta, y_train, model)
    for _ in range(int(max_iter)):
        _, score_eta, weight_eta = _glm_pieces(eta, y_train, model)
        grad = design.T @ score_eta
        info = (design * weight_eta[:, None]).T @ design
        try:
            delta = np.linalg.solve(info, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(info, grad, rcond=None)[0]
        step = 1.0
        accepted = False
        for _ in range(40):
            trial = beta + step * delta
            trial_eta = design @ trial
            trial_ll = _glm_loglik(trial_eta, y_train, model)
            if np.isfinite(trial_ll) and trial_ll >= loglik - 1e-12 * abs(loglik):
                beta = trial
                eta = trial_eta
                gain = trial_ll - loglik
                loglik = trial_ll
                accepted = True
                break
            step /= 2.0
        if not accepted:
            break
        if float(np.max(np.abs(step * delta))) < tol or abs(gain) <= tol * (
            abs(loglik) + 1.0
        ):
            break
    return beta


def _predict_outcome_glm(beta, x_new, model):
    design = np.column_stack([np.ones(x_new.shape[0], dtype=np.float64), x_new])
    return _glm_predict_eta(design @ beta, model)


def _aipw_outcome_fit(x_train, y_train, model):
    if model == "linear":
        return _fit_outcome_ols(x_train, y_train)
    return _fit_outcome_glm(x_train, y_train, model)


def _aipw_outcome_predict(coef, x_new, model):
    if model == "linear":
        return _predict_outcome(coef, x_new)
    return _predict_outcome_glm(coef, x_new, model)


def _aipw_propensity_fit(ps_model, x_train, t_train):
    if ps_model == "logit":
        fit = fit_logit(x_train, t_train)
        return _predict_logit, fit["beta"]
    fit = fit_probit(x_train, t_train)
    return _predict_probit, fit["beta"]


def _aipw_nuisance(x, y, t, train, test, outcome_x, outcome_model, ps_model):
    if not np.any(train & (t == 1.0)) or not np.any(train & (t == 0.0)):
        raise ValueError("each cross-fitting training fold must contain both arms")
    ps_predict, ps_beta = _aipw_propensity_fit(ps_model, x[train], t[train])
    e_test = ps_predict(ps_beta, x[test])
    mu1 = np.empty(int(np.sum(test)), dtype=np.float64)
    mu0 = np.empty(int(np.sum(test)), dtype=np.float64)
    for arm, target in ((1.0, mu1), (0.0, mu0)):
        arm_train = train & (t == arm)
        if int(np.sum(arm_train)) < 3:
            target[:] = float(np.mean(y[arm_train]))
        else:
            coef = _aipw_outcome_fit(outcome_x[arm_train], y[arm_train], outcome_model)
            target[:] = _aipw_outcome_predict(coef, outcome_x[test], outcome_model)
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
    outcome_name = str(outcome_model).strip().lower()
    outcome_options = ("linear", "logit", "probit", "poisson")
    if outcome_name not in outcome_options:
        return UnsupportedOperation(
            "aipw",
            "outcome_model=%r is not implemented" % outcome_model,
            alternatives=["use outcome_model='linear' or call aipw with a supported GLM"],
            supported_options=outcome_options,
        )
    ps_name = str(ps_model).strip().lower()
    ps_options = ("logit", "probit")
    if ps_name not in ps_options:
        return UnsupportedOperation(
            "aipw",
            "ps_model=%r is not implemented" % ps_model,
            alternatives=["use ps_model='logit' or ps_model='probit'"],
            supported_options=ps_options,
        )
    if outcome_name in ("logit", "probit") and (
            float(np.min(y_arr)) < 0.0 or float(np.max(y_arr)) > 1.0):
        raise ValueError(
            "outcome_model=%r requires an outcome in [0, 1]" % outcome_name
        )
    if outcome_name == "poisson" and float(np.min(y_arr)) < 0.0:
        raise ValueError("outcome_model='poisson' requires a non-negative outcome")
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
            e_test, m0_test, m1_test = _aipw_nuisance(
                xp, y_arr, t_arr, train, test, xo, outcome_name, ps_name,
            )
            e_hat[test] = e_test
            mu0_hat[test] = m0_test
            mu1_hat[test] = m1_test
    else:
        ps_predict, ps_beta = _aipw_propensity_fit(ps_name, xp, t_arr)
        e_hat[:] = ps_predict(ps_beta, xp)
        for arm, target in ((1.0, mu1_hat), (0.0, mu0_hat)):
            arm_mask = t_arr == arm
            if int(np.sum(arm_mask)) < 3:
                target[:] = float(np.mean(y_arr[arm_mask]))
            else:
                coef = _aipw_outcome_fit(xo[arm_mask], y_arr[arm_mask], outcome_name)
                target[:] = _aipw_outcome_predict(coef, xo, outcome_name)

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
            "outcome_model": outcome_name,
            "ps_model": ps_name,
        },
    )


class MatchResult(object):
    """Balanced 1:k propensity-score match result."""

    def __init__(self, *, estimate, se, matched_treated, matched_control,
                 match_weights, controls_per_treated, n_treated_input,
                 n_dropped, caliper, k, replace, balance, n_obs=None,
                 treat=None, treated_indices=None):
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
        indices = [self.matched_treated, self.matched_control]
        inferred = int(max((int(np.max(idx)) for idx in indices if idx.size), default=-1)) + 1
        self.n_obs = inferred if n_obs is None else int(n_obs)
        self.treat_input = None if treat is None else np.asarray(treat, dtype=np.float64).reshape(-1)
        if treated_indices is None:
            self.treated_indices = np.arange(self.n_obs, dtype=np.int64)[
                self.treat_input == 1.0
            ] if self.treat_input is not None else np.arange(self.n_obs, dtype=np.int64)
        else:
            self.treated_indices = np.asarray(treated_indices, dtype=np.int64)
        if self.treat_input is not None and self.treat_input.shape[0] != self.n_obs:
            raise ValueError("treat must have one entry per observation")
        if self.controls_per_treated.shape[0] != self.n_matched:
            raise ValueError("controls_per_treated must match matched_treated")
        if int(np.sum(self.controls_per_treated)) != int(self.matched_control.shape[0]):
            raise ValueError("matched_control must contain controls_per_treated entries per pair")
        self.pair_id = np.arange(1, self.n_matched + 1, dtype=np.int64)
        control_pair = np.repeat(self.pair_id, self.controls_per_treated)
        self.control_pair_id = control_pair
        self.matched_mask = np.zeros(self.n_obs, dtype=bool)
        self.matched_mask[self.matched_treated] = True
        self.matched_mask[self.matched_control] = True
        unit_weights = np.zeros(self.n_obs, dtype=np.float64)
        if self.n_matched > 0:
            unit_weights[self.matched_treated] = 1.0 / float(self.n_matched)
        control_counts = np.bincount(self.matched_control, minlength=self.n_obs).astype(np.float64)
        total_controls = float(np.sum(control_counts))
        if total_controls > 0.0:
            unit_weights += control_counts / total_controls
        self.weights = unit_weights

    @property
    def match_pairs(self):
        pair_id = np.repeat(self.pair_id, self.controls_per_treated)
        treated_index = np.repeat(self.matched_treated, self.controls_per_treated)
        control_slot = np.concatenate([
            np.arange(1, int(count) + 1, dtype=np.int64)
            for count in self.controls_per_treated.tolist()
        ]) if self.n_matched > 0 else np.empty(0, dtype=np.int64)
        return {
            "pair_id": pair_id,
            "treated_index": treated_index,
            "control_index": self.matched_control.copy(),
            "control_slot": control_slot,
        }

    def balance_table(self, covariates, *, columns=None, threshold=0.1):
        """Weighted balance table on the original sample using ATT weights."""
        if self.treat_input is None:
            raise ValueError("treat input is required for balance_table")
        from .diagnostics import balance_table as _balance_table
        return _balance_table(
            covariates, self.treat_input, weights=self.weights,
            columns=columns, threshold=threshold,
        )

    def matched_indices(self):
        indices = np.unique(np.concatenate([
            self.matched_treated, self.matched_control,
        ])) if self.matched_control.size else np.unique(self.matched_treated)
        return indices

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
        dist_mat = None
    exact_arr = None if exact is None else np.asarray(exact)
    if exact_arr is not None and exact_arr.shape[0] != n:
        raise ValueError("exact must have one entry per observation")
    treated_idx = np.flatnonzero(t_arr == 1.0)
    control_idx = np.flatnonzero(t_arr == 0.0)
    if treated_idx.size == 0 or control_idx.size == 0:
        raise ValueError("both treatment arms must contain observations")

    if dist_mat is None and exact_arr is None and replace and k == 1:
        ctrl_scores = s_arr[control_idx]
        order = np.argsort(ctrl_scores, kind="stable")
        sorted_scores = ctrl_scores[order]
        sorted_ctrl = control_idx[order]
        n_ctrl = sorted_ctrl.size
        t_scores = s_arr[treated_idx]
        pos = np.searchsorted(sorted_scores, t_scores, side="left")
        right_pos = np.minimum(pos, n_ctrl - 1)
        left_pos = np.maximum(pos - 1, 0)
        has_right = pos < n_ctrl
        has_left = pos > 0
        inf = float("inf")
        right_dist = np.where(
            has_right, sorted_scores[right_pos] - t_scores, inf
        )
        left_score = sorted_scores[left_pos]
        left_dist = np.where(has_left, t_scores - left_score, inf)
        left_start = np.searchsorted(sorted_scores, left_score, side="left")
        left_row = sorted_ctrl[left_start]
        right_row = sorted_ctrl[right_pos]
        choose_right = right_dist < left_dist
        equal_dist = (~choose_right) & (left_dist == right_dist) & has_left & has_right
        choose_right = choose_right | (equal_dist & (right_row < left_row))
        chosen_row = np.where(choose_right, right_row, left_row)
        chosen_dist = np.where(choose_right, right_dist, left_dist)
        valid = chosen_dist <= caliper if caliper is not None else np.ones(
            treated_idx.size, dtype=bool
        )
        matched_t = treated_idx[valid]
        matched_c = chosen_row[valid].astype(np.int64, copy=False)
        controls_per = np.ones(matched_t.size, dtype=np.int64)
        n_matched = matched_t.size
        if n_matched == 0:
            raise ValueError("no treated units could be matched under the constraints")
        diff_vals = y_arr[matched_t] - y_arr[matched_c]
        att = float(diff_vals.mean())
        if n_matched > 1:
            se = float(diff_vals.std(ddof=1) / math.sqrt(float(n_matched)))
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
            balance = standardized_mean_differences(
                x, t_arr, weights=match_w, columns=columns
            )
        return MatchResult(
            estimate=att, se=se, matched_treated=matched_t,
            matched_control=matched_c,
            match_weights=np.ones(matched_c.shape[0], dtype=np.float64),
            controls_per_treated=controls_per,
            n_treated_input=int(treated_idx.size),
            n_dropped=int(treated_idx.size - n_matched), caliper=caliper, k=k,
            replace=bool(replace), balance=balance, n_obs=n, treat=t_arr,
            treated_indices=treated_idx,
        )

    used = np.zeros(n, dtype=bool)
    matched_t = []
    matched_c = []
    controls_per = []
    diff_rows = []
    for i in treated_idx:
        candidates = control_idx
        if exact_arr is not None:
            candidates = candidates[exact_arr[candidates] == exact_arr[i]]
        if not replace:
            candidates = candidates[~used[candidates]]
        if candidates.size == 0:
            continue
        if dist_mat is not None:
            dists = dist_mat[i, candidates]
        else:
            dists = np.abs(s_arr[i] - s_arr[candidates])
        if caliper is not None:
            keep = dists <= caliper
            candidates = candidates[keep]
            dists = dists[keep]
        if candidates.size < k:
            continue
        if k == 1:
            local = int(np.argmin(dists))
            chosen = candidates[local:local + 1]
        else:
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
        replace=bool(replace), balance=balance, n_obs=n, treat=t_arr,
        treated_indices=treated_idx,
    )