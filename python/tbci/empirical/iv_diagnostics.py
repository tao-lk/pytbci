"""Instrumental-variable and DML-IV diagnostics.

Weak-instrument tests, Anderson-Rubin inference and exclusion-restriction
sensitivity operate on the observed outcome, endogenous regressor, excluded
instruments and optional covariates. Diagnostic functions do not alter the
estimator and do not introduce identifying assumptions beyond the IV model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._distributions import (
    chi2_ppf,
    chi2_pvalue,
    f_ppf,
    f_pvalue,
    normal_ppf,
)
from ._unsupported import UnsupportedOperation, is_unsupported
from .iv import IV2SLS
from .randomization import _as_float_1d


def _as_2d(values, name, n):
    if values is None:
        return np.empty((n, 0), dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ValueError("%s must be two-dimensional with %d rows" % (name, n))
    if arr.shape[1] == 0:
        raise ValueError("%s must contain at least one column" % name)
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain finite values" % name)
    return arr


def _prepare_iv(y, d, z, covariates=None):
    y_arr = _as_float_1d(y, "y")
    n = y_arr.shape[0]
    d_arr = _as_float_1d(d, "d", n)
    z_arr = _as_2d(z, "z", n)
    cov = _as_2d(covariates, "covariates", n)
    x_design = np.column_stack([np.ones(n, dtype=np.float64), cov])
    return y_arr, d_arr, z_arr, cov, x_design


def _residualize(values, design):
    arr = np.asarray(values, dtype=np.float64)
    beta = np.linalg.lstsq(design, arr, rcond=None)[0]
    return arr - design @ beta


def _state(y, d, z, covariates=None):
    y_arr, d_arr, z_arr, cov, x_design = _prepare_iv(y, d, z, covariates)
    y_t = _residualize(y_arr, x_design)
    d_t = _residualize(d_arr, x_design)
    z_t = _residualize(z_arr, x_design)
    return y_arr, d_arr, z_arr, cov, x_design, y_t, d_t, z_t


@dataclass
class FirstStageFResult:
    f_stat: float
    df1: int
    df2: int
    pvalue: float
    partial_r2: float
    nobs: int
    cov_type: str
    weak: bool
    threshold: float

    def as_dict(self):
        return {
            "f_stat": float(self.f_stat),
            "df1": int(self.df1),
            "df2": int(self.df2),
            "pvalue": float(self.pvalue),
            "partial_r2": float(self.partial_r2),
            "nobs": int(self.nobs),
            "cov_type": self.cov_type,
            "weak": bool(self.weak),
            "threshold": float(self.threshold),
        }


def first_stage_f(y, d, z, covariates=None, *, cov_type="classic", threshold=10.0):
    """First-stage F test for excluded instruments.

    ``cov_type="classic"`` reports the homoskedastic F statistic
    ``pi' (Z_t' Z_t) pi / (k_z * sigma^2)`` with degrees of freedom
    ``(k_z, n - k_x - k_z)``. ``cov_type`` in ``"HC0"`` or ``"HC1"``
    reports the heteroskedasticity-robust Wald F statistic divided by
    ``k_z``. The threshold is a screening flag, not a formal decision rule.
    """
    y_arr, d_arr, z_arr, cov, x_design, y_t, d_t, z_t = _state(
        y, d, z, covariates
    )
    n = y_arr.shape[0]
    kz = z_arr.shape[1]
    kx = x_design.shape[1]
    df2 = n - kx - kz
    if df2 <= 0:
        raise ValueError("not enough observations for first-stage inference")
    ztz = z_t.T @ z_t
    try:
        ztz_inv = np.linalg.inv(ztz)
    except np.linalg.LinAlgError:
        raise ValueError("instrument matrix after partialling out is singular")
    pi_hat = ztz_inv @ (z_t.T @ d_t)
    eta = d_t - z_t @ pi_hat
    rss = float(eta @ eta)
    tss = float(d_t @ d_t)
    partial_r2 = 1.0 - rss / tss if tss > 0.0 else float("nan")
    cov_name = str(cov_type).strip().lower().replace("robust", "hc1")
    if cov_name in ("classic", "nonrobust", "unadjusted"):
        sigma2 = rss / float(df2)
        if sigma2 <= 0.0:
            raise ValueError("first-stage residual variance is zero")
        stat = float(pi_hat @ ztz @ pi_hat) / (float(kz) * sigma2)
        pvalue = float(f_pvalue(stat, kz, df2))
        label = "classic"
    elif cov_name in ("hc0", "hc1"):
        omega = (z_t * (eta ** 2)[:, None]).T @ z_t
        if cov_name == "hc1":
            omega = omega * (float(n) / float(df2))
        if not np.all(np.isfinite(omega)):
            raise ValueError("first-stage covariance contains non-finite values")
        cov_pi = ztz_inv @ omega @ ztz_inv
        try:
            wald = float(pi_hat @ np.linalg.inv(cov_pi) @ pi_hat)
        except np.linalg.LinAlgError:
            raise ValueError("robust first-stage covariance is singular")
        stat = wald / float(kz)
        pvalue = float(f_pvalue(stat, kz, df2))
        label = cov_name.upper()
    else:
        raise ValueError('cov_type must be "classic", "HC0" or "HC1"')
    return FirstStageFResult(
        f_stat=float(stat),
        df1=int(kz),
        df2=int(df2),
        pvalue=float(pvalue),
        partial_r2=float(partial_r2),
        nobs=int(n),
        cov_type=label,
        weak=bool(stat < float(threshold)),
        threshold=float(threshold),
    )


@dataclass
class EffectiveFResult:
    f_eff: float
    first_stage_f: float
    n_instruments: int
    nobs: int
    vcov: str
    weak: bool
    threshold: float

    def as_dict(self):
        return {
            "f_eff": float(self.f_eff),
            "first_stage_f": float(self.first_stage_f),
            "n_instruments": int(self.n_instruments),
            "nobs": int(self.nobs),
            "vcov": self.vcov,
            "weak": bool(self.weak),
            "threshold": float(self.threshold),
        }


def effective_f_test(y, d, z, covariates=None, *, vcov="HC1", threshold=10.0):
    """Olea-Pflueger effective F for a single endogenous regressor.

    The robust statistic is ``pi' (Z_t' Z_t) pi / tr(Omega (Z_t' Z_t)^-1)``
    with heteroskedasticity-only meat Omega and HC1 scaling ``n / df_resid``.
    Under homoskedasticity it reduces to the classical first-stage F.
    Cluster-robust effective F is not implemented.
    """
    y_arr, d_arr, z_arr, cov, x_design, y_t, d_t, z_t = _state(
        y, d, z, covariates
    )
    n = y_arr.shape[0]
    kz = z_arr.shape[1]
    kx = x_design.shape[1]
    df2 = n - kx - kz
    if df2 <= 0:
        raise ValueError("not enough observations for effective F inference")
    ztz = z_t.T @ z_t
    try:
        ztz_inv = np.linalg.inv(ztz)
    except np.linalg.LinAlgError:
        raise ValueError("instrument matrix after partialling out is singular")
    pi_hat = ztz_inv @ (z_t.T @ d_t)
    eta = d_t - z_t @ pi_hat
    rss = float(eta @ eta)
    sigma2 = rss / float(df2)
    if sigma2 <= 0.0:
        raise ValueError("first-stage residual variance is zero")
    first_f = float(pi_hat @ ztz @ pi_hat) / (float(kz) * sigma2)
    name = str(vcov).strip().lower().replace("-", "_")
    if name in ("classic", "nonrobust", "unadjusted"):
        omega = sigma2 * ztz
        label = "classic"
    elif name in ("hc0", "hc1"):
        omega = (z_t * (eta ** 2)[:, None]).T @ z_t
        if name == "hc1":
            omega = omega * (float(n) / float(df2))
        label = name.upper()
    else:
        raise ValueError('vcov must be "classic", "HC0" or "HC1"')
    denominator = float(np.trace(omega @ ztz_inv))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("effective F denominator must be positive")
    f_eff = float(pi_hat @ ztz @ pi_hat) / denominator
    return EffectiveFResult(
        f_eff=float(f_eff),
        first_stage_f=float(first_f),
        n_instruments=int(kz),
        nobs=int(n),
        vcov=label,
        weak=bool(f_eff < float(threshold)),
        threshold=float(threshold),
    )


@dataclass
class ARTestResult:
    statistic: float
    df: int
    df_denom: Optional[int]
    pvalue: float
    dist: str
    beta0: float
    cov_type: str

    def as_dict(self):
        return {
            "statistic": float(self.statistic),
            "df": int(self.df),
            "df_denom": None if self.df_denom is None else int(self.df_denom),
            "pvalue": float(self.pvalue),
            "dist": self.dist,
            "beta0": float(self.beta0),
            "cov_type": self.cov_type,
        }


def ar_test(y, d, z, covariates=None, *, beta0=0.0, cov_type="nonrobust"):
    """Anderson-Rubin test of ``beta = beta0``.

    Under ``cov_type="nonrobust"`` the statistic is the classical AR F
    statistic with ``(k_z, n - k_x - k_z)`` degrees of freedom, matching
    the adjusted-variable formula in R ``ivmodel::AR.test``. Under HC1 the
    statistic is a heteroskedasticity-robust Wald chi-squared statistic on
    the instruments in the regression of ``y - beta0 * d`` on covariates
    and instruments.
    """
    y_arr, d_arr, z_arr, cov, x_design, y_t, d_t, z_t = _state(
        y, d, z, covariates
    )
    n = y_arr.shape[0]
    kz = z_arr.shape[1]
    kx = x_design.shape[1]
    df2 = n - kx - kz
    if df2 <= 0:
        raise ValueError("not enough observations for Anderson-Rubin inference")
    beta = float(beta0)
    if not math.isfinite(beta):
        raise ValueError("beta0 must be finite")
    u_t = y_t - beta * d_t
    name = str(cov_type).strip().lower().replace("-", "_")
    if name in ("nonrobust", "classic", "unadjusted"):
        ztz = z_t.T @ z_t
        try:
            ztz_inv = np.linalg.inv(ztz)
        except np.linalg.LinAlgError:
            raise ValueError("instrument matrix after partialling out is singular")
        gamma = ztz_inv @ (z_t.T @ u_t)
        fitted = z_t @ gamma
        rss_u = float(np.sum((u_t - fitted) ** 2))
        rss_r = float(u_t @ u_t)
        if rss_u <= 0.0:
            raise ValueError("unrestricted Anderson-Rubin residual sum is zero")
        stat = ((rss_r - rss_u) / float(kz)) / (rss_u / float(df2))
        stat = max(stat, 0.0)
        return ARTestResult(
            statistic=float(stat),
            df=int(kz),
            df_denom=int(df2),
            pvalue=float(f_pvalue(stat, kz, df2)),
            dist="F",
            beta0=beta,
            cov_type="nonrobust",
        )
    if name in ("hc1", "robust", "hc0"):
        ztz_inv = np.linalg.pinv(z_t.T @ z_t)
        gamma = ztz_inv @ (z_t.T @ u_t)
        residual = u_t - z_t @ gamma
        omega = (z_t * (residual ** 2)[:, None]).T @ z_t
        if name in ("hc1", "robust"):
            omega = omega * (float(n) / float(df2))
        cov_gamma = ztz_inv @ omega @ ztz_inv
        try:
            stat = float(gamma @ np.linalg.inv(cov_gamma) @ gamma)
        except np.linalg.LinAlgError:
            stat = float(gamma @ np.linalg.pinv(cov_gamma) @ gamma)
        stat = max(stat, 0.0)
        return ARTestResult(
            statistic=float(stat),
            df=int(kz),
            df_denom=None,
            pvalue=float(chi2_pvalue(stat, kz)),
            dist="chi2",
            beta0=beta,
            cov_type=name if name != "robust" else "HC1",
        )
    raise ValueError('cov_type must be "nonrobust" or "HC1"')


@dataclass
class ARConfidenceSet:
    intervals: List[tuple]
    bounded: bool
    alpha: float
    cov_type: str
    beta0: float

    def as_dict(self):
        return {
            "intervals": [[None if not math.isfinite(float(lo)) else float(lo),
                           None if not math.isfinite(float(hi)) else float(hi)]
                          for lo, hi in self.intervals],
            "bounded": bool(self.bounded),
            "alpha": float(self.alpha),
            "cov_type": self.cov_type,
            "beta0": float(self.beta0),
        }


def _analytic_ar_set(y, d, z, covariates, alpha):
    y_arr, d_arr, z_arr, cov, x_design, y_t, d_t, z_t = _state(
        y, d, z, covariates
    )
    n = y_arr.shape[0]
    kz = z_arr.shape[1]
    kx = x_design.shape[1]
    df2 = n - kx - kz
    qcrit = float(f_ppf(1.0 - float(alpha), kz, df2))
    cval = float(kz) * qcrit / float(df2)
    q, _ = np.linalg.qr(z_t)
    yp = q @ (q.T @ y_t)
    dp = q @ (q.T @ d_t)
    a = (1.0 + cval) * float(dp @ dp) - cval * float(d_t @ d_t)
    b = 2.0 * cval * float(d_t @ y_t) - 2.0 * (1.0 + cval) * float(dp @ yp)
    c = (1.0 + cval) * float(yp @ yp) - cval * float(y_t @ y_t)
    scale = max(1.0, abs(a), abs(b), abs(c))
    eps = 1e-14 * scale
    if abs(a) <= eps:
        if abs(b) <= eps:
            if c <= eps:
                return [(-math.inf, math.inf)], False
            return [], True
        root = -c / b
        if b > 0.0:
            return [(-math.inf, root)], False
        return [(root, math.inf)], False
    disc = b * b - 4.0 * a * c
    tol = 1e-12 * max(1.0, abs(b * b), abs(4.0 * a * c))
    if disc < -tol:
        if a > 0.0:
            return [], True
        return [(-math.inf, math.inf)], False
    disc = max(disc, 0.0)
    sqrt_disc = math.sqrt(disc)
    r1 = (-b - sqrt_disc) / (2.0 * a)
    r2 = (-b + sqrt_disc) / (2.0 * a)
    low = min(r1, r2)
    high = max(r1, r2)
    if a > 0.0:
        return [(low, high)], True
    return [(-math.inf, low), (high, math.inf)], False


def _robust_ar_grid(y, d, z, covariates, alpha, estimate, se,
                    grid_points, expand):
    scale = max(float(se), 1e-3)
    base = float(estimate) if math.isfinite(estimate) else 0.0
    points = int(grid_points)
    if points < 21:
        raise ValueError("grid_points must be at least 21")
    factor = float(expand)
    if factor <= 1.0:
        raise ValueError("expand must exceed 1")
    for _ in range(8):
        lo = base - factor * scale
        hi = base + factor * scale
        grid = np.linspace(lo, hi, points)
        accepted = []
        for value in grid:
            test = ar_test(y, d, z, covariates, beta0=value, cov_type="HC1")
            accepted.append(bool(test.pvalue > float(alpha)))
        if not accepted[0] and not accepted[-1]:
            break
        factor *= 2.0
    intervals = []
    index = 0
    n_points = len(grid)
    while index < n_points:
        if not accepted[index]:
            index += 1
            continue
        start = index
        while index + 1 < n_points and accepted[index + 1]:
            index += 1
        end = index
        if start == 0:
            lower = -math.inf
        else:
            a_val = grid[start - 1]
            b_val = grid[start]
            for _ in range(40):
                mid = 0.5 * (a_val + b_val)
                p = ar_test(y, d, z, covariates, beta0=mid, cov_type="HC1").pvalue
                if p > float(alpha):
                    b_val = mid
                else:
                    a_val = mid
            lower = 0.5 * (a_val + b_val)
        if end == n_points - 1:
            upper = math.inf
        else:
            a_val = grid[end]
            b_val = grid[end + 1]
            for _ in range(40):
                mid = 0.5 * (a_val + b_val)
                p = ar_test(y, d, z, covariates, beta0=mid, cov_type="HC1").pvalue
                if p > float(alpha):
                    a_val = mid
                else:
                    b_val = mid
            upper = 0.5 * (a_val + b_val)
        intervals.append((float(lower), float(upper)))
        index += 1
    bounded = all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in intervals) and bool(intervals)
    return intervals, bounded


def ar_confidence_set(
    y,
    d,
    z,
    covariates=None,
    *,
    alpha=0.05,
    cov_type="nonrobust",
    estimate=None,
    se=None,
    grid_points=401,
    expand=3.0,
):
    """Weak-instrument robust Anderson-Rubin confidence set.

    The nonrobust path solves the quadratic inequality analytically and
    returns finite intervals or unbounded unions exactly. The HC1 path
    inverts the robust AR test on a grid and refines each accepted boundary
    by bisection. Open outer boundaries are reported as infinite endpoints.
    """
    alpha_value = float(alpha)
    if not 0.0 < alpha_value < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    name = str(cov_type).strip().lower().replace("-", "_")
    if name in ("nonrobust", "classic", "unadjusted"):
        intervals, bounded = _analytic_ar_set(y, d, z, covariates, alpha_value)
        return ARConfidenceSet(
            intervals=intervals,
            bounded=bool(bounded),
            alpha=alpha_value,
            cov_type="nonrobust",
            beta0=0.0,
        )
    if name in ("hc1", "robust", "hc0"):
        if estimate is None or se is None:
            res = _two_stage_fit(y, d, z, covariates)
            estimate = res["estimate"]
            se = res["std_error"]
        intervals, bounded = _robust_ar_grid(
            y, d, z, covariates, alpha_value, estimate, se,
            grid_points, expand,
        )
        return ARConfidenceSet(
            intervals=intervals,
            bounded=bool(bounded),
            alpha=alpha_value,
            cov_type="HC1",
            beta0=0.0,
        )
    raise ValueError('cov_type must be "nonrobust" or "HC1"')


def _two_stage_fit(y, d, z, covariates):
    y_arr, d_arr, z_arr, cov, x_design = _prepare_iv(y, d, z, covariates)
    exog = x_design
    if exog.shape[1] == 0:
        raise ValueError("exog is required")
    model = IV2SLS(y_arr, exog=exog, endog=d_arr, instruments=z_arr)
    fit = model.fit(cov_type="robust")
    if is_unsupported(fit):
        return fit
    estimate = float(fit.params[-1])
    std_error = float(fit.std_errors[-1])
    ci = fit.conf_int(level=0.95)
    if ci.ndim == 2:
        lo, hi = float(ci[-1, 0]), float(ci[-1, 1])
    else:
        lo, hi = float(ci[0]), float(ci[1])
    return {
        "estimate": estimate,
        "std_error": std_error,
        "t_stat": float(fit.tstats[-1]),
        "pvalue": float(fit.pvalues[-1]),
        "ci_lower": lo,
        "ci_upper": hi,
        "nobs": int(fit.nobs),
    }


@dataclass
class SarganResult:
    statistic: float
    df: int
    pvalue: float
    nobs: int
    r2: float
    cov_type: str

    def as_dict(self):
        return {
            "statistic": float(self.statistic),
            "df": int(self.df),
            "pvalue": float(self.pvalue),
            "nobs": int(self.nobs),
            "r2": float(self.r2),
            "cov_type": self.cov_type,
        }


def sargan_test(y, d, z, covariates=None, *, cov_type="classic"):
    """Sargan overidentification test for one endogenous regressor.

    Regresses two-stage least-squares residuals on covariates and all
    instruments; the classical statistic is ``n * R^2`` with
    ``k_z - 1`` degrees of freedom. HC1 uses a robust Wald test of the
    instrument coefficients in that auxiliary regression. Exactly
    identified models return an ``UnsupportedOperation`` because the
    exclusion restriction has no testable overidentifying restrictions.
    """
    y_arr, d_arr, z_arr, cov, x_design = _prepare_iv(y, d, z, covariates)
    n = y_arr.shape[0]
    kz = z_arr.shape[1]
    if kz < 2:
        return UnsupportedOperation(
            "sargan_test",
            "exactly identified models have zero overidentifying restrictions",
            supported_options=["add excluded instruments", "report just-identified IV"],
            alternatives=["dml_iv_diagnostics weak-instrument diagnostics"],
        )
    fit = _two_stage_fit(y, d, z, covariates)
    if is_unsupported(fit):
        return fit
    theta = float(fit["estimate"])
    exog = x_design
    beta_exog = np.linalg.lstsq(exog, y_arr - theta * d_arr, rcond=None)[0]
    residuals = y_arr - theta * d_arr - exog @ beta_exog
    design = np.column_stack([x_design, z_arr])
    gamma = np.linalg.lstsq(design, residuals, rcond=None)[0]
    fitted = design @ gamma
    resid_aux = residuals - fitted
    tss = float(np.sum(residuals ** 2))
    rss = float(np.sum(resid_aux ** 2))
    r2 = 1.0 - rss / tss if tss > 0.0 else 0.0
    name = str(cov_type).strip().lower().replace("-", "_")
    if name in ("classic", "nonrobust", "unadjusted"):
        stat = float(n) * r2
        return SarganResult(
            statistic=stat,
            df=int(kz - 1),
            pvalue=float(chi2_pvalue(stat, kz - 1)),
            nobs=int(n),
            r2=float(r2),
            cov_type="classic",
        )
    if name in ("hc0", "hc1", "robust"):
        # Joint Wald test of excluded instrument coefficients in the
        # residual-on-instruments auxiliary regression.
        bread = np.linalg.pinv(design.T @ design)
        meat = (design * (resid_aux ** 2)[:, None]).T @ design
        if name in ("hc1", "robust"):
            meat = meat * (float(n) / float(max(n - design.shape[1], 1)))
        cov_gamma = bread @ meat @ bread
        q = kz
        sel = slice(design.shape[1] - q, design.shape[1])
        b_sub = gamma[sel]
        cov_sub = cov_gamma[sel, sel]
        try:
            stat = float(b_sub @ np.linalg.inv(cov_sub) @ b_sub)
        except np.linalg.LinAlgError:
            stat = float(b_sub @ np.linalg.pinv(cov_sub) @ b_sub)
        return SarganResult(
            statistic=stat,
            df=int(kz - 1),
            pvalue=float(chi2_pvalue(stat, kz - 1)),
            nobs=int(n),
            r2=float(r2),
            cov_type="HC1",
        )
    raise ValueError('cov_type must be "classic" or "HC1"')


@dataclass
class DirectEffectSensitivity:
    rows: List[Dict[str, float]]
    cov_type: str

    def as_dict(self):
        return {
            "rows": [dict(row) for row in self.rows],
            "cov_type": self.cov_type,
        }


def direct_effect_sensitivity(
    y,
    d,
    z,
    covariates=None,
    *,
    deltas=-0.5,
    cov_type="robust",
):
    """Sensitivity of the IV estimate to an assumed direct instrument effect.

    For a single excluded instrument, a hypothesized direct effect ``delta``
    adjusts the outcome to ``y - delta * z`` before two-stage least squares.
    Multiple instruments require a separate direct effect for each instrument
    and are rejected rather than reduced to an arbitrary scalar.
    """
    y_arr, d_arr, z_arr, cov, x_design = _prepare_iv(y, d, z, covariates)
    if z_arr.shape[1] != 1:
        return UnsupportedOperation(
            "direct_effect_sensitivity",
            "direct effect sensitivity currently requires one excluded instrument",
            supported_options=["single instrument"],
            alternatives=["sargan_test for overidentifying restrictions"],
        )
    values = np.atleast_1d(np.asarray(deltas, dtype=np.float64))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("deltas must be a non-empty finite sequence")
    cov_name = str(cov_type).strip().lower()
    if cov_name in ("nonrobust", "classic", "unadjusted"):
        fit_cov = "unadjusted"
    elif cov_name in ("robust", "hc0", "hc1", "W"):
        fit_cov = "robust"
    else:
        raise ValueError('cov_type must be "robust", "HC1" or "nonrobust"')
    rows = []
    for delta in values.tolist():
        y_adj = y_arr - float(delta) * z_arr[:, 0]
        model = IV2SLS(y_adj, exog=x_design, endog=d_arr, instruments=z_arr)
        fit = model.fit(cov_type=fit_cov)
        if is_unsupported(fit):
            return fit
        index = x_design.shape[1]
        rows.append({
            "delta": float(delta),
            "estimate": float(fit.params[index]),
            "std_error": float(fit.std_errors[index]),
            "ci_lower": float(fit.conf_int(level=0.95)[index, 0]),
            "ci_upper": float(fit.conf_int(level=0.95)[index, 1]),
        })
    return DirectEffectSensitivity(rows=rows, cov_type=fit_cov)


@dataclass
class IVDiagnosticsResult:
    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    first_stage: Optional[FirstStageFResult]
    first_stage_robust: Optional[FirstStageFResult]
    effective_f: Optional[EffectiveFResult]
    ar_test: Optional[ARTestResult]
    ar_ci: Optional[ARConfidenceSet]
    ar_robust_ci: Optional[ARConfidenceSet]
    overid: Any

    def as_dict(self):
        return {
            "estimate": float(self.estimate),
            "std_error": float(self.std_error),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "first_stage": None if self.first_stage is None else self.first_stage.as_dict(),
            "first_stage_robust": None if self.first_stage_robust is None else self.first_stage_robust.as_dict(),
            "effective_f": None if self.effective_f is None else self.effective_f.as_dict(),
            "ar_test": None if self.ar_test is None else self.ar_test.as_dict(),
            "ar_ci": None if self.ar_ci is None else self.ar_ci.as_dict(),
            "ar_robust_ci": None if self.ar_robust_ci is None else self.ar_robust_ci.as_dict(),
            "overid": None if self.overid is None else (
                self.overid.as_dict() if hasattr(self.overid, "as_dict") else self.overid
            ),
        }


def iv_diagnostics(
    y,
    d,
    z,
    covariates=None,
    *,
    beta0=0.0,
    alpha=0.05,
    f_threshold=10.0,
    ar_grid_points=201,
):
    """Collect weak-IV, Anderson-Rubin and overidentification diagnostics."""
    fit = _two_stage_fit(y, d, z, covariates)
    if is_unsupported(fit):
        return fit
    first = first_stage_f(y, d, z, covariates, cov_type="classic",
                          threshold=f_threshold)
    first_robust = first_stage_f(y, d, z, covariates, cov_type="HC1",
                                 threshold=f_threshold)
    effective = effective_f_test(y, d, z, covariates, vcov="HC1",
                                 threshold=f_threshold)
    ar = ar_test(y, d, z, covariates, beta0=beta0, cov_type="nonrobust")
    ar_ci = ar_confidence_set(y, d, z, covariates, alpha=alpha,
                              cov_type="nonrobust")
    ar_robust_ci = ar_confidence_set(
        y, d, z, covariates, alpha=alpha, cov_type="HC1",
        estimate=fit["estimate"], se=fit["std_error"],
        grid_points=ar_grid_points,
    )
    overid = sargan_test(y, d, z, covariates, cov_type="classic")
    return IVDiagnosticsResult(
        estimate=fit["estimate"],
        std_error=fit["std_error"],
        ci_lower=fit["ci_lower"],
        ci_upper=fit["ci_upper"],
        first_stage=first,
        first_stage_robust=first_robust,
        effective_f=effective,
        ar_test=ar,
        ar_ci=ar_ci,
        ar_robust_ci=ar_robust_ci,
        overid=overid,
    )


@dataclass
class DMLIVDiagnostics:
    coefficient: float
    std_error: float
    fold_estimates: List[List[float]]
    leave_one_fold_out: List[float]
    fold_min: float
    fold_max: float
    nuisance_r2: Dict[str, float]
    iv_diagnostics: Optional[IVDiagnosticsResult]

    def as_dict(self):
        return {
            "coefficient": float(self.coefficient),
            "std_error": float(self.std_error),
            "fold_estimates": [[float(v) for v in rep] for rep in self.fold_estimates],
            "leave_one_fold_out": [float(v) for v in self.leave_one_fold_out],
            "fold_min": float(self.fold_min),
            "fold_max": float(self.fold_max),
            "nuisance_r2": dict(self.nuisance_r2),
            "iv_diagnostics": None if self.iv_diagnostics is None else self.iv_diagnostics.as_dict(),
        }


def _fold_diagnostics(result):
    all_psi_a = result.extra.get("all_psi_a")
    all_psi_b = result.extra.get("all_psi_b")
    fold_ids_all = result.extra.get("fold_ids")
    if all_psi_a is None or all_psi_b is None or fold_ids_all is None:
        raise ValueError("result does not store repetition-level scores and fold ids")
    fold_estimates = []
    first_loo = []
    for rep_index, (psi_a, psi_b) in enumerate(zip(all_psi_a, all_psi_b)):
        folds = np.asarray(fold_ids_all[rep_index], dtype=np.int64)
        estimates = []
        for fold in np.unique(folds):
            mask = folds == fold
            denom = float(np.mean(psi_a[mask]))
            if denom == 0.0:
                estimates.append(float("nan"))
            else:
                estimates.append(-float(np.mean(psi_b[mask])) / denom)
        fold_estimates.append(estimates)
        if rep_index == 0:
            for drop in np.unique(folds):
                keep = folds != drop
                denom = float(np.mean(psi_a[keep]))
                if denom == 0.0:
                    first_loo.append(float("nan"))
                else:
                    first_loo.append(-float(np.mean(psi_b[keep])) / denom)
    return fold_estimates, first_loo


def _nuisance_r2(result, y=None, d=None, z=None):
    output = {}
    predictions = result.extra.get("nuisance_predictions")
    if not predictions:
        return output
    first = predictions[0]
    if not isinstance(first, dict):
        return output

    def r2(target, pred):
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1)
        if target.shape != pred.shape or target.size == 0:
            return None
        tss = float(np.sum((target - target.mean()) ** 2))
        if tss <= 0.0:
            return None
        return 1.0 - float(np.sum((target - pred) ** 2)) / tss

    if y is not None and first.get("ml_l") is not None:
        value = r2(y, first["ml_l"])
        if value is not None:
            output["ml_l"] = float(value)
    if d is not None and first.get("ml_r") is not None:
        value = r2(d, first["ml_r"])
        if value is not None:
            output["ml_r"] = float(value)
    if z is not None and first.get("ml_m") is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim == 1:
            z_arr = z_arr.reshape(-1, 1)
        value = r2(z_arr, first["ml_m"])
        if value is not None:
            output["ml_m"] = float(value)
    return output


def dml_iv_diagnostics(
    result,
    y=None,
    d=None,
    z=None,
    covariates=None,
    *,
    beta0=0.0,
    alpha=0.05,
    f_threshold=10.0,
    ar_grid_points=201,
):
    """Diagnostics for a fitted DoubleMLPLIV or DoubleMLIIVM result.

    ``result`` must store ``all_psi_a``, ``all_psi_b`` and repetition-level
    fold ids. Data-based diagnostics require ``y``, ``d`` and ``z``; without
    them the function still reports fold influence and nuisance R-squared
    when the stored predictions match the supplied arrays.
    """
    if is_unsupported(result):
        return result
    method = str(getattr(result, "method", "")).lower()
    if method not in ("pliv", "iivm"):
        return UnsupportedOperation(
            "dml_iv_diagnostics",
            "result is not a DML instrumental-variable estimate",
            supported_options=["DoubleMLPLIV", "DoubleMLIIVM"],
            alternatives=["iv_diagnostics for 2SLS"],
        )
    fold_estimates, loo = _fold_diagnostics(result)
    flat = [v for rep in fold_estimates for v in rep if math.isfinite(v)]
    if not flat:
        fold_min = float("nan")
        fold_max = float("nan")
    else:
        fold_min = float(min(flat))
        fold_max = float(max(flat))
    nuisance = _nuisance_r2(result, y=y, d=d, z=z)
    data_diag = None
    if y is not None and d is not None and z is not None:
        data_diag = iv_diagnostics(
            y, d, z, covariates, beta0=beta0, alpha=alpha,
            f_threshold=f_threshold, ar_grid_points=ar_grid_points,
        )
    return DMLIVDiagnostics(
        coefficient=float(result.theta),
        std_error=float(result.se),
        fold_estimates=fold_estimates,
        leave_one_fold_out=loo,
        fold_min=fold_min,
        fold_max=fold_max,
        nuisance_r2=nuisance,
        iv_diagnostics=data_diag,
    )


@dataclass
class DMLIVSensitivityResult:
    rows: List[Dict[str, Any]]

    def as_dict(self):
        return {"rows": [dict(row) for row in self.rows]}


def dml_iv_sensitivity(
    y,
    d,
    z,
    x,
    *,
    learners=("linear", "ridge"),
    folds=(3, 5),
    random_state=42,
    covariates=None,
    **kwargs
):
    """Compare DML-IV estimates across nuisance learners and fold counts."""
    from .dml import DoubleMLPLIV

    rows = []
    for learner in learners:
        for n_folds in folds:
            try:
                estimate = DoubleMLPLIV(
                    y, d, x, z,
                    ml_l=learner, ml_m=learner, ml_r=learner,
                    n_folds=int(n_folds),
                    random_state=random_state,
                    **kwargs
                ).fit()
                if is_unsupported(estimate):
                    rows.append({
                        "learner": str(learner),
                        "n_folds": int(n_folds),
                        "status": "unsupported",
                        "estimate": None,
                        "std_error": None,
                        "reason": estimate.reason,
                    })
                else:
                    rows.append({
                        "learner": str(learner),
                        "n_folds": int(n_folds),
                        "status": "ok",
                        "estimate": float(estimate.theta),
                        "std_error": float(estimate.se),
                        "reason": "",
                    })
            except Exception as exc:
                rows.append({
                    "learner": str(learner),
                    "n_folds": int(n_folds),
                    "status": "failed",
                    "estimate": None,
                    "std_error": None,
                    "reason": "%s: %s" % (type(exc).__name__, exc),
                })
    return DMLIVSensitivityResult(rows=rows)