"""Sensitivity analysis for omitted variables and double machine learning.

The module implements the Cinelli-Hazlett partial R2 sensitivity framework for
ordinary least squares and the omitted-variable sensitivity analysis of double
machine learning partially linear and interactive regression models. All
numerical routines use only NumPy and the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._distributions import normal_cdf, normal_ppf, t_ppf
from ._unsupported import UnsupportedOperation
from .ols import OLS


def _is_scalar(value):
    return np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0)


def _scalar_or_array(result, scalar_inputs):
    if scalar_inputs:
        arr = np.asarray(result, dtype=np.float64)
        if arr.ndim == 0:
            return float(arr)
    return np.asarray(result, dtype=np.float64)


def _validate_dof(dof):
    arr = np.asarray(dof, dtype=np.float64)
    if arr.ndim != 0 or not np.isfinite(arr) or arr <= 1.0:
        raise ValueError("dof must be a finite scalar greater than 1")
    return int(arr)


def _validate_r2(value, name, allow_one=True):
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain finite values" % name)
    upper = 1.0 if allow_one else 1.0 - 1e-12
    if np.any(arr < 0.0) or np.any(arr > upper):
        raise ValueError("%s must lie between 0 and 1" % name)
    return arr


def _validate_alpha(alpha):
    value = float(alpha)
    if not np.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    return value


def _validate_q(q):
    arr = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("q must be a positive finite number")
    return arr


def partial_r2(t_statistic=None, dof=None):
    """Compute partial R2 from a t statistic and residual degrees of freedom."""
    if t_statistic is None or dof is None:
        raise ValueError("t_statistic and dof are required")
    dof = _validate_dof(dof)
    t_arr = np.asarray(t_statistic, dtype=np.float64)
    result = t_arr * t_arr / (t_arr * t_arr + float(dof))
    return _scalar_or_array(result, _is_scalar(t_statistic))


def partial_f2(t_statistic=None, dof=None):
    """Compute Cohen partial f2 from a t statistic and residual degrees of freedom."""
    if t_statistic is None or dof is None:
        raise ValueError("t_statistic and dof are required")
    dof = _validate_dof(dof)
    t_arr = np.asarray(t_statistic, dtype=np.float64)
    result = t_arr * t_arr / float(dof)
    return _scalar_or_array(result, _is_scalar(t_statistic))


def robustness_value(t_statistic, dof, q=1.0, alpha=0.05):
    """Compute the Cinelli-Hazlett robustness value RV_q or RV_qalpha.

    The implementation follows the numerical definitions used by the R package
    sensemakr. Values with fqa below zero return zero. The extreme robustness
    branch is used when the partial R2 constraint does not bind.
    """
    dof = _validate_dof(dof)
    if t_statistic is None:
        raise ValueError("t_statistic is required")
    q_arr = _validate_q(q)
    alpha = _validate_alpha(alpha)
    t_arr = np.asarray(t_statistic, dtype=np.float64)
    scalar_input = _is_scalar(t_statistic) and q_arr.ndim == 0
    t_arr, q_b = np.broadcast_arrays(t_arr, q_arr)
    fq = q_b * np.abs(t_arr / np.sqrt(float(dof)))
    if alpha == 1.0:
        f_crit = np.zeros_like(fq)
    else:
        f_crit = abs(float(t_ppf(alpha / 2.0, dof - 1))) / np.sqrt(float(dof - 1))
    fqa = fq - f_crit
    with np.errstate(divide="ignore", invalid="ignore"):
        rv_binding = 0.5 * (
            np.sqrt(fqa ** 4 + 4.0 * fqa ** 2) - fqa ** 2
        )
        rv_extreme = (fq ** 2 - f_crit ** 2) / (1.0 + fq ** 2)
    use_extreme = (fqa > 0.0) & (f_crit > 0.0) & (
        fq > 1.0 / np.where(f_crit > 0.0, f_crit, 1.0)
    )
    out = np.where(
        fqa < 0.0,
        0.0,
        np.where(use_extreme, rv_extreme, rv_binding),
    )
    out = np.where(np.isfinite(t_arr), out, np.nan)
    return _scalar_or_array(out, scalar_input)


def _bias_factor(r2dz_x, r2yz_dx):
    return np.sqrt(r2yz_dx * r2dz_x / (1.0 - r2dz_x))


def adjusted_estimate(estimate, se, dof, r2dz_x, r2yz_dx, reduce=True):
    """Compute the bias-adjusted estimate under partial R2 confounding."""
    dof = _validate_dof(dof)
    if not _is_scalar(estimate):
        raise ValueError("estimate must be a single number")
    if not _is_scalar(se):
        raise ValueError("se must be a single number")
    estimate = float(estimate)
    se = float(se)
    if not np.isfinite(estimate) or not np.isfinite(se) or se <= 0.0:
        raise ValueError("estimate must be finite and se must be positive")
    r2dz_arr = _validate_r2(r2dz_x, "r2dz_x", allow_one=False)
    r2yz_arr = _validate_r2(r2yz_dx, "r2yz_dx")
    r2dz_b, r2yz_b = np.broadcast_arrays(r2dz_arr, r2yz_arr)
    bias = _bias_factor(r2dz_b, r2yz_b) * se * np.sqrt(float(dof))
    sign = 1.0 if estimate >= 0.0 else -1.0
    if reduce:
        out = sign * (abs(estimate) - bias)
    else:
        out = sign * (abs(estimate) + bias)
    scalar_input = _is_scalar(r2dz_x) and _is_scalar(r2yz_dx)
    return _scalar_or_array(out, scalar_input)


def adjusted_se(se, dof, r2dz_x, r2yz_dx):
    """Compute the bias-adjusted standard error under partial R2 confounding."""
    dof = _validate_dof(dof)
    if not _is_scalar(se):
        raise ValueError("se must be a single number")
    se = float(se)
    if not np.isfinite(se) or se <= 0.0:
        raise ValueError("se must be positive and finite")
    r2dz_arr = _validate_r2(r2dz_x, "r2dz_x", allow_one=False)
    r2yz_arr = _validate_r2(r2yz_dx, "r2yz_dx")
    r2dz_b, r2yz_b = np.broadcast_arrays(r2dz_arr, r2yz_arr)
    factor = np.sqrt((1.0 - r2yz_b) / (1.0 - r2dz_b))
    out = factor * se * np.sqrt(float(dof) / float(dof - 1))
    scalar_input = _is_scalar(r2dz_x) and _is_scalar(r2yz_dx)
    return _scalar_or_array(out, scalar_input)


def adjusted_t(estimate, se, dof, r2dz_x, r2yz_dx, reduce=True, h0=0.0):
    """Compute the bias-adjusted t statistic for a null hypothesis h0."""
    new_estimate = adjusted_estimate(
        estimate, se, dof, r2dz_x, r2yz_dx, reduce=reduce
    )
    new_se = adjusted_se(se, dof, r2dz_x, r2yz_dx)
    out = (np.asarray(new_estimate, dtype=np.float64) - float(h0)) / np.asarray(
        new_se, dtype=np.float64
    )
    scalar_input = _is_scalar(r2dz_x) and _is_scalar(r2yz_dx)
    return _scalar_or_array(out, scalar_input)


@dataclass
class SensitivityStats:
    """Summary sensitivity statistics for one regression coefficient."""

    treatment: str
    estimate: float
    se: float
    dof: int
    q: float
    alpha: float
    reduce: bool
    h0: float
    t_statistic: float
    original_t: float
    r2yd_x: float
    rv_q: float
    rv_qa: float
    f2yd_x: float

    def to_dict(self):
        return {
            "treatment": self.treatment,
            "estimate": self.estimate,
            "se": self.se,
            "dof": self.dof,
            "q": self.q,
            "alpha": self.alpha,
            "reduce": self.reduce,
            "h0": self.h0,
            "t_statistic": self.t_statistic,
            "original_t": self.original_t,
            "r2yd_x": self.r2yd_x,
            "rv_q": self.rv_q,
            "rv_qa": self.rv_qa,
            "f2yd_x": self.f2yd_x,
        }


def sensitivity_stats(
    estimate,
    se,
    dof,
    treatment="treatment",
    q=1.0,
    alpha=0.05,
    reduce=True,
):
    """Compute partial R2, robustness values and Cohen f2 for a coefficient."""
    dof = _validate_dof(dof)
    if not _is_scalar(estimate) or not _is_scalar(se):
        raise ValueError("estimate and se must be single numbers")
    estimate = float(estimate)
    se = float(se)
    if not np.isfinite(estimate) or not np.isfinite(se) or se <= 0.0:
        raise ValueError("estimate must be finite and se must be positive")
    if not isinstance(reduce, bool):
        raise TypeError("reduce must be boolean")
    if not _is_scalar(q):
        raise ValueError("q must be a single number")
    q = float(_validate_q(q))
    alpha = _validate_alpha(alpha)
    if reduce:
        h0 = estimate * (1.0 - q)
    else:
        h0 = estimate * (1.0 + q)
    original_t = estimate / se
    t_statistic = (estimate - h0) / se
    r2 = float(partial_r2(original_t, dof))
    rv_q = float(robustness_value(original_t, dof, q=q, alpha=1.0))
    rv_qa = float(robustness_value(original_t, dof, q=q, alpha=alpha))
    f2 = float(partial_f2(original_t, dof))
    return SensitivityStats(
        treatment=str(treatment),
        estimate=estimate,
        se=se,
        dof=dof,
        q=q,
        alpha=alpha,
        reduce=reduce,
        h0=float(h0),
        t_statistic=float(t_statistic),
        original_t=float(original_t),
        r2yd_x=r2,
        rv_q=rv_q,
        rv_qa=rv_qa,
        f2yd_x=f2,
    )


def _format_multiplier(value):
    rounded = round(float(value), 2)
    text = ("%.2f" % rounded).rstrip("0").rstrip(".")
    return text if text else "0"


def _bound_label(name, kd, ky):
    if name is None:
        return "manual"
    if float(kd) == float(ky):
        multiplier = _format_multiplier(ky)
    else:
        multiplier = "%s/%s" % (
            _format_multiplier(kd),
            _format_multiplier(ky),
        )
    return "%sx %s" % (multiplier, name)


def _partial_r2_from_result(result, covariates):
    names = list(result.names)
    if isinstance(covariates, str):
        covariates = [covariates]
    covariates = list(covariates)
    for name in covariates:
        if name not in names:
            raise ValueError("unknown covariate %r" % name)
    indices = [names.index(name) for name in covariates]
    coefs = np.asarray(result.params[indices], dtype=np.float64)
    cov = np.asarray(result.cov[np.ix_(indices, indices)], dtype=np.float64)
    dof = int(result.df_resid)
    try:
        solved = np.linalg.solve(cov, coefs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance matrix of benchmark covariates is singular") from exc
    wald = float(coefs @ solved)
    df_num = len(indices)
    f_stat = wald / float(df_num)
    r2 = (f_stat * df_num) / (f_stat * df_num + float(dof))
    return float(r2)


def _prepare_bound_inputs(benchmark_covariates, kd, ky):
    if benchmark_covariates is None:
        return []
    if isinstance(benchmark_covariates, str):
        items = [(benchmark_covariates, [benchmark_covariates])]
    elif isinstance(benchmark_covariates, dict):
        items = []
        for label, cols in benchmark_covariates.items():
            if isinstance(cols, str):
                cols_list = [cols]
            elif isinstance(cols, (list, tuple)):
                cols_list = [str(col) for col in cols]
            else:
                raise TypeError("benchmark covariate groups must be strings or sequences of strings")
            items.append((str(label), cols_list))
    elif isinstance(benchmark_covariates, (list, tuple)):
        items = []
        for entry in benchmark_covariates:
            if isinstance(entry, str):
                items.append((entry, [entry]))
            elif isinstance(entry, (list, tuple)):
                cols = [str(col) for col in entry]
                if not cols:
                    raise ValueError("benchmark covariate groups must not be empty")
                items.append(("+".join(cols), cols))
            else:
                raise TypeError("benchmark covariates must be strings or sequences")
    else:
        raise TypeError("benchmark_covariates must be a string, sequence or mapping")
    if ky is None:
        ky = kd
    kd_arr = np.atleast_1d(np.asarray(kd, dtype=np.float64))
    ky_arr = np.atleast_1d(np.asarray(ky, dtype=np.float64))
    if kd_arr.ndim != 1 or ky_arr.ndim != 1:
        raise ValueError("kd and ky must be scalars or one-dimensional sequences")
    if kd_arr.size == 1 and ky_arr.size > 1:
        kd_arr = np.full(ky_arr.shape, kd_arr[0], dtype=np.float64)
    if ky_arr.size == 1 and kd_arr.size > 1:
        ky_arr = np.full(kd_arr.shape, ky_arr[0], dtype=np.float64)
    if kd_arr.size != ky_arr.size:
        raise ValueError("kd and ky must have the same length")
    if not np.all(np.isfinite(kd_arr)) or not np.all(np.isfinite(ky_arr)):
        raise ValueError("kd and ky must be finite")
    if np.any(kd_arr <= 0.0) or np.any(ky_arr < 0.0):
        raise ValueError("kd must be positive and ky must be nonnegative")
    return items, kd_arr, ky_arr


def ovb_partial_r2_bound(
    r2dxj_x,
    r2yxj_dx,
    kd=1.0,
    ky=None,
    bound_label="manual",
):
    """Compute Cinelli-Hazlett partial R2 bounds for benchmark covariates."""
    if ky is None:
        ky = kd
    r2dx = _validate_r2(r2dxj_x, "r2dxj_x")
    r2yx = _validate_r2(r2yxj_dx, "r2yxj_dx")
    r2dx_arr, r2yx_arr = np.broadcast_arrays(r2dx, r2yx)
    if r2dx_arr.ndim == 0:
        r2dx_arr = r2dx_arr.reshape(1)
        r2yx_arr = r2yx_arr.reshape(1)
    kd_arr = np.atleast_1d(np.asarray(kd, dtype=np.float64))
    ky_arr = np.atleast_1d(np.asarray(ky, dtype=np.float64))
    if kd_arr.size == 1:
        kd_arr = np.full(r2dx_arr.shape, float(kd_arr[0]), dtype=np.float64)
    if ky_arr.size == 1:
        ky_arr = np.full(r2dx_arr.shape, float(ky_arr[0]), dtype=np.float64)
    if kd_arr.shape != r2dx_arr.shape or ky_arr.shape != r2dx_arr.shape:
        raise ValueError("kd and ky must match the benchmark covariate length")
    r2dz = kd_arr * (r2dx_arr / (1.0 - r2dx_arr))
    if np.any(r2dz >= 1.0):
        raise ValueError(
            "implied bound on r2dz_x is at least 1, use a smaller kd"
        )
    r2zxj = kd_arr * (r2dx_arr ** 2) / (
        (1.0 - kd_arr * r2dx_arr) * (1.0 - r2dx_arr)
    )
    if np.any(r2zxj >= 1.0):
        raise ValueError("implied bound on r2zxj_x is at least 1, use a smaller kd")
    r2yz = ((np.sqrt(ky_arr) + np.sqrt(r2zxj)) / np.sqrt(1.0 - r2zxj)) ** 2 * (
        r2yx_arr / (1.0 - r2yx_arr)
    )
    if np.any(r2yz > 1.0):
        import warnings
        warnings.warn(
            "implied bound on r2yz_dx exceeds 1 and is set to 1",
            RuntimeWarning,
            stacklevel=2,
        )
        r2yz = np.minimum(r2yz, 1.0)
    labels = bound_label
    if isinstance(labels, str):
        labels = [labels] * r2dz.size
    elif len(labels) != r2dz.size:
        raise ValueError("bound_label length must match the number of bounds")
    rows = []
    for index in range(r2dz.size):
        rows.append({
            "bound_label": labels[index],
            "r2dz_x": float(r2dz.flat[index]),
            "r2yz_dx": float(r2yz.flat[index]),
        })
    return rows


def _ols_benchmark_partial_r2(result, treatment, benchmark_covariates):
    model = getattr(result, "model", None)
    if model is None or not hasattr(model, "_x") or not hasattr(model, "_y"):
        raise ValueError("the OLS result does not expose its design matrix")
    x = np.asarray(model._x, dtype=np.float64)
    y = np.asarray(model._y, dtype=np.float64)
    names = list(result.names)
    if x.shape[1] != len(names):
        raise ValueError("design matrix columns do not match result names")
    if treatment not in names:
        raise ValueError("unknown treatment %r" % treatment)
    if len(y) != x.shape[0]:
        raise ValueError("design matrix and outcome lengths differ")
    treat_index = names.index(treatment)
    d = x[:, treat_index]
    other_indices = [i for i in range(x.shape[1]) if i != treat_index]
    other_x = x[:, other_indices]
    other_names = [names[i] for i in other_indices]
    constant_present = any(
        np.allclose(other_x[:, j], other_x[0, j]) for j in range(other_x.shape[1])
    )
    if not constant_present:
        other_x = np.column_stack([np.ones(x.shape[0], dtype=np.float64), other_x])
        other_names = ["const"] + other_names
    treatment_model = OLS(
        d,
        other_x,
        columns=other_names,
    ).fit(cov_type="nonrobust")
    items, kd_arr, ky_arr = _prepare_bound_inputs(
        benchmark_covariates, 1.0, None
    )
    return treatment_model, items, kd_arr[0], ky_arr[0]


@dataclass
class SensitivityResult:
    """Sensitivity statistics and optional benchmark bounds for an OLS result."""

    stats: SensitivityStats
    bounds: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def treatment(self):
        return self.stats.treatment

    @property
    def estimate(self):
        return self.stats.estimate

    @property
    def se(self):
        return self.stats.se

    def to_dict(self):
        return {
            "stats": self.stats.to_dict(),
            "bounds": [dict(row) for row in self.bounds],
        }


def ovb_bounds(
    result,
    treatment,
    benchmark_covariates,
    kd=1.0,
    ky=None,
    alpha=0.05,
    h0=0.0,
    reduce=True,
):
    """Compute benchmark bounds and bias-adjusted estimates for an OLS result."""
    support = _ols_support_check(result)
    if support is not None:
        raise ValueError(support.reason)
    treatment = str(treatment)
    alpha = _validate_alpha(alpha)
    if not isinstance(reduce, bool):
        raise TypeError("reduce must be boolean")
    model = getattr(result, "model", None)
    if model is None or not hasattr(model, "_x") or not hasattr(model, "_y"):
        raise ValueError("the OLS result does not expose its design matrix")
    x = np.asarray(model._x, dtype=np.float64)
    names = list(result.names)
    if treatment not in names:
        raise ValueError("unknown treatment %r" % treatment)
    dof = int(result.df_resid)
    estimate = float(result.params[names.index(treatment)])
    se = float(result.std_errors[names.index(treatment)])
    if not np.isfinite(se) or se <= 0.0:
        raise ValueError("treatment standard error must be positive")
    if ky is None:
        ky = kd
    items = _prepare_bound_items_only(benchmark_covariates)
    kd_arr = np.atleast_1d(np.asarray(kd, dtype=np.float64))
    ky_arr = np.atleast_1d(np.asarray(ky, dtype=np.float64))
    if kd_arr.size == 1 and ky_arr.size > 1:
        kd_arr = np.full(ky_arr.shape, kd_arr[0], dtype=np.float64)
    if ky_arr.size == 1 and kd_arr.size > 1:
        ky_arr = np.full(kd_arr.shape, ky_arr[0], dtype=np.float64)
    if kd_arr.size != ky_arr.size:
        raise ValueError("kd and ky must have the same length")
    if not np.all(np.isfinite(kd_arr)) or not np.all(np.isfinite(ky_arr)):
        raise ValueError("kd and ky must be finite")
    if np.any(kd_arr <= 0.0) or np.any(ky_arr < 0.0):
        raise ValueError("kd must be positive and ky must be nonnegative")
    treat_index = names.index(treatment)
    d = x[:, treat_index]
    other_indices = [i for i in range(x.shape[1]) if i != treat_index]
    other_x = x[:, other_indices]
    other_names = [names[i] for i in other_indices]
    constant_present = any(
        np.allclose(other_x[:, j], other_x[0, j]) for j in range(other_x.shape[1])
    )
    if not constant_present:
        other_x = np.column_stack([np.ones(x.shape[0], dtype=np.float64), other_x])
        other_names = ["const"] + other_names
    treatment_model = OLS(d, other_x, columns=other_names).fit(cov_type="nonrobust")
    rows = []
    for label, cols in items:
        r2_y = _partial_r2_from_result(result, cols)
        r2_d = _partial_r2_from_result(treatment_model, cols)
        for index in range(kd_arr.size):
            row = ovb_partial_r2_bound(
                r2_d,
                r2_y,
                kd=float(kd_arr[index]),
                ky=float(ky_arr[index]),
                bound_label=_bound_label(label, kd_arr[index], ky_arr[index]),
            )[0]
            adj_est = adjusted_estimate(
                estimate,
                se,
                dof,
                row["r2dz_x"],
                row["r2yz_dx"],
                reduce=reduce,
            )
            adj_se = adjusted_se(se, dof, row["r2dz_x"], row["r2yz_dx"])
            adj_t = adjusted_t(
                estimate,
                se,
                dof,
                row["r2dz_x"],
                row["r2yz_dx"],
                reduce=reduce,
                h0=h0,
            )
            crit = abs(float(t_ppf(alpha / 2.0, dof)))
            row.update({
                "treatment": treatment,
                "adjusted_estimate": float(adj_est),
                "adjusted_se": float(adj_se),
                "adjusted_t": float(adj_t),
                "adjusted_lower_CI": float(adj_est - crit * adj_se),
                "adjusted_upper_CI": float(adj_est + crit * adj_se),
            })
            rows.append(row)
    return rows


def _prepare_bound_items_only(benchmark_covariates):
    items, _, _ = _prepare_bound_inputs(benchmark_covariates, 1.0, None)
    if not items:
        raise ValueError("benchmark_covariates are required")
    return items


def _ols_support_check(result):
    method = str(getattr(result, "method", ""))
    if method == "iv2sls" or result.__class__.__name__ == "IVResult":
        return UnsupportedOperation(
            "sensitivity_analysis",
            "Cinelli-Hazlett omitted-variable formulas describe selection on "
            "observables in a linear outcome equation and are not an exclusion "
            "restriction sensitivity analysis for 2SLS",
            alternatives=[
                "use iv_sensitivity for instrumental variable exclusion restriction sensitivity",
                "apply sensitivity_stats only to an explicit OLS summary estimate and standard error",
            ],
            supported_options=["ols"],
        )
    if method != "ols":
        return UnsupportedOperation(
            "sensitivity_analysis",
            "Cinelli-Hazlett partial R2 formulas are implemented for ordinary least squares only",
            alternatives=["use sensitivity_stats on explicit estimate, se and dof"],
            supported_options=["ols"],
        )
    cov_type = str(getattr(result, "cov_type", ""))
    if cov_type != "nonrobust":
        return UnsupportedOperation(
            "sensitivity_analysis",
            "the partial R2 adjustment formulas assume classical homoskedastic OLS standard errors",
            alternatives=[
                "refit the model with cov_type='nonrobust'",
                "use sensitivity_stats on an explicitly supplied estimate, se and dof",
            ],
            supported_options=["nonrobust"],
        )
    if not bool(getattr(result, "use_t", False)):
        return UnsupportedOperation(
            "sensitivity_analysis",
            "the implementation requires t inference based on residual degrees of freedom",
            supported_options=["ols with use_t=True"],
        )
    return None


def sensitivity_analysis(
    result,
    treatment,
    benchmark_covariates=None,
    kd=1.0,
    ky=None,
    q=1.0,
    alpha=0.05,
    h0=0.0,
    reduce=True,
):
    """Run Cinelli-Hazlett sensitivity analysis on a fitted OLS result."""
    support = _ols_support_check(result)
    if support is not None:
        return support
    treatment = str(treatment)
    names = list(result.names)
    if treatment not in names:
        raise ValueError("unknown treatment %r" % treatment)
    index = names.index(treatment)
    stats = sensitivity_stats(
        float(result.params[index]),
        float(result.std_errors[index]),
        int(result.df_resid),
        treatment=treatment,
        q=q,
        alpha=alpha,
        reduce=reduce,
    )
    bounds = []
    if benchmark_covariates is not None:
        bounds = ovb_bounds(
            result,
            treatment,
            benchmark_covariates,
            kd=kd,
            ky=ky,
            alpha=alpha,
            h0=h0,
            reduce=reduce,
        )
    return SensitivityResult(stats=stats, bounds=bounds)


@dataclass
class ContourGrid:
    """Grid of partial R2 values and adjusted sensitivity statistics."""

    r2dz_x: Any
    r2yz_dx: Any
    adjusted_estimate: Any
    adjusted_t: Any
    critical_estimate_zero: Any
    critical_significance: Any
    t_critical: float

    def to_dict(self):
        return {
            "r2dz_x": np.asarray(self.r2dz_x).tolist(),
            "r2yz_dx": np.asarray(self.r2yz_dx).tolist(),
            "adjusted_estimate": np.asarray(self.adjusted_estimate).tolist(),
            "adjusted_t": np.asarray(self.adjusted_t).tolist(),
            "critical_estimate_zero": np.asarray(self.critical_estimate_zero).tolist(),
            "critical_significance": np.asarray(self.critical_significance).tolist(),
            "t_critical": self.t_critical,
        }


def ovb_contour_grid(
    estimate,
    se,
    dof,
    alpha=0.05,
    h0=0.0,
    reduce=True,
    grid_size=50,
    max_r2=0.95,
):
    """Evaluate adjusted estimates and t statistics on a partial R2 grid."""
    dof = _validate_dof(dof)
    alpha = _validate_alpha(alpha)
    grid_size = int(grid_size)
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    max_r2 = float(max_r2)
    if not np.isfinite(max_r2) or max_r2 <= 0.0 or max_r2 >= 1.0:
        raise ValueError("max_r2 must lie strictly between 0 and 1")
    grid = np.linspace(0.0, max_r2, grid_size)
    r2dz_mesh, r2yz_mesh = np.meshgrid(grid, grid, indexing="ij")
    adj_est = adjusted_estimate(
        estimate, se, dof, r2dz_mesh, r2yz_mesh, reduce=reduce
    )
    adj_t = adjusted_t(
        estimate, se, dof, r2dz_mesh, r2yz_mesh, reduce=reduce, h0=h0
    )
    t_crit = abs(float(t_ppf(alpha / 2.0, dof)))
    critical_zero = np.full(grid.shape, np.nan, dtype=np.float64)
    critical_sig = np.full(grid.shape, np.nan, dtype=np.float64)
    for index, r2dz_value in enumerate(grid):
        if r2dz_value <= 0.0:
            critical_zero[index] = 0.0 if abs(float(estimate) - float(h0)) <= 1e-15 else np.nan
            critical_sig[index] = 0.0 if (
                abs(float(adjusted_t(
                    estimate, se, dof, r2dz_value, 0.0, reduce=reduce, h0=h0
                ))) >= t_crit
            ) else np.nan
            continue
        y_grid = grid
        est_values = adjusted_estimate(
            estimate, se, dof, r2dz_value, y_grid, reduce=reduce
        ) - float(h0)
        t_values = adjusted_t(
            estimate, se, dof, r2dz_value, y_grid, reduce=reduce, h0=h0
        )
        critical_zero[index] = _first_sign_crossing(y_grid, est_values)
        t_shift = np.abs(t_values) - t_crit
        critical_sig[index] = _first_sign_crossing(y_grid, t_shift)
    return ContourGrid(
        r2dz_x=grid.copy(),
        r2yz_dx=grid.copy(),
        adjusted_estimate=adj_est,
        adjusted_t=adj_t,
        critical_estimate_zero=critical_zero,
        critical_significance=critical_sig,
        t_critical=t_crit,
    )


def _first_sign_crossing(grid, values):
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not np.any(finite):
        return float("nan")
    indices = np.where(finite)[0]
    first = indices[0]
    for position in range(first + 1, values.size):
        if not np.isfinite(values[position]):
            continue
        left = values[position - 1]
        right = values[position]
        if left == 0.0:
            return float(grid[position - 1])
        if left * right < 0.0:
            frac = abs(left) / (abs(left) + abs(right))
            return float(grid[position - 1] + frac * (grid[position] - grid[position - 1]))
        if right == 0.0:
            return float(grid[position])
    if abs(values[first]) <= 1e-15:
        return float(grid[first])
    return float("nan")


@dataclass
class DMLSensitivityResult:
    """Sensitivity bounds and robustness values for a DML estimate."""

    theta: float
    se: float
    cf_y: float
    cf_d: float
    rho: float
    level: float
    null_hypothesis: float
    confounding_strength: float
    theta_lower: float
    theta_upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float
    rv: float
    rva: float
    n_rep: int
    max_bias: float

    def to_dict(self):
        return {
            "theta": self.theta,
            "se": self.se,
            "cf_y": self.cf_y,
            "cf_d": self.cf_d,
            "rho": self.rho,
            "level": self.level,
            "null_hypothesis": self.null_hypothesis,
            "confounding_strength": self.confounding_strength,
            "theta_lower": self.theta_lower,
            "theta_upper": self.theta_upper,
            "se_lower": self.se_lower,
            "se_upper": self.se_upper,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "rv": self.rv,
            "rva": self.rva,
            "n_rep": self.n_rep,
            "max_bias": self.max_bias,
        }


def _dml_rep_sensitivity_elements(result, rep_index):
    pred = result.nuisance_predictions[rep_index]
    n = int(result.nobs)
    theta_r = float(np.asarray(result.all_coef)[rep_index])
    method = str(result.method)
    if method == "plr":
        y = result.extra.get("sensitivity_y")
        d = result.extra.get("sensitivity_d")
        if y is None or d is None:
            return None
        y = np.asarray(y, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        m_hat = np.asarray(pred["ml_m"], dtype=np.float64)
        score = str(result.extra.get("score_name", result.score_name))
        if score == "partialling out":
            l_hat = np.asarray(pred["ml_l"], dtype=np.float64)
            sigma2_element = np.square(
                y - l_hat - theta_r * (d - m_hat)
            )
        else:
            g_hat = np.asarray(pred["ml_g"], dtype=np.float64)
            sigma2_element = np.square(y - g_hat - theta_r * d)
        sigma2 = float(np.mean(sigma2_element))
        psi_sigma2 = sigma2_element - sigma2
        treatment_residual = d - m_hat
        nu2 = 1.0 / float(np.mean(np.square(treatment_residual)))
        psi_nu2 = nu2 - np.square(treatment_residual) * (nu2 * nu2)
        riesz_rep = treatment_residual * nu2
    elif method == "irm":
        y = result.extra.get("sensitivity_y")
        d = result.extra.get("sensitivity_d")
        if y is None or d is None:
            return None
        y = np.asarray(y, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        g0 = np.asarray(pred["ml_g0"], dtype=np.float64)
        g1 = np.asarray(pred["ml_g1"], dtype=np.float64)
        m_adj = np.asarray(pred["ml_m"], dtype=np.float64)
        weights_list = result.extra.get("irm_weights")
        if weights_list is None:
            weights = np.ones(n, dtype=np.float64)
            weights_bar = weights
        else:
            weights = np.asarray(weights_list[rep_index]["weights"], dtype=np.float64)
            weights_bar = np.asarray(weights_list[rep_index]["weights_bar"], dtype=np.float64)
        sigma2_element = np.square(y - d * g1 - (1.0 - d) * g0)
        sigma2 = float(np.mean(sigma2_element))
        psi_sigma2 = sigma2_element - sigma2
        m_alpha = weights * weights_bar * (
            1.0 / m_adj + 1.0 / (1.0 - m_adj)
        )
        riesz_rep = weights_bar * (
            d / m_adj - (1.0 - d) / (1.0 - m_adj)
        )
        nu2_element = 2.0 * m_alpha - np.square(riesz_rep)
        nu2 = float(np.mean(nu2_element))
        psi_nu2 = nu2_element - nu2
        if nu2 <= 0.0:
            import warnings
            warnings.warn(
                "estimated nu2 is not positive; using the non-orthogonal "
                "Riesz representer variance estimate",
                RuntimeWarning,
                stacklevel=2,
            )
            nu2_element = np.square(riesz_rep)
            nu2 = float(np.mean(nu2_element))
            psi_nu2 = nu2_element - nu2
    else:
        raise ValueError("DML sensitivity analysis is implemented for PLR and IRM")
    max_bias = float(np.sqrt(sigma2 * nu2))
    if max_bias > 0.0:
        psi_max_bias = (
            sigma2 * psi_nu2 + nu2 * psi_sigma2
        ) / (2.0 * max_bias)
    else:
        psi_max_bias = np.zeros(n, dtype=np.float64)
    return {
        "sigma2": float(sigma2),
        "nu2": float(nu2),
        "psi_sigma2": psi_sigma2,
        "psi_nu2": psi_nu2,
        "riesz_rep": riesz_rep,
        "max_bias": max_bias,
        "psi_max_bias": psi_max_bias,
    }


def _prepare_dml_sensitivity(result):
    if str(result.method) not in ("plr", "irm"):
        return UnsupportedOperation(
            "dml_sensitivity",
            "DML sensitivity analysis is implemented for PLR and IRM only",
            alternatives=["use DoubleMLPLR or DoubleMLIRM"],
            supported_options=["plr", "irm"],
        )
    y = result.extra.get("sensitivity_y")
    d = result.extra.get("sensitivity_d")
    if y is None or d is None:
        return UnsupportedOperation(
            "dml_sensitivity",
            "the result does not contain outcome and treatment vectors for sensitivity analysis",
            alternatives=["refit with the current DoubleMLPLR or DoubleMLIRM"],
            supported_options=["plr", "irm"],
        )
    n_rep = int(result.n_rep)
    all_psi = result.extra.get("all_psi")
    all_psi_a = result.extra.get("all_psi_a")
    if all_psi is None or len(all_psi) != n_rep:
        all_psi = None
    if all_psi_a is None or len(all_psi_a) != n_rep:
        all_psi_a = None
    reps = []
    for rep_index in range(n_rep):
        elements = _dml_rep_sensitivity_elements(result, rep_index)
        if elements is None:
            return UnsupportedOperation(
                "dml_sensitivity",
                "the result does not contain outcome and treatment vectors for sensitivity analysis",
                alternatives=["refit with the current DoubleMLPLR or DoubleMLIRM"],
                supported_options=["plr", "irm"],
            )
        if all_psi is not None:
            psi_r = np.asarray(all_psi[rep_index], dtype=np.float64)
        else:
            psi_a = np.asarray(result.extra["psi_a"], dtype=np.float64)
            psi_b = np.asarray(result.extra["psi_b"], dtype=np.float64)
            psi_r = psi_a * float(np.asarray(result.all_coef)[rep_index]) + psi_b
        if all_psi_a is not None:
            psi_a_r = np.asarray(all_psi_a[rep_index], dtype=np.float64)
        else:
            psi_a_r = np.asarray(result.psi_a, dtype=np.float64)
        derivative = float(np.mean(psi_a_r))
        if derivative == 0.0:
            return UnsupportedOperation(
                "dml_sensitivity",
                "the score derivative is zero",
                supported_options=["plr", "irm"],
            )
        elements["scaled_psi"] = psi_r / derivative
        elements["psi"] = psi_r
        elements["psi_a"] = psi_a_r
        reps.append(elements)
    return reps


def _dml_sensitivity_bounds_at(reps, all_coef, gamma, level, n):
    conf = float(gamma)
    theta_lowers = []
    theta_uppers = []
    se_lowers = []
    se_uppers = []
    ci_lowers = []
    ci_uppers = []
    quant = float(normal_ppf(level))
    for rep_index, elements in enumerate(reps):
        theta_r = float(all_coef[rep_index])
        max_bias = float(elements["max_bias"])
        theta_lower = theta_r - conf * max_bias
        theta_upper = theta_r + conf * max_bias
        psi_lower = elements["scaled_psi"] - conf * elements["psi_max_bias"]
        psi_upper = elements["scaled_psi"] + conf * elements["psi_max_bias"]
        se_lower = float(np.sqrt(np.mean(np.square(psi_lower)) / float(n)))
        se_upper = float(np.sqrt(np.mean(np.square(psi_upper)) / float(n)))
        theta_lowers.append(theta_lower)
        theta_uppers.append(theta_upper)
        se_lowers.append(se_lower)
        se_uppers.append(se_upper)
        ci_lowers.append(theta_lower - quant * se_lower)
        ci_uppers.append(theta_upper + quant * se_upper)
    theta_lowers = np.asarray(theta_lowers, dtype=np.float64)
    theta_uppers = np.asarray(theta_uppers, dtype=np.float64)
    se_lowers = np.asarray(se_lowers, dtype=np.float64)
    se_uppers = np.asarray(se_uppers, dtype=np.float64)
    if theta_lowers.size == 1:
        agg_theta_lower = float(theta_lowers[0])
        agg_se_lower = float(se_lowers[0])
        agg_theta_upper = float(theta_uppers[0])
        agg_se_upper = float(se_uppers[0])
    else:
        agg_theta_lower = float(np.median(theta_lowers))
        upper_lower = float(np.median(theta_lowers + 1.96 * se_lowers))
        agg_se_lower = (upper_lower - agg_theta_lower) / 1.96
        agg_theta_upper = float(np.median(theta_uppers))
        upper_upper = float(np.median(theta_uppers + 1.96 * se_uppers))
        agg_se_upper = (upper_upper - agg_theta_upper) / 1.96
    return {
        "theta_lower": agg_theta_lower,
        "theta_upper": agg_theta_upper,
        "se_lower": agg_se_lower,
        "se_upper": agg_se_upper,
        "ci_lower": float(np.median(ci_lowers)),
        "ci_upper": float(np.median(ci_uppers)),
    }


def _confounding_strength(cf_y, cf_d, rho):
    return abs(float(rho)) * float(
        np.sqrt(float(cf_y) * float(cf_d) / (1.0 - float(cf_d)))
    )


def _solve_sensitivity_root(bound_function, target, upper_bound, increasing):
    low = 0.0
    high = float(upper_bound)
    f_low = float(bound_function(low) - target)
    if abs(f_low) <= 1e-15:
        return 0.0
    if increasing:
        if f_low > 0.0:
            return 0.0
        f_high = float(bound_function(high) - target)
        if f_high < 0.0:
            return high
    else:
        if f_low < 0.0:
            return 0.0
        f_high = float(bound_function(high) - target)
        if f_high > 0.0:
            return high
    for _ in range(90):
        mid = 0.5 * (low + high)
        f_mid = float(bound_function(mid) - target)
        if increasing:
            if f_mid < 0.0:
                low = mid
            else:
                high = mid
        else:
            if f_mid > 0.0:
                low = mid
            else:
                high = mid
        if high - low <= 1e-12:
            break
    return 0.5 * (low + high)


def dml_sensitivity(
    result,
    cf_y=0.03,
    cf_d=0.03,
    rho=1.0,
    level=0.95,
    null_hypothesis=0.0,
    upper_bound=0.9999,
):
    """Compute DML omitted-variable sensitivity bounds and robustness values."""
    cf_y = float(cf_y)
    cf_d = float(cf_d)
    rho = float(rho)
    level = float(level)
    null_hypothesis = float(null_hypothesis)
    if not (0.0 <= cf_y < 1.0) or not (0.0 <= cf_d < 1.0):
        raise ValueError("cf_y and cf_d must lie in [0, 1)")
    if not (0.0 <= abs(rho) <= 1.0):
        raise ValueError("the absolute value of rho must lie in [0, 1]")
    if not (0.0 < level < 1.0):
        raise ValueError("level must lie strictly between 0 and 1")
    if not isinstance(null_hypothesis, float):
        null_hypothesis = float(null_hypothesis)
    prepared = _prepare_dml_sensitivity(result)
    if isinstance(prepared, UnsupportedOperation):
        return prepared
    reps = prepared
    all_coef = np.asarray(result.all_coef, dtype=np.float64)
    n = int(result.nobs)
    theta = float(result.theta)
    se = float(result.se)
    gamma = _confounding_strength(cf_y, cf_d, rho)
    bounds = _dml_sensitivity_bounds_at(reps, all_coef, gamma, level, n)
    bound_side = "upper" if null_hypothesis > theta else "lower"

    def theta_bound(value):
        res = _dml_sensitivity_bounds_at(
            reps, all_coef, _confounding_strength(value, value, rho), level, n
        )
        return res["theta_lower"] if bound_side == "lower" else res["theta_upper"]

    def ci_bound(value):
        res = _dml_sensitivity_bounds_at(
            reps, all_coef, _confounding_strength(value, value, rho), level, n
        )
        return res["ci_lower"] if bound_side == "lower" else res["ci_upper"]

    increasing = bound_side == "upper"
    rv = _solve_sensitivity_root(
        theta_bound, null_hypothesis, upper_bound, increasing
    )
    rva = _solve_sensitivity_root(
        ci_bound, null_hypothesis, upper_bound, increasing
    )
    max_bias = float(np.median([rep["max_bias"] for rep in reps]))
    return DMLSensitivityResult(
        theta=theta,
        se=se,
        cf_y=cf_y,
        cf_d=cf_d,
        rho=rho,
        level=level,
        null_hypothesis=null_hypothesis,
        confounding_strength=gamma,
        theta_lower=bounds["theta_lower"],
        theta_upper=bounds["theta_upper"],
        se_lower=bounds["se_lower"],
        se_upper=bounds["se_upper"],
        ci_lower=bounds["ci_lower"],
        ci_upper=bounds["ci_upper"],
        rv=float(rv),
        rva=float(rva),
        n_rep=int(result.n_rep),
        max_bias=max_bias,
    )


def dml_sensitivity_variation(result, cf_y=None, cf_d=None, rho=1.0, level=0.95, null_hypothesis=0.0):
    """Evaluate DML sensitivity bounds over one or more sensitivity parameters.

    Values for cf_y and cf_d are paired elementwise. Scalar inputs are
    broadcast. The return value is a list of DMLSensitivityResult records.
    """
    if cf_y is None:
        cf_y = 0.03
    if cf_d is None:
        cf_d = cf_y
    cf_y_arr = np.atleast_1d(np.asarray(cf_y, dtype=np.float64))
    cf_d_arr = np.atleast_1d(np.asarray(cf_d, dtype=np.float64))
    if cf_y_arr.size == 1 and cf_d_arr.size > 1:
        cf_y_arr = np.full(cf_d_arr.shape, cf_y_arr[0], dtype=np.float64)
    if cf_d_arr.size == 1 and cf_y_arr.size > 1:
        cf_d_arr = np.full(cf_y_arr.shape, cf_d_arr[0], dtype=np.float64)
    if cf_y_arr.size != cf_d_arr.size:
        raise ValueError("cf_y and cf_d must have the same length")
    rho_arr = np.atleast_1d(np.asarray(rho, dtype=np.float64))
    if rho_arr.size == 1:
        rho_arr = np.full(cf_y_arr.shape, rho_arr[0], dtype=np.float64)
    if rho_arr.size != cf_y_arr.size:
        raise ValueError("rho must be scalar or match cf_y length")
    results = []
    for index in range(cf_y_arr.size):
        item = dml_sensitivity(
            result,
            cf_y=float(cf_y_arr.flat[index]),
            cf_d=float(cf_d_arr.flat[index]),
            rho=float(rho_arr.flat[index]),
            level=level,
            null_hypothesis=null_hypothesis,
        )
        if isinstance(item, UnsupportedOperation):
            return item
        results.append(item)
    return results


__all__ = [
    "partial_r2",
    "partial_f2",
    "robustness_value",
    "adjusted_estimate",
    "adjusted_se",
    "adjusted_t",
    "sensitivity_stats",
    "ovb_partial_r2_bound",
    "ovb_bounds",
    "sensitivity_analysis",
    "ovb_contour_grid",
    "dml_sensitivity",
    "dml_sensitivity_variation",
    "SensitivityStats",
    "SensitivityResult",
    "ContourGrid",
    "DMLSensitivityResult",
]
