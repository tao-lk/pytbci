"""Measurement-error correction for regression variables built from text.

Text-derived regressors such as topic shares, sentiment scores or large-language-model
ratings are noisy measurements of an underlying construct. Classical attenuation
correction, regression calibration, repeated-measure instrumental variables,
multiple imputation with Rubin pooling, validation-sample debiasing and sensitivity
bounds are implemented with NumPy only. Causal identification still rests on the
study design; these tools correct or quantify measurement error conditional on that
design.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._distributions import normal_ppf, t_ppf, t_two_sided_pvalue
from ._result import EmpiricalResult
from .iv import IV2SLS
from .ols import OLS


class _NamedColumn(object):
    """Array wrapper carrying column names for the native IV design parser."""

    def __init__(self, data, columns):
        self._data = np.asarray(data, dtype=np.float64)
        self.columns = [str(name) for name in columns]

    def __array__(self, dtype=None):
        return np.asarray(self._data, dtype=dtype)


def _as_1d(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError("%s must be one-dimensional" % name)
    if arr.size == 0:
        raise ValueError("%s must not be empty" % name)
    return arr


def _as_2d(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("%s must be two-dimensional" % name)
    return arr


def _require_finite(arr, name):
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s contains non-finite values" % name)


def _design(columns, names=None):
    arrays = []
    defaults = []
    for index, value in enumerate(columns):
        if value is None:
            continue
        arr = _as_2d(value, "covariate%d" % (index + 1))
        arrays.append(arr)
        defaults.append(arr.shape[1])
    if arrays:
        raw = np.hstack(arrays)
    else:
        raw = np.zeros((0, 0), dtype=np.float64)
    nrows = None
    for arr in arrays:
        if nrows is None:
            nrows = arr.shape[0]
        elif arr.shape[0] != nrows:
            raise ValueError("covariates must have the same number of rows")
    if names is not None:
        names = [str(name) for name in names]
        if len(names) != raw.shape[1]:
            raise ValueError("covariate names must match the number of columns")
    else:
        names = ["c%d" % (j + 1) for j in range(raw.shape[1])]
    return raw, names, nrows


def _make_covariates(covariates, n):
    if covariates is None:
        return np.zeros((n, 0), dtype=np.float64)
    arr = np.asarray(covariates, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("covariates must be one-dimensional or two-dimensional")
    if arr.shape[0] != n:
        raise ValueError("covariates must have the same number of rows as outcomes")
    _require_finite(arr, "covariates")
    return arr


def _fit_ols(y, x):
    result = OLS(y, x, add_constant=False, missing="raise").fit(
        cov_type="nonrobust", use_correction=True, use_t=False
    )
    return result


class ReliabilityResult(object):
    """Reliability estimates from repeated measurements of the same unit."""

    def __init__(self, reliability_single, reliability_average, variance_between,
                 variance_within, n_obs, n_replicates, method="anova"):
        self.reliability_single = float(reliability_single)
        self.reliability_average = float(reliability_average)
        self.variance_between = float(variance_between)
        self.variance_within = float(variance_within)
        self.variance_true = float(variance_between)
        self.variance_error = float(variance_within)
        self.n_obs = int(n_obs)
        self.n_replicates = int(n_replicates)
        self.method = str(method)

    @property
    def single(self):
        return self.reliability_single

    @property
    def average(self):
        return self.reliability_average

    def as_dict(self):
        return {
            "reliability_single": self.reliability_single,
            "reliability_average": self.reliability_average,
            "variance_between": self.variance_between,
            "variance_within": self.variance_within,
            "variance_true": self.variance_true,
            "variance_error": self.variance_error,
            "n_obs": self.n_obs,
            "n_replicates": self.n_replicates,
            "method": self.method,
        }

    def __repr__(self):
        return (
            "ReliabilityResult(single=%r, average=%r, n_obs=%d, n_replicates=%d)"
            % (self.reliability_single, self.reliability_average, self.n_obs,
               self.n_replicates)
        )


class MeasurementErrorResult(EmpiricalResult):
    """Empirical result carrying measurement-error correction metadata."""

    def __init__(self, *, reliability=None, uncorrected=None, calibration=None,
                 **kwargs):
        super(MeasurementErrorResult, self).__init__(**kwargs)
        self.reliability = reliability
        self.uncorrected = uncorrected
        self.calibration = calibration


class RubinResult(EmpiricalResult):
    """Rubin pooled inference with parameter-specific Barnard-Rubin degrees."""

    def __init__(self, *, df_vector, within_var, between_var, total_var,
                 relative_increase, fraction_missing, complete_df=None, **kwargs):
        complete_int = 0 if complete_df is None else int(complete_df)
        super(RubinResult, self).__init__(
            df_resid=complete_int, df_inference=complete_int, use_t=False, **kwargs
        )
        self.df = np.asarray(df_vector, dtype=np.float64)
        self.within_var = np.asarray(within_var, dtype=np.float64)
        self.between_var = np.asarray(between_var, dtype=np.float64)
        self.total_var = np.asarray(total_var, dtype=np.float64)
        self.relative_increase = np.asarray(relative_increase, dtype=np.float64)
        self.fraction_missing = np.asarray(fraction_missing, dtype=np.float64)
        self.complete_df = None if complete_df is None else int(complete_df)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.tstats = np.where(
                self.std_errors > 0, self.params / self.std_errors, np.nan
            )
        self.pvalues = np.array(
            [
                _t_or_normal_pvalue(value, df_value)
                for value, df_value in zip(self.tstats, self.df)
            ],
            dtype=np.float64,
        )

    def critical_value(self, level=0.95):
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        finite = self.df[np.isfinite(self.df)]
        if finite.size == 0:
            return normal_ppf(1.0 - (1.0 - level) / 2.0)
        return t_ppf(1.0 - (1.0 - level) / 2.0, float(np.min(finite)))

    def conf_int(self, level=0.95):
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        lower = np.empty(self.params.shape[0], dtype=np.float64)
        upper = np.empty(self.params.shape[0], dtype=np.float64)
        prob = 1.0 - (1.0 - level) / 2.0
        for index in range(self.params.shape[0]):
            df_value = self.df[index]
            if np.isfinite(df_value) and df_value > 0:
                q = t_ppf(prob, float(df_value))
            else:
                q = normal_ppf(prob)
            lower[index] = self.params[index] - q * self.std_errors[index]
            upper[index] = self.params[index] + q * self.std_errors[index]
        return np.column_stack([lower, upper])


class MeasurementErrorSensitivityResult(object):
    """Grid of corrected estimates across candidate reliability values."""

    def __init__(self, grid, params, std_errors, lower, upper, names, alpha):
        self.grid = np.asarray(grid, dtype=np.float64)
        self.params = np.asarray(params, dtype=np.float64)
        self.std_errors = np.asarray(std_errors, dtype=np.float64)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.names = list(names)
        self.alpha = float(alpha)

    def as_dict(self):
        return {
            "grid": self.grid.tolist(),
            "params": self.params.tolist(),
            "std_errors": self.std_errors.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "names": list(self.names),
            "alpha": self.alpha,
        }

    def __repr__(self):
        return "MeasurementErrorSensitivityResult(grid=%d, params=%d)" % (
            self.grid.size, self.params.shape[1]
        )


def _t_or_normal_pvalue(stat, df_value):
    if not np.isfinite(stat):
        return float("nan")
    if np.isfinite(df_value) and df_value > 0:
        return float(t_two_sided_pvalue(float(stat), float(df_value)))
    return float(math.erfc(abs(float(stat)) / math.sqrt(2.0)))


def _normal_critical(alpha):
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return float(normal_ppf(1.0 - alpha / 2.0))


def reliability_ratio(measures, *, method="anova"):
    """Estimate single-measure and average-measure reliability from replicates.

    Parameters
    ----------
    measures : array-like, shape (n_units, n_replicates)
        Repeated measurements of the same underlying quantity for each unit.
        Rows are units and columns are replicates.
    method : str, default "anova"
        One-way random-effects analysis of variance. The single-measure
        reliability is ICC(1); the average-measure reliability is the
        Spearman-Brown projection to the mean of all replicates.

    Returns
    -------
    ReliabilityResult
        Single-measure reliability, average-measure reliability, variance
        components, and replicate counts.
    """
    if str(method).lower() != "anova":
        raise ValueError('method must be "anova"')
    arr = None
    if (isinstance(measures, (tuple, list)) and len(measures) == 2
            and np.asarray(measures[0]).ndim == 1
            and np.asarray(measures[1]).ndim == 1):
        first = _as_1d(measures[0], "measures[0]")
        second = _as_1d(measures[1], "measures[1]")
        if first.shape[0] != second.shape[0]:
            raise ValueError("replicates must have the same number of units")
        arr = np.column_stack([first, second])
    else:
        arr = np.asarray(measures, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("measures must be two-dimensional")
    n_obs, n_rep = arr.shape
    if n_obs < 2:
        raise ValueError("at least two units are required")
    if n_rep < 2:
        raise ValueError("at least two replicates are required")
    _require_finite(arr, "measures")
    grand_mean = float(np.mean(arr))
    row_means = np.mean(arr, axis=1)
    ss_between = float(n_rep * np.sum((row_means - grand_mean) ** 2))
    ss_within = float(np.sum((arr - row_means[:, None]) ** 2))
    ms_between = ss_between / float(n_obs - 1)
    ms_within = ss_within / float(n_obs * (n_rep - 1))
    variance_between = (ms_between - ms_within) / float(n_rep)
    variance_within = ms_within
    denom_single = ms_between + float(n_rep - 1) * ms_within
    if denom_single > 0.0:
        single = (ms_between - ms_within) / denom_single
    else:
        single = float("nan")
    if ms_between > 0.0:
        average = (ms_between - ms_within) / ms_between
    else:
        average = float("nan")
    return ReliabilityResult(
        reliability_single=single,
        reliability_average=average,
        variance_between=variance_between,
        variance_within=variance_within,
        n_obs=n_obs,
        n_replicates=n_rep,
        method="anova",
    )


def attenuation_correct(estimate, reliability, *, se=None, reliability_se=None,
                        names=None, nobs=None, df_resid=None, alpha=0.05):
    """Correct classical attenuation bias by dividing estimates by reliability.

    Parameters
    ----------
    estimate : EmpiricalResult or array-like
        Fitted coefficients or an empirical result whose coefficients are
        corrected in place.
    reliability : float or array-like
        Reliability ratio of each regressor, strictly between zero and one.
    se : array-like, optional
        Standard errors when ``estimate`` is not an empirical result.
    reliability_se : float or array-like, optional
        Standard error of the reliability ratio when reliability is estimated
        from a separate sample. Delta-method covariance adds the resulting
        uncertainty.
    names : sequence of str, optional
        Coefficient names.
    nobs, df_resid : int, optional
        Sample size and residual degrees of freedom for t inference.
    alpha : float, default 0.05
        Retained for signature consistency; intervals use the requested level.

    Returns
    -------
    MeasurementErrorResult
        Corrected coefficients and covariance.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if hasattr(estimate, "params") and hasattr(estimate, "std_errors"):
        base = estimate
        beta = np.asarray(base.params, dtype=np.float64)
        if se is None:
            se_arr = np.asarray(base.std_errors, dtype=np.float64)
        else:
            se_arr = _as_1d(se, "se")
        names_out = list(base.names) if names is None else [str(v) for v in names]
        nobs_value = base.nobs if nobs is None else int(nobs)
        df_value = base.df_resid if df_resid is None else int(df_resid)
        if hasattr(base, "cov"):
            cov_base = np.asarray(base.cov, dtype=np.float64)
        else:
            cov_base = np.diag(se_arr ** 2)
    else:
        beta = _as_1d(estimate, "estimate")
        if se is None:
            raise ValueError("se is required when estimate is not an EmpiricalResult")
        se_arr = _as_1d(se, "se")
        if se_arr.shape != beta.shape:
            raise ValueError("se must have the same length as estimate")
        cov_base = np.diag(se_arr ** 2)
        if names is None:
            names_out = ["param%d" % (j + 1) for j in range(beta.shape[0])]
        else:
            names_out = [str(v) for v in names]
            if len(names_out) != beta.shape[0]:
                raise ValueError("names must match the number of estimates")
        nobs_value = 0 if nobs is None else int(nobs)
        if df_resid is not None:
            df_value = int(df_resid)
        elif nobs_value > beta.shape[0]:
            df_value = nobs_value - beta.shape[0]
        else:
            df_value = 0
    if len(names_out) != beta.shape[0]:
        raise ValueError("names must match the number of estimates")
    rel = np.asarray(reliability, dtype=np.float64)
    if rel.ndim == 0:
        rel = np.full(beta.shape[0], float(rel), dtype=np.float64)
    else:
        rel = rel.reshape(-1)
        if rel.shape[0] != beta.shape[0]:
            raise ValueError("reliability must be scalar or match the number of estimates")
    if not np.all(np.isfinite(rel)) or np.any(rel <= 0.0) or np.any(rel > 1.0):
        raise ValueError("reliability must lie in (0, 1]")
    corrected = beta / rel
    scale = 1.0 / rel
    covariance = cov_base * np.outer(scale, scale)
    if reliability_se is not None:
        rse = np.asarray(reliability_se, dtype=np.float64)
        if rse.ndim == 0:
            rse = np.full(beta.shape[0], float(rse), dtype=np.float64)
        else:
            rse = rse.reshape(-1)
            if rse.shape[0] != beta.shape[0]:
                raise ValueError("reliability_se must be scalar or match estimates")
        if np.any(rse < 0.0) or not np.all(np.isfinite(rse)):
            raise ValueError("reliability_se must be finite and non-negative")
        deriv = -beta / (rel ** 2)
        covariance = covariance + np.outer(deriv * rse, deriv * rse)
    use_t = bool(df_value > 0)
    uncorrected = {
        "params": beta.copy(),
        "std_errors": np.sqrt(np.maximum(np.diag(cov_base), 0.0)),
    }
    return MeasurementErrorResult(
        params=corrected,
        cov=covariance,
        names=names_out,
        nobs=nobs_value,
        df_resid=df_value,
        cov_type="measurement_error",
        use_t=use_t,
        method="attenuation_correction",
        reliability=rel.copy(),
        uncorrected=uncorrected,
        diagnostics={
            "reliability": rel.copy(),
            "attenuation_factor": scale.copy(),
            "uncorrected_params": beta.copy(),
        },
    )


def _validate_rc_inputs(y, proxy, covariates, true_exposure, validation_mask,
                        validation_proxy, validation_true, validation_covariates,
                        exposure_name, names):
    y_arr = _as_1d(y, "y")
    proxy_arr = _as_1d(proxy, "proxy")
    if proxy_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("y and proxy must have the same length")
    _require_finite(y_arr, "y")
    _require_finite(proxy_arr, "proxy")
    n = y_arr.shape[0]
    covar = _make_covariates(covariates, n)
    p = covar.shape[1]
    default_names = ["const", str(exposure_name)] + ["c%d" % (j + 1) for j in range(p)]
    if names is None:
        col_names = default_names
    else:
        col_names = [str(v) for v in names]
        if len(col_names) != p + 2:
            raise ValueError("names must have length %d" % (p + 2))
    external = validation_proxy is not None or validation_true is not None
    if external:
        if validation_proxy is None or validation_true is None:
            raise ValueError("validation_proxy and validation_true must be supplied together")
        if true_exposure is not None or validation_mask is not None:
            raise ValueError("use either external validation arrays or true_exposure")
        proxy_val = _as_1d(validation_proxy, "validation_proxy")
        true_val = _as_1d(validation_true, "validation_true")
        if proxy_val.shape[0] != true_val.shape[0]:
            raise ValueError("validation_proxy and validation_true must have the same length")
        _require_finite(proxy_val, "validation_proxy")
        _require_finite(true_val, "validation_true")
        if validation_covariates is None:
            cov_val = np.zeros((proxy_val.shape[0], p), dtype=np.float64)
        else:
            cov_val = _make_covariates(validation_covariates, proxy_val.shape[0])
            if cov_val.shape[1] != p:
                raise ValueError("validation_covariates must have the same columns as covariates")
        if proxy_val.shape[0] <= p + 2:
            raise ValueError("validation sample must have more than %d observations" % (p + 2))
        return {
            "y": y_arr,
            "proxy": proxy_arr,
            "covariates": covar,
            "validation_proxy": proxy_val,
            "validation_true": true_val,
            "validation_covariates": cov_val,
            "names": col_names,
            "mode": "external",
            "n_main": n,
            "n_validation": proxy_val.shape[0],
        }
    if true_exposure is None:
        raise ValueError("supply true_exposure for internal validation or external validation arrays")
    true_arr = _as_1d(true_exposure, "true_exposure")
    if true_arr.shape[0] != n:
        raise ValueError("true_exposure must have the same length as y")
    if validation_mask is None:
        mask = np.isfinite(true_arr)
    else:
        raw_mask = np.asarray(validation_mask)
        if raw_mask.shape != (n,):
            raise ValueError("validation_mask must have length equal to the sample size")
        mask = raw_mask.astype(bool) & np.isfinite(true_arr)
    n_val = int(np.sum(mask))
    if n_val <= p + 2:
        raise ValueError("validation sample must have more than %d observations" % (p + 2))
    if np.any(~np.isfinite(true_arr[mask])):
        raise ValueError("true_exposure contains non-finite validation values")
    return {
        "y": y_arr,
        "proxy": proxy_arr,
        "covariates": covar,
        "validation_proxy": proxy_arr[mask],
        "validation_true": true_arr[mask],
        "validation_covariates": covar[mask],
        "mask": mask,
        "names": col_names,
        "mode": "internal",
        "n_main": n,
        "n_validation": n_val,
    }


def _rc_corrected_from_fits(beta, cov_beta, lam, cov_lam):
    p_extra = beta.shape[0] - 2
    lam_w = float(lam[1])
    if not np.isfinite(lam_w) or abs(lam_w) < 1e-15:
        raise ValueError("calibration slope for the proxy is zero or non-finite")
    beta_w = float(beta[1])
    corrected = np.empty(beta.shape[0], dtype=np.float64)
    corrected[0] = beta[0] - beta_w * lam[0] / lam_w
    corrected[1] = beta_w / lam_w
    if p_extra:
        corrected[2:] = beta[2:] - beta_w * lam[2:] / lam_w
    k = beta.shape[0]
    jac_b = np.zeros((k, k), dtype=np.float64)
    jac_b[0, 0] = 1.0
    jac_b[0, 1] = -lam[0] / lam_w
    jac_b[1, 1] = 1.0 / lam_w
    for j in range(2, k):
        jac_b[j, 1] = -lam[j] / lam_w
        jac_b[j, j] = 1.0
    jac_l = np.zeros((k, k), dtype=np.float64)
    jac_l[0, 0] = -beta_w / lam_w
    jac_l[0, 1] = beta_w * lam[0] / (lam_w ** 2)
    jac_l[1, 1] = -beta_w / (lam_w ** 2)
    for j in range(2, k):
        jac_l[j, 1] = beta_w * lam[j] / (lam_w ** 2)
        jac_l[j, j] = -beta_w / lam_w
    covariance = jac_b @ cov_beta @ jac_b.T + jac_l @ cov_lam @ jac_l.T
    return corrected, covariance


def _rc_fit_arrays(y, proxy, covariates, proxy_val, true_val, cov_val):
    n = y.shape[0]
    x_main = np.column_stack([np.ones(n, dtype=np.float64), proxy, covariates])
    n_val = proxy_val.shape[0]
    x_cal = np.column_stack([np.ones(n_val, dtype=np.float64), proxy_val, cov_val])
    naive = _fit_ols(y, x_main)
    cal = _fit_ols(true_val, x_cal)
    corrected, covariance = _rc_corrected_from_fits(
        naive.params, naive.cov, cal.params, cal.cov
    )
    return {
        "corrected": corrected,
        "covariance": covariance,
        "naive": naive,
        "calibration": cal,
    }


def regression_calibration(y, proxy, covariates=None, *, true_exposure=None,
                           validation_mask=None, validation_proxy=None,
                           validation_true=None, validation_covariates=None,
                           exposure_name="x", names=None, cov_type="delta",
                           n_boot=0, random_state=None, alpha=0.05):
    """Regression calibration for an error-prone regressor with validation data.

    The calibration model regresses the reference measure on the proxy and
    covariates in the validation sample. The outcome model is estimated on the
    full main sample with the proxy, then transformed so that the proxy
    coefficient is divided by the calibration slope and covariate coefficients
    are shifted accordingly. With ``cov_type="delta"`` the covariance follows
    the delta-method approximation used by R mecor; with ``cov_type="bootstrap"``
    paired resampling accounts for dependence when the validation sample is
    internal.

    Parameters
    ----------
    y, proxy : array-like
        Outcome and error-prone regressor on the main sample.
    covariates : array-like, optional
        Error-free covariates on the main sample.
    true_exposure : array-like, optional
        Reference measure for internal validation. Non-finite entries and rows
        outside ``validation_mask`` are excluded from the calibration fit.
    validation_mask : boolean array-like, optional
        Explicit internal validation subset.
    validation_proxy, validation_true, validation_covariates : array-like, optional
        Separate external validation sample. Must be supplied together for
        proxy and true exposure; validation covariates are optional when the
        main model has no covariates.
    exposure_name : str, default "x"
        Name of the error-prone regressor.
    names : sequence of str, optional
        Names for constant, error-prone regressor and covariates.
    cov_type : {"delta", "bootstrap"}, default "delta"
        Covariance estimator.
    n_boot : int, default 0
        Bootstrap replications when ``cov_type="bootstrap"``.
    random_state : int or numpy Generator, optional
        Random seed for bootstrap resampling.
    alpha : float, default 0.05
        Retained for signature consistency.

    Returns
    -------
    MeasurementErrorResult
        Calibration-corrected coefficients, covariance and auxiliary fits.
    """
    cov_mode = str(cov_type).lower()
    if cov_mode not in ("delta", "bootstrap"):
        raise ValueError('cov_type must be "delta" or "bootstrap"')
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    prep = _validate_rc_inputs(
        y, proxy, covariates, true_exposure, validation_mask,
        validation_proxy, validation_true, validation_covariates,
        exposure_name, names
    )
    y_arr = prep["y"]
    proxy_arr = prep["proxy"]
    covar = prep["covariates"]
    proxy_val = prep["validation_proxy"]
    true_val = prep["validation_true"]
    cov_val = prep["validation_covariates"]
    fitted = _rc_fit_arrays(y_arr, proxy_arr, covar, proxy_val, true_val, cov_val)
    naive = fitted["naive"]
    cal = fitted["calibration"]
    corrected = fitted["corrected"]
    names_out = prep["names"]
    n = y_arr.shape[0]
    k = corrected.shape[0]
    if cov_mode == "delta":
        covariance = fitted["covariance"]
        reps_used = 0
    else:
        reps_needed = int(n_boot)
        if reps_needed < 2:
            raise ValueError("n_boot must be at least 2 when cov_type is bootstrap")
        rng = np.random.default_rng(random_state)
        draws = []
        if prep["mode"] == "external":
            for _ in range(reps_needed):
                idx_main = rng.integers(0, n, size=n)
                idx_val = rng.integers(0, proxy_val.shape[0], size=proxy_val.shape[0])
                try:
                    fit_b = _rc_fit_arrays(
                        y_arr[idx_main], proxy_arr[idx_main], covar[idx_main],
                        proxy_val[idx_val], true_val[idx_val], cov_val[idx_val]
                    )
                    draws.append(fit_b["corrected"])
                except (ValueError, np.linalg.LinAlgError):
                    continue
        else:
            mask = prep["mask"]
            true_full = np.asarray(true_exposure, dtype=np.float64)
            for _ in range(reps_needed):
                idx_main = rng.integers(0, n, size=n)
                mask_b = mask[idx_main]
                if int(np.sum(mask_b)) <= covar.shape[1] + 2:
                    continue
                try:
                    fit_b = _rc_fit_arrays(
                        y_arr[idx_main], proxy_arr[idx_main], covar[idx_main],
                        proxy_arr[idx_main][mask_b], true_full[idx_main][mask_b],
                        covar[idx_main][mask_b]
                    )
                    draws.append(fit_b["corrected"])
                except (ValueError, np.linalg.LinAlgError):
                    continue
        if len(draws) < max(2, reps_needed // 2):
            raise ValueError("too many bootstrap replications failed")
        draws_arr = np.vstack(draws)
        covariance = np.cov(draws_arr, rowvar=False, ddof=1)
        if np.ndim(covariance) == 0:
            covariance = np.array([[float(covariance)]], dtype=np.float64)
        reps_used = len(draws)
    nobs_value = n
    df_value = n - k
    cal_info = {
        "params": np.asarray(cal.params, dtype=np.float64),
        "std_errors": np.asarray(cal.std_errors, dtype=np.float64),
        "cov": np.asarray(cal.cov, dtype=np.float64),
        "lambda": np.asarray(cal.params, dtype=np.float64),
        "names": names_out,
        "n_validation": prep["n_validation"],
        "mode": prep["mode"],
    }
    return MeasurementErrorResult(
        params=corrected,
        cov=covariance,
        names=names_out,
        nobs=nobs_value,
        df_resid=df_value,
        cov_type=cov_mode,
        use_t=bool(df_value > 0),
        method="regression_calibration",
        uncorrected={
            "params": np.asarray(naive.params, dtype=np.float64),
            "std_errors": np.asarray(naive.std_errors, dtype=np.float64),
            "cov": np.asarray(naive.cov, dtype=np.float64),
        },
        calibration=cal_info,
        diagnostics={
            "calibration_lambda": np.asarray(cal.params, dtype=np.float64),
            "calibration_slope": float(cal.params[1]),
            "naive_params": np.asarray(naive.params, dtype=np.float64),
            "validation_mode": prep["mode"],
            "n_validation": int(prep["n_validation"]),
            "bootstrap_replications": int(reps_used),
        },
    )


def measurement_error_iv(y, proxy, instrument, covariates=None, *, cov_type="robust",
                         clusters=None, exposure_name="x", names=None, alpha=0.05):
    """Instrumental-variable correction using a second noisy measurement.

    Two conditionally independent measurements of the same latent regressor
    identify its effect when the second measurement enters the outcome only
    through the latent regressor. The error-prone proxy is endogenous and the
    second measurement is used as an instrument in 2SLS.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    y_arr = _as_1d(y, "y")
    proxy_arr = _as_1d(proxy, "proxy")
    n = y_arr.shape[0]
    if proxy_arr.shape[0] != n:
        raise ValueError("y and proxy must have the same length")
    _require_finite(y_arr, "y")
    _require_finite(proxy_arr, "proxy")
    covar = _make_covariates(covariates, n)
    p = covar.shape[1]
    if names is None:
        exog_names = ["const"] + ["c%d" % (j + 1) for j in range(p)]
    else:
        exog_names = [str(v) for v in names]
        if len(exog_names) != 1 + p:
            raise ValueError("names must contain constant and covariate names, length %d" % (1 + p))
    instrument_arr = np.asarray(instrument, dtype=np.float64)
    if instrument_arr.ndim == 1:
        instrument_arr = instrument_arr.reshape(-1, 1)
    if instrument_arr.ndim != 2 or instrument_arr.shape[0] != n:
        raise ValueError("instrument must have one row per observation")
    _require_finite(instrument_arr, "instrument")
    exog = np.column_stack([np.ones(n, dtype=np.float64), covar])
    model = IV2SLS(
        y_arr,
        exog=exog,
        endog=_NamedColumn(proxy_arr.reshape(-1, 1), [str(exposure_name)]),
        instruments=instrument_arr,
        columns=exog_names,
        missing="raise",
    )
    fit_kwargs = {"cov_type": cov_type, "debiased": False, "use_t": True}
    if str(cov_type).lower() in ("clustered", "cluster") and clusters is not None:
        fit_kwargs["clusters"] = clusters
    result = model.fit(**fit_kwargs)
    naive = _fit_ols(y_arr, np.column_stack([np.ones(n, dtype=np.float64), proxy_arr, covar]))
    naive_exposure = float(naive.params[1])
    exposure_index = result.names.index(str(exposure_name))
    iv_exposure = float(result.params[exposure_index])
    implied = naive_exposure / iv_exposure if abs(iv_exposure) > 1e-15 else float("nan")
    first_stage = result.first_stage()
    result.method = "measurement_error_iv"
    result.naive_ols = naive
    result.implied_attenuation = implied
    extra_diag = {
        "naive_exposure": naive_exposure,
        "iv_exposure": iv_exposure,
        "implied_attenuation": implied,
        "instrument_count": int(instrument_arr.shape[1]),
        "first_stage_summary": first_stage.summary() if hasattr(first_stage, "summary") else str(first_stage),
    }
    result.diagnostics = dict(result.diagnostics)
    result.diagnostics["measurement_error"] = extra_diag
    return result


def pool_rubin(estimates, std_errors=None, *, variances=None, complete_df=None,
               names=None, alpha=0.05, nobs=None):
    """Pool repeated complete-data estimates with Rubin's rules.

    Implements the Barnard-Rubin degrees-of-freedom adjustment used by R mice.
    ``estimates`` may be a two-dimensional array with one row per imputation or
    a sequence of empirical results.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    result_list = None
    if isinstance(estimates, (list, tuple)) and estimates and hasattr(estimates[0], "params"):
        result_list = list(estimates)
        if std_errors is not None or variances is not None:
            raise ValueError("do not supply std_errors or variances with result objects")
        q_all = np.vstack([np.asarray(item.params, dtype=np.float64) for item in result_list])
        u_all = np.vstack([np.diag(np.asarray(item.cov, dtype=np.float64)) for item in result_list])
        if names is None:
            names = list(result_list[0].names)
        if complete_df is None:
            dfs = [int(item.df_resid) for item in result_list if int(item.df_resid) > 0]
            complete_df = min(dfs) if dfs else None
        if nobs is None:
            nobs = int(result_list[0].nobs)
    else:
        q_arr = np.asarray(estimates, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(-1, 1)
        if q_arr.ndim != 2:
            raise ValueError("estimates must be one-dimensional or two-dimensional")
        q_all = q_arr
        if std_errors is not None and variances is not None:
            raise ValueError("supply either std_errors or variances, not both")
        if std_errors is not None:
            se_arr = np.asarray(std_errors, dtype=np.float64)
            if se_arr.ndim == 1 and q_all.shape[1] == 1:
                se_arr = se_arr.reshape(-1, 1)
            if se_arr.shape != q_all.shape:
                raise ValueError("std_errors must have the same shape as estimates")
            _require_finite(se_arr, "std_errors")
            if np.any(se_arr < 0.0):
                raise ValueError("std_errors must be non-negative")
            u_all = se_arr ** 2
        elif variances is not None:
            var_arr = np.asarray(variances, dtype=np.float64)
            if var_arr.ndim == 1 and q_all.shape[1] == 1:
                var_arr = var_arr.reshape(-1, 1)
            if var_arr.shape != q_all.shape:
                raise ValueError("variances must have the same shape as estimates")
            _require_finite(var_arr, "variances")
            if np.any(var_arr < 0.0):
                raise ValueError("variances must be non-negative")
            u_all = var_arr
        else:
            raise ValueError("supply std_errors or variances")
    _require_finite(q_all, "estimates")
    _require_finite(u_all, "within variances")
    if q_all.shape[0] < 2:
        raise ValueError("at least two imputations are required")
    m = q_all.shape[0]
    k = q_all.shape[1]
    if names is None:
        names_out = ["param%d" % (j + 1) for j in range(k)]
    else:
        names_out = [str(v) for v in names]
        if len(names_out) != k:
            raise ValueError("names must match the number of parameters")
    if complete_df is not None:
        complete_df = int(complete_df)
        if complete_df <= 0:
            complete_df = None
    qbar = np.mean(q_all, axis=0)
    ubar = np.mean(u_all, axis=0)
    between = np.sum((q_all - qbar[None, :]) ** 2, axis=0) / float(m - 1)
    extra = (1.0 + 1.0 / float(m)) * between
    total = ubar + extra
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_inc = np.where(ubar > 0.0, extra / ubar, np.inf)
        lam_b = np.where(total > 0.0, extra / total, 0.0)
        df_old = np.where(lam_b > 0.0, (m - 1.0) / (lam_b ** 2), np.inf)
        if complete_df is None:
            df_obs = np.full(k, np.inf, dtype=np.float64)
            df_all = df_old.copy()
        else:
            df_com = float(complete_df)
            df_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com * (1.0 - lam_b)
            df_obs = np.where(df_obs > 0.0, df_obs, np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                df_all = np.where(
                    np.isfinite(df_old) & np.isfinite(df_obs),
                    df_old * df_obs / (df_old + df_obs),
                    np.where(np.isfinite(df_old), df_old, df_obs),
                )
        with np.errstate(divide="ignore", invalid="ignore"):
            fmi = np.where(
                np.isfinite(df_all),
                (rel_inc + 2.0 / (df_all + 3.0)) / (rel_inc + 1.0),
                (rel_inc + 0.0) / (rel_inc + 1.0),
            )
    covariance = np.diag(np.maximum(total, 0.0))
    result = RubinResult(
        params=qbar,
        cov=covariance,
        names=names_out,
        nobs=0 if nobs is None else int(nobs),
        df_vector=df_all,
        within_var=ubar,
        between_var=between,
        total_var=total,
        relative_increase=rel_inc,
        fraction_missing=fmi,
        complete_df=complete_df,
        cov_type="rubin",
        method="rubin_pooling",
        diagnostics={
            "imputations": int(m),
            "complete_df": complete_df,
            "lambda": lam_b,
            "relative_increase": rel_inc,
            "fraction_missing": fmi,
            "df": df_all,
        },
    )
    return result


def multiple_imputation(y, proxy, *, true_exposure=None, validation_mask=None,
                        validation_proxy=None, validation_true=None,
                        covariates=None, validation_covariates=None,
                        exposure_name="x", names=None, m=20, random_state=None,
                        alpha=0.05):
    """Multiple imputation for a noisy text-derived regressor.

    Draws calibration coefficients and residual variance from their posterior
    in the validation sample, imputes the latent regressor on the main sample
    by its calibrated conditional mean, fits the outcome model in each draw,
    and combines estimates with Rubin's rules. Independent residual noise is
    not added to the imputed regressor because such noise would re-introduce
    attenuation bias; uncertainty in the calibration coefficients is
    propagated through the between-imputation variance.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    m_int = int(m)
    if m_int < 2:
        raise ValueError("m must be at least 2")
    prep = _validate_rc_inputs(
        y, proxy, covariates, true_exposure, validation_mask,
        validation_proxy, validation_true, validation_covariates,
        exposure_name, names
    )
    y_arr = prep["y"]
    proxy_arr = prep["proxy"]
    covar = prep["covariates"]
    proxy_val = prep["validation_proxy"]
    true_val = prep["validation_true"]
    cov_val = prep["validation_covariates"]
    names_out = prep["names"]
    n = y_arr.shape[0]
    p = covar.shape[1]
    k = p + 2
    if n <= k:
        raise ValueError("main sample must have more than %d observations" % k)
    x_cal = np.column_stack([np.ones(proxy_val.shape[0], dtype=np.float64), proxy_val, cov_val])
    cal = _fit_ols(true_val, x_cal)
    resid_cal = true_val - x_cal @ cal.params
    df_cal = proxy_val.shape[0] - x_cal.shape[1]
    if df_cal <= 0:
        raise ValueError("validation residual degrees of freedom must be positive")
    sse = float(np.sum(resid_cal ** 2))
    if not np.isfinite(sse) or sse <= 0.0:
        raise ValueError("validation residuals have zero or non-finite variance")
    xtx_inv = np.linalg.pinv(x_cal.T @ x_cal)
    x_main = np.column_stack([np.ones(n, dtype=np.float64), proxy_arr, covar])
    rng = np.random.default_rng(random_state)
    estimates = np.empty((m_int, k), dtype=np.float64)
    variances = np.empty((m_int, k), dtype=np.float64)
    for rep in range(m_int):
        sigma2_draw = sse / float(rng.chisquare(df_cal))
        cov_draw = sigma2_draw * xtx_inv
        chol = np.linalg.cholesky(0.5 * (cov_draw + cov_draw.T))
        beta_draw = cal.params + chol @ rng.normal(size=k)
        true_imputed = x_main @ beta_draw
        design = np.column_stack([np.ones(n, dtype=np.float64), true_imputed, covar])
        outcome_fit = _fit_ols(y_arr, design)
        estimates[rep, :] = outcome_fit.params
        variances[rep, :] = np.diag(outcome_fit.cov)
    pooled = pool_rubin(
        estimates,
        variances=variances,
        complete_df=n - k,
        names=names_out,
        alpha=alpha,
        nobs=n,
    )
    pooled.method = "multiple_imputation"
    pooled.cov_type = "rubin"
    pooled.diagnostics["validation_mode"] = prep["mode"]
    pooled.diagnostics["n_validation"] = int(prep["n_validation"])
    pooled.diagnostics["n_main"] = int(n)
    pooled.diagnostics["m"] = m_int
    pooled.imputation_estimates = estimates
    pooled.imputation_variances = variances
    return pooled


def validation_debias_mean(y, yhat, yhat_unlabeled, *, tune=True, alpha=0.05):
    """Prediction-powered debiasing of a mean from a small labeled audit set.

    Combines a small validated sample with model scores or large-language-model
    ratings on a larger unlabeled sample. With ``tune=True`` the PPI++ weight
    is chosen from labeled covariance and predication variance.
    """
    z = _normal_critical(alpha)
    y_arr = _as_1d(y, "y")
    f_arr = _as_1d(yhat, "yhat")
    fu_arr = _as_1d(yhat_unlabeled, "yhat_unlabeled")
    if y_arr.shape[0] != f_arr.shape[0]:
        raise ValueError("y and yhat must have the same length")
    _require_finite(y_arr, "y")
    _require_finite(f_arr, "yhat")
    _require_finite(fu_arr, "yhat_unlabeled")
    n = y_arr.shape[0]
    n_unl = fu_arr.shape[0]
    if n < 4:
        raise ValueError("at least four labeled observations are required")
    if n_unl < 4:
        raise ValueError("at least four unlabeled observations are required")
    var_f_lab = float(np.var(f_arr, ddof=1))
    cov_yf = float(np.cov(y_arr, f_arr, ddof=1)[0, 1])
    if tune:
        if not np.isfinite(var_f_lab) or var_f_lab <= 1e-300:
            lam = 0.0
        else:
            lam = float(np.clip(cov_yf / (var_f_lab * (1.0 + n / float(n_unl))), 0.0, 1.0))
    else:
        lam = 1.0
    rectified = y_arr - lam * f_arr
    estimate = float(lam * np.mean(fu_arr) + np.mean(rectified))
    var_unl = float(lam ** 2 * np.var(fu_arr, ddof=1) / n_unl)
    var_lab = float(np.var(rectified, ddof=1) / n)
    variance = var_unl + var_lab
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("PPI variance estimate is zero or non-finite")
    se = math.sqrt(variance)
    classical_est = float(np.mean(y_arr))
    classical_se = float(np.std(y_arr, ddof=1) / math.sqrt(n))
    return EmpiricalResult(
        params=np.array([estimate], dtype=np.float64),
        cov=np.array([[variance]], dtype=np.float64),
        names=["mean"],
        nobs=n + n_unl,
        df_resid=n - 1,
        cov_type="ppi",
        use_t=False,
        method="validation_debias_mean",
        diagnostics={
            "lambda": lam,
            "tuned": bool(tune),
            "n_labeled": int(n),
            "n_unlabeled": int(n_unl),
            "classical_estimate": classical_est,
            "classical_se": classical_se,
            "imputed_mean": float(np.mean(fu_arr)),
            "var_ratio_vs_classical": variance / (classical_se ** 2) if classical_se > 0 else float("nan"),
        },
    )


def validation_debias_ols(X, y, yhat, X_unlabeled, yhat_unlabeled, *, tune=True,
                          add_intercept=True, target=None, alpha=0.05,
                          names=None):
    """Prediction-powered ordinary least squares with a labeled audit set."""
    z = _normal_critical(alpha)
    y_arr = _as_1d(y, "y")
    f_arr = _as_1d(yhat, "yhat")
    fu_arr = _as_1d(yhat_unlabeled, "yhat_unlabeled")
    _require_finite(y_arr, "y")
    _require_finite(f_arr, "yhat")
    _require_finite(fu_arr, "yhat_unlabeled")
    x_lab = np.asarray(X, dtype=np.float64)
    if x_lab.ndim == 1:
        x_lab = x_lab.reshape(-1, 1)
    if x_lab.ndim != 2:
        raise ValueError("X must be one-dimensional or two-dimensional")
    x_unl = np.asarray(X_unlabeled, dtype=np.float64)
    if x_unl.ndim == 1:
        x_unl = x_unl.reshape(-1, 1)
    if x_unl.ndim != 2:
        raise ValueError("X_unlabeled must be one-dimensional or two-dimensional")
    _require_finite(x_lab, "X")
    _require_finite(x_unl, "X_unlabeled")
    if x_lab.shape[1] != x_unl.shape[1]:
        raise ValueError("X and X_unlabeled must have the same number of columns")
    if x_lab.shape[0] != y_arr.shape[0] or f_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X, y and yhat must have the same number of rows")
    if x_unl.shape[0] != fu_arr.shape[0]:
        raise ValueError("X_unlabeled and yhat_unlabeled must have the same number of rows")
    if add_intercept:
        x_lab = np.column_stack([np.ones(x_lab.shape[0], dtype=np.float64), x_lab])
        x_unl = np.column_stack([np.ones(x_unl.shape[0], dtype=np.float64), x_unl])
        if names is None:
            default_names = ["const"] + ["x%d" % (j + 1) for j in range(x_lab.shape[1] - 1)]
        else:
            default_names = ["const"] + [str(v) for v in names]
    else:
        if names is None:
            default_names = ["x%d" % (j + 1) for j in range(x_lab.shape[1])]
        else:
            default_names = [str(v) for v in names]
    if len(default_names) != x_lab.shape[1]:
        raise ValueError("names must match the number of design columns")
    n, p = x_lab.shape
    n_unl = x_unl.shape[0]
    if n < p + 2:
        raise ValueError("labeled sample needs at least %d observations" % (p + 2))
    if n_unl < p + 2:
        raise ValueError("unlabeled sample needs at least %d observations" % (p + 2))
    beta_f_unl, psi_f_unl = _ppi_ols_influence(x_unl, fu_arr)
    beta_y_lab, psi_y_lab = _ppi_ols_influence(x_lab, y_arr)
    beta_f_lab, psi_f_lab = _ppi_ols_influence(x_lab, f_arr)
    var_psi_f_unl = np.var(psi_f_unl, axis=0, ddof=1)
    var_psi_f_lab = np.var(psi_f_lab, axis=0, ddof=1)
    cov_psi = np.array([
        float(np.cov(psi_y_lab[:, j], psi_f_lab[:, j], ddof=1)[0, 1])
        for j in range(p)
    ])
    if tune:
        lam = np.array([
            _ppi_tuned_lambda(float(cov_psi[j]), float(var_psi_f_lab[j]), n, n_unl)
            for j in range(p)
        ])
    else:
        lam = np.ones(p, dtype=np.float64)
    beta_pp = lam * beta_f_unl + (beta_y_lab - lam * beta_f_lab)
    var_pp = (lam ** 2) * var_psi_f_unl / n_unl + np.var(
        psi_y_lab - lam[None, :] * psi_f_lab, axis=0, ddof=1
    ) / n
    se_pp = np.sqrt(np.maximum(var_pp, 0.0))
    if not np.all(np.isfinite(se_pp)) or np.any(se_pp <= 0.0):
        raise ValueError("PPI OLS variance estimates are zero or non-finite")
    se_classical = np.sqrt(np.var(psi_y_lab, axis=0, ddof=1) / n)
    if target is not None:
        if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
            idx = int(target)
            if not 0 <= idx < p:
                raise ValueError("target index out of range")
        elif str(target) in default_names:
            idx = default_names.index(str(target))
        else:
            raise ValueError("target name not found in design names")
    else:
        idx = 1 if add_intercept and p > 1 else 0
    result = EmpiricalResult(
        params=beta_pp,
        cov=np.diag(np.maximum(var_pp, 0.0)),
        names=default_names,
        nobs=n + n_unl,
        df_resid=n - p,
        cov_type="ppi",
        use_t=False,
        method="validation_debias_ols",
        diagnostics={
            "lambda": lam,
            "tuned": bool(tune),
            "n_labeled": int(n),
            "n_unlabeled": int(n_unl),
            "target": default_names[idx],
            "target_index": int(idx),
            "classical_estimate": beta_y_lab,
            "classical_se": se_classical,
            "imputed_estimate": beta_f_unl,
            "var_ratio_vs_classical": np.where(
                se_classical > 0, var_pp / (se_classical ** 2), np.nan
            ),
        },
    )
    result.detail = {
        "term": list(default_names),
        "estimate": beta_pp.copy(),
        "se": se_pp.copy(),
        "ci_low": beta_pp - z * se_pp,
        "ci_high": beta_pp + z * se_pp,
        "lambda": lam.copy(),
        "classical_estimate": beta_y_lab.copy(),
        "classical_se": se_classical.copy(),
    }
    return result


def _ppi_tuned_lambda(cov_yf, var_f, n, n_unl):
    if not np.isfinite(var_f) or var_f <= 1e-300:
        return 0.0
    return float(np.clip(cov_yf / (var_f * (1.0 + n / float(n_unl))), 0.0, 1.0))


def _ppi_ols_influence(x, y):
    n = x.shape[0]
    gram = x.T @ x / float(n)
    try:
        gram_inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError as exc:
        raise ValueError("design matrix is singular: %s" % exc)
    beta = gram_inv @ (x.T @ y / float(n))
    resid = y - x @ beta
    psi = (x * resid[:, None]) @ gram_inv.T
    return beta, psi


def measurement_error_sensitivity(estimate, reliability_bounds=(0.5, 1.0), *,
                                  se=None, term=None, n_grid=11, alpha=0.05):
    """Report corrected estimates across a grid of candidate reliabilities.

    When no validation sample is available, reliability is unidentified. The
    sensitivity table quantifies how effect sizes and confidence intervals
    change for reliability values inside the plausible range.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    bounds = list(reliability_bounds)
    if len(bounds) != 2:
        raise ValueError("reliability_bounds must contain lower and upper values")
    low, high = float(bounds[0]), float(bounds[1])
    if not 0.0 < low <= high <= 1.0:
        raise ValueError("reliability_bounds must satisfy 0 < lower <= upper <= 1")
    n_grid = int(n_grid)
    if n_grid < 1:
        raise ValueError("n_grid must be at least 1")
    base_result = None
    if hasattr(estimate, "params") and hasattr(estimate, "std_errors"):
        base_result = estimate
        params_all = np.asarray(base_result.params, dtype=np.float64)
        se_all = np.asarray(base_result.std_errors, dtype=np.float64)
        names_all = list(base_result.names)
        if term is None:
            idx = None
            for j, name in enumerate(names_all):
                if name.lower() not in ("const", "intercept"):
                    idx = j
                    break
            if idx is None:
                idx = 0
        elif isinstance(term, (int, np.integer)) and not isinstance(term, bool):
            idx = int(term)
            if not 0 <= idx < params_all.shape[0]:
                raise ValueError("term index out of range")
        elif str(term) in names_all:
            idx = names_all.index(str(term))
        else:
            raise ValueError("term name not found")
        est = params_all[idx:idx + 1]
        se_arr = se_all[idx:idx + 1]
        names_out = [names_all[idx]]
        if base_result.use_t and base_result.df_inference > 0:
            crit = float(t_ppf(1.0 - alpha / 2.0, base_result.df_inference))
        else:
            crit = float(normal_ppf(1.0 - alpha / 2.0))
    else:
        est_arr = _as_1d(estimate, "estimate")
        if se is None:
            raise ValueError("se is required when estimate is not an EmpiricalResult")
        se_arr = _as_1d(se, "se")
        if se_arr.shape != est_arr.shape:
            raise ValueError("se must have the same length as estimate")
        est = est_arr
        se_arr = se_arr
        names_out = ["value"] if est.size == 1 else ["param%d" % (j + 1) for j in range(est.size)]
        crit = float(normal_ppf(1.0 - alpha / 2.0))
    grid = np.linspace(low, high, n_grid)
    corrected = est[None, :] / grid[:, None]
    corrected_se = se_arr[None, :] / grid[:, None]
    return MeasurementErrorSensitivityResult(
        grid=grid,
        params=corrected,
        std_errors=corrected_se,
        lower=corrected - crit * corrected_se,
        upper=corrected + crit * corrected_se,
        names=names_out,
        alpha=alpha,
    )