"""Result container and inference helpers for the empirical estimators."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import format_float, format_pvalue
from ._distributions import (
    chi2_ppf,
    chi2_pvalue,
    f_ppf,
    f_pvalue,
    normal_ppf,
    t_ppf,
    t_two_sided_pvalue,
)
from ._linalg import is_positive_definite, pinv, symmetrize


class TestStatistic(object):
    """A Wald, F or chi-squared statistic with its sampling distribution."""

    __test__ = False

    def __init__(self, stat, df, df_denom=None, pvalue=None, name="",
                 null="", dist=None):
        self.stat = float(stat)
        self.df = int(df)
        self.df_denom = None if df_denom is None else int(df_denom)
        self.null = str(null)
        self.name = str(name)
        if dist is None:
            dist = "F" if self.df_denom is not None else "chi2"
        self.dist = dist
        if pvalue is None:
            if self.dist == "F":
                pvalue = f_pvalue(self.stat, self.df, self.df_denom)
            elif self.dist == "chi2":
                pvalue = chi2_pvalue(self.stat, self.df)
            elif self.dist == "t":
                pvalue = t_two_sided_pvalue(self.stat, self.df)
            elif self.dist == "normal":
                pvalue = 2.0 * 0.5 * math.erfc(abs(self.stat) / math.sqrt(2.0))
            else:
                raise ValueError("unknown statistic distribution")
        self.pvalue = float(pvalue)

    @property
    def pval(self):
        return self.pvalue

    def critical_value(self, alpha=0.05):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        q = 1.0 - alpha
        if self.dist == "F":
            return f_ppf(q, self.df, self.df_denom)
        if self.dist == "chi2":
            return chi2_ppf(q, self.df)
        if self.dist == "t":
            return t_ppf(q, self.df)
        return normal_ppf(q)

    def summary(self):
        lines = []
        if self.name:
            lines.append(self.name)
        lines.append("Statistic: %s" % format_float(self.stat))
        lines.append("Distribution: %s" % self.dist)
        lines.append("Degrees of freedom: %d" % self.df)
        if self.df_denom is not None:
            lines.append("Denominator degrees of freedom: %d" % self.df_denom)
        lines.append("P-value: %s" % format_pvalue(self.pvalue))
        if self.null:
            lines.append("Null hypothesis: %s" % self.null)
        return "\n".join(lines)

    def __repr__(self):
        return "TestStatistic(stat=%r, df=%r, pvalue=%r, dist=%r)" % (
            self.stat, self.df, self.pvalue, self.dist
        )


class EmpiricalResult(object):
    """Common result container for OLS, WLS and IV estimators."""

    def __init__(
        self,
        *,
        params,
        cov,
        names,
        nobs,
        df_resid,
        df_inference=None,
        df_model=None,
        rank=None,
        residuals=None,
        fitted=None,
        depname="y",
        cov_type="nonrobust",
        use_t=True,
        rsquared=None,
        rsquared_adj=None,
        f_statistic=None,
        f_pvalue=None,
        method="ols",
        model=None,
        design_info=None,
        diagnostics=None,
        weights=None,
        metadata=None,
        extra=None,
    ):
        self.params = np.asarray(params, dtype=np.float64).reshape(-1)
        self.cov = symmetrize(np.asarray(cov, dtype=np.float64))
        self.names = [str(name) for name in names]
        self.depname = str(depname)
        self.nobs = int(nobs)
        self.df_resid = int(df_resid)
        self.df_inference = int(df_resid if df_inference is None else df_inference)
        self.df_model = None if df_model is None else int(df_model)
        self.rank = int(rank if rank is not None else self.params.shape[0])
        self.residuals = None if residuals is None else np.asarray(residuals, dtype=np.float64).reshape(-1)
        self.fitted = None if fitted is None else np.asarray(fitted, dtype=np.float64).reshape(-1)
        self.cov_type = str(cov_type)
        self.use_t = bool(use_t)
        self.rsquared = None if rsquared is None else float(rsquared)
        self.rsquared_adj = None if rsquared_adj is None else float(rsquared_adj)
        self.f_statistic = None if f_statistic is None else float(f_statistic)
        self.f_pvalue = None if f_pvalue is None else float(f_pvalue)
        self.method = str(method)
        self.model = model
        self.design_info = design_info
        self.diagnostics = dict(diagnostics or {})
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
        self.metadata = dict(metadata or {})
        self.extra = dict(extra or {})
        for key, value in self.extra.items():
            if not hasattr(self, key):
                setattr(self, key, value)
        with np.errstate(invalid="ignore"):
            self.std_errors = np.sqrt(np.diag(self.cov))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.tstats = np.where(self.std_errors > 0,
                                   self.params / self.std_errors, np.nan)
        if self.use_t:
            self.pvalues = np.array([
                t_two_sided_pvalue(value, self.df_inference)
                if self.df_inference > 0 else np.nan
                for value in self.tstats
            ])
        else:
            self.pvalues = np.array([
                math.erfc(abs(value) / math.sqrt(2.0))
                if math.isfinite(value) else np.nan
                for value in self.tstats
            ])
        self._critical_cache = {}

    @property
    def bse(self):
        return self.std_errors

    @property
    def tvalues(self):
        return self.tstats

    @property
    def params_array(self):
        return self.params

    def critical_value(self, level=0.95):
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        if level in self._critical_cache:
            return self._critical_cache[level]
        alpha = 1.0 - level
        if self.use_t:
            if self.df_inference <= 0:
                value = float("nan")
            else:
                value = t_ppf(1.0 - alpha / 2.0, self.df_inference)
        else:
            value = normal_ppf(1.0 - alpha / 2.0)
        self._critical_cache[level] = value
        return value

    def conf_int(self, level=0.95):
        q = self.critical_value(level)
        lower = self.params - q * self.std_errors
        upper = self.params + q * self.std_errors
        return np.column_stack([lower, upper])

    def wald_test(self, restrictions, value=None, name="Wald test",
                  use_f=None):
        """Test R beta = q and return a TestStatistic."""
        k = self.params.shape[0]
        if isinstance(restrictions, str):
            if restrictions not in self.names:
                raise KeyError("unknown parameter name %r" % restrictions)
            matrix = np.zeros((1, k), dtype=np.float64)
            matrix[0, self.names.index(restrictions)] = 1.0
        elif isinstance(restrictions, (list, tuple)) and restrictions and isinstance(restrictions[0], str):
            matrix = np.zeros((len(restrictions), k), dtype=np.float64)
            for row, term in enumerate(restrictions):
                if term not in self.names:
                    raise KeyError("unknown parameter name %r" % term)
                matrix[row, self.names.index(term)] = 1.0
        else:
            matrix = np.asarray(restrictions, dtype=np.float64)
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != k:
            raise ValueError("restrictions must have %d columns" % k)
        q = np.zeros((matrix.shape[0], 1), dtype=np.float64)
        if value is not None:
            raw_value = np.asarray(value, dtype=np.float64)
            if raw_value.ndim == 0:
                q = np.full((matrix.shape[0], 1), float(raw_value), dtype=np.float64)
            else:
                q = raw_value.reshape(-1, 1)
                if q.shape[0] != matrix.shape[0]:
                    raise ValueError("value must have one entry per restriction")
        diff = matrix @ self.params.reshape(-1, 1) - q
        cov_r = matrix @ self.cov @ matrix.T
        if not is_positive_definite(cov_r):
            raise ValueError("restricted covariance is not positive definite")
        stat = float(np.asarray(diff.T @ np.linalg.inv(cov_r) @ diff).reshape(-1)[0])
        qrows = int(matrix.shape[0])
        if use_f is None:
            use_f = self.use_t and self.df_inference > 0
        if use_f:
            stat = stat / qrows
            return TestStatistic(
                stat, qrows, df_denom=self.df_inference, name=name,
                null="R beta = q", dist="F",
            )
        return TestStatistic(
            stat, qrows, name=name, null="R beta = q", dist="chi2",
        )

    def fitted_values(self):
        if self.fitted is None:
            raise ValueError("fitted values are not available")
        return self.fitted

    def predict(self, exog=None):
        if exog is None:
            if self.fitted is None:
                raise ValueError("exog is required because fitted values are absent")
            return self.fitted.copy()
        from ._design import add_constant_for_prediction
        if self.design_info is not None:
            matrix = add_constant_for_prediction(exog, self.design_info)
        else:
            matrix = np.asarray(exog, dtype=np.float64)
            if matrix.ndim == 1:
                matrix = matrix.reshape(-1, 1)
        if matrix.shape[1] != self.params.shape[0]:
            raise ValueError("exog must have %d columns" % self.params.shape[0])
        return matrix @ self.params

    def summary(self, digits=4):
        lines = []
        lines.append("%s Estimation Summary" % self.method.upper())
        lines.append("Dependent variable: %s" % self.depname)
        lines.append("Observations: %d" % self.nobs)
        lines.append("Residual degrees of freedom: %d" % self.df_resid)
        lines.append("Rank: %d" % self.rank)
        lines.append("Covariance: %s" % self.cov_type)
        if self.rsquared is not None:
            lines.append("R-squared: %s" % format_float(self.rsquared, digits))
        if self.rsquared_adj is not None:
            lines.append("Adjusted R-squared: %s" % format_float(self.rsquared_adj, digits))
        if self.f_statistic is not None:
            lines.append("F-statistic: %s" % format_float(self.f_statistic, digits))
        if self.f_pvalue is not None:
            lines.append("F p-value: %s" % format_pvalue(self.f_pvalue))
        lines.append("")
        header = "%-18s %12s %12s %12s %10s %12s %12s" % (
            "Variable", "Coef", "Std.Err", "t", "P>|t|", "Lower", "Upper"
        )
        lines.append(header)
        lines.append("-" * len(header))
        ci = self.conf_int(0.95)
        for index, name in enumerate(self.names):
            lines.append("%-18s %12s %12s %12s %10s %12s %12s" % (
                name,
                format_float(self.params[index], digits),
                format_float(self.std_errors[index], digits),
                format_float(self.tstats[index], digits),
                format_pvalue(self.pvalues[index]),
                format_float(ci[index, 0], digits),
                format_float(ci[index, 1], digits),
            ))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "params": self.params.copy(),
            "cov": self.cov.copy(),
            "std_errors": self.std_errors.copy(),
            "tstats": self.tstats.copy(),
            "pvalues": self.pvalues.copy(),
            "names": list(self.names),
            "nobs": self.nobs,
            "df_resid": self.df_resid,
            "rank": self.rank,
            "cov_type": self.cov_type,
            "rsquared": self.rsquared,
            "rsquared_adj": self.rsquared_adj,
            "f_statistic": self.f_statistic,
            "f_pvalue": self.f_pvalue,
            "method": self.method,
            "diagnostics": dict(self.diagnostics),
        }

    def __repr__(self):
        return "EmpiricalResult(method=%r, nobs=%d, params=%d, cov_type=%r)" % (
            self.method, self.nobs, self.params.shape[0], self.cov_type
        )