"""Native two-stage least squares and instrumental-variable diagnostics.

The estimator follows the k-class pinv path of linearmodels 7.1 with kappa=1:
parameters are estimated from the projected regressors, and covariance uses
the same scaling and cluster union formulas. Only NumPy is required at runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import (
    as_float_1d,
    as_float_2d,
    dependent_name,
    finite_mask,
    names_for,
    normalize_weights,
)
from ._design import DesignInfo, combine_groups, has_constant_column
from ._distributions import chi2_pvalue, f_pvalue, f_sf
from ._linalg import (
    column_full_rank,
    group_sorted_sums,
    is_positive_definite,
    matrix_rank,
    pinv,
    project,
    symmetrize,
)
from ._result import EmpiricalResult, TestStatistic
from ._unsupported import UnsupportedOperation


_COV_ALIASES_UNADJUSTED = (
    "unadjusted", "homoskedastic", "homo", "homoskedasticcovariance",
)
_COV_ALIASES_ROBUST = (
    "robust", "heteroskedastic", "hccm", "heteroskedasticcovariance",
)
_COV_ALIASES_CLUSTER = (
    "clustered", "cluster", "one_way", "onewayclusteredcovariance",
)


def _normalize_iv_cov_type(cov_type):
    value = str(cov_type).strip().lower().replace("-", "_")
    if value in _COV_ALIASES_UNADJUSTED:
        return "unadjusted"
    if value in _COV_ALIASES_ROBUST:
        return "robust"
    if value in _COV_ALIASES_CLUSTER:
        return "clustered"
    raise ValueError(
        "unsupported cov_type %r; use unadjusted, robust or clustered"
        % cov_type
    )


def _spans_constant(x):
    """Whether the column space of x contains a nonzero constant vector."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return False
    if arr.shape[1] == 0:
        return False
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    rank_x = matrix_rank(arr)
    rank_aug = matrix_rank(np.hstack([arr, ones]))
    return bool(rank_aug == rank_x)


def _cluster_union_ids(encoded):
    _, inverse = np.unique(np.ascontiguousarray(encoded), axis=0,
                           return_inverse=True)
    return inverse.astype(np.int64).reshape(-1)


def _cov_cluster_base(values, groups):
    """Native equivalent of linearmodels.shared.covariance.cov_cluster."""
    group_count = int(np.unique(groups).size)
    if group_count < 2:
        raise ValueError(
            "a clustered covariance requires at least two clusters, but clusters has one"
        )
    sums = group_sorted_sums(values, groups)
    return (sums.T @ sums) / float(values.shape[0])


def _iv_cluster_score_covariance(xhat_e, groups, debiased, scale):
    """Free function so the exact linearmodels rescaling is easy to audit."""
    if groups.shape[1] == 1:
        s = _cov_cluster_base(xhat_e, groups[:, 0])
        ns = [int(np.unique(groups[:, 0]).size)]
        if debiased:
            g = ns[0]
            s = s * (g / float(g - 1)) * (
                float(xhat_e.shape[0] - 1) / float(xhat_e.shape[0])
            )
    else:
        g0 = int(np.unique(groups[:, 0]).size)
        g1 = int(np.unique(groups[:, 1]).size)
        s0 = _cov_cluster_base(xhat_e, groups[:, 0])
        s1 = _cov_cluster_base(xhat_e, groups[:, 1])
        union = _cluster_union_ids(groups)
        g01 = int(np.unique(union).size)
        s01 = _cov_cluster_base(xhat_e, union)
        if debiased:
            nobs = float(xhat_e.shape[0])
            s0 = s0 * (g0 / float(g0 - 1)) * ((nobs - 1.0) / nobs)
            s1 = s1 * (g1 / float(g1 - 1)) * ((nobs - 1.0) / nobs)
            s01 = s01 * (g01 / float(g01 - 1)) * ((nobs - 1.0) / nobs)
        s = s0 + s1 - s01
        ns = [g0, g1, g01]
    if debiased:
        s = scale * s
    return s, ns


class IVResult(EmpiricalResult):
    """Result container for IV2SLS with first-stage and weak-IV diagnostics."""

    def __init__(self, iv_model=None, **kwargs):
        super(IVResult, self).__init__(**kwargs)
        self._iv_model = iv_model
        self.debiased = bool(kwargs.get("extra", {}).get("debiased", False))
        self.kappa = 1.0
        self.fit_method = "pinv"

    def first_stage(self):
        if self._iv_model is None:
            raise ValueError("the model reference is unavailable")
        return self._iv_model.first_stage(self)

    def first_stage_diagnostics(self):
        return self.first_stage().diagnostics

    def anderson_rubin_wald(self, value=None):
        if self._iv_model is None:
            raise ValueError("the model reference is unavailable")
        return self._iv_model.anderson_rubin_test(self, value=value)

    def ar_test(self, value=None):
        return self.anderson_rubin_wald(value=value)

    def predict(self, exog=None, endog=None, *, params=None):
        if endog is not None or params is not None:
            values = self.params if params is None else params
            if self._iv_model is not None:
                return self._iv_model.predict(
                    values, exog=exog, endog=endog
                )
            blocks = []
            if exog is not None:
                blocks.append(np.asarray(exog, dtype=np.float64))
            blocks.append(np.asarray(endog, dtype=np.float64))
            matrix = np.hstack([block.reshape(-1, 1) if block.ndim == 1 else block for block in blocks])
            return matrix @ np.asarray(values, dtype=np.float64).reshape(-1)
        return super(IVResult, self).predict(exog)

    def weak_instrument_summary(self, f_threshold=10.0):
        fs = self.first_stage()
        rows = []
        for item in fs.diagnostics:
            fval = item["f.stat"]
            rows.append({
                "endogenous": item["name"],
                "f_stat": fval,
                "p_value": item["f.pval"],
                "distribution": item["f.dist"],
                "partial_r2": item["partial.rsquared"],
                "shea_r2": item["shea.rsquared"],
                "passes_f_rule": bool(fval >= f_threshold) if np.isfinite(fval) else False,
                "weak": bool(fval < f_threshold) if np.isfinite(fval) else True,
            })
        return rows


@dataclass
class FirstStageDiagnostic(object):
    name: str
    rsquared: float
    partial_rsquared: float
    shea_rsquared: float
    f_stat: float
    f_pvalue: float
    f_dist: str

    def as_dict(self):
        return {
            "name": self.name,
            "rsquared": self.rsquared,
            "partial.rsquared": self.partial_rsquared,
            "shea.rsquared": self.shea_rsquared,
            "f.stat": self.f_stat,
            "f.pval": self.f_pvalue,
            "f.dist": self.f_dist,
        }


class FirstStageResults(object):
    """First-stage fit diagnostics without a pandas dependency."""

    def __init__(self, endog_names, diagnostics, individual):
        self.endog = list(endog_names)
        self.diagnostics = [item.as_dict() for item in diagnostics]
        self.individual = dict(individual)
        self._items = diagnostics

    def rsquared(self, endog=None):
        return self._select(endog, "rsquared")

    def partial_rsquared(self, endog=None):
        return self._select(endog, "partial_rsquared")

    def shea_rsquared(self, endog=None):
        return self._select(endog, "shea_rsquared")

    def f_statistic(self, endog=None):
        return self._select(endog, "f_stat")

    def f_pvalue(self, endog=None):
        return self._select(endog, "f_pvalue")

    def _select(self, endog, attr):
        if endog is None:
            return [getattr(item, attr) for item in self._items]
        if endog not in self.endog:
            raise KeyError("unknown endogenous variable %r" % endog)
        return getattr(self._items[self.endog.index(endog)], attr)

    def summary(self, digits=4):
        lines = ["First Stage Estimation Results"]
        lines.append("%-18s %14s" % ("Variable", "Endogenous"))
        for index, name in enumerate(self.endog):
            item = self._items[index]
            lines.append("")
            lines.append("Endogenous: %s" % name)
            lines.append("  R-squared: %.4f" % item.rsquared)
            lines.append("  Partial R-squared: %.4f" % item.partial_rsquared)
            lines.append("  Shea's R-squared: %.4f" % item.shea_rsquared)
            lines.append("  Partial F-statistic: %.4f" % item.f_stat)
            lines.append("  P-value: %.4f" % item.f_pvalue)
            lines.append("  Distribution: %s" % item.f_dist)
        return "\n".join(lines)

    def __getitem__(self, key):
        if key in self.individual:
            return self.individual[key]
        if key in self.endog:
            return self._items[self.endog.index(key)]
        raise KeyError(key)


class IV2SLS(object):
    """Two-stage least squares with native linearmodels-compatible inference."""

    def __init__(self, dependent, exog=None, endog=None, instruments=None, *,
                 weights=None, missing="drop", columns=None):
        self.dependent_input = dependent
        self.exog_input = exog
        self.endog_input = endog
        self.instruments_input = instruments
        self.weights_input = weights
        self.missing = str(missing)
        self.columns = None if columns is None else [str(c) for c in columns]
        self._prepare()

    def _prepare(self):
        y_all = as_float_1d(self.dependent_input, "dependent")
        n_original = y_all.shape[0]
        exog_raw = None if self.exog_input is None else as_float_2d(self.exog_input, "exog")
        endog_raw = None if self.endog_input is None else as_float_2d(self.endog_input, "endog")
        instr_raw = None if self.instruments_input is None else as_float_2d(self.instruments_input, "instruments")
        for name, arr in (("exog", exog_raw), ("endog", endog_raw),
                          ("instruments", instr_raw)):
            if arr is not None and arr.shape[0] != n_original:
                raise ValueError("%s must have the same number of rows as dependent" % name)
        weights_raw = None
        if self.weights_input is not None:
            weights_raw = as_float_1d(self.weights_input, "weights")
            if weights_raw.shape[0] != n_original:
                raise ValueError("weights must have the same number of rows as dependent")
        if endog_raw is None and instr_raw is None:
            raise ValueError(
                "IV2SLS requires at least one endogenous regressor and instrument; "
                "use OLS for models without endogenous regressors"
            )
        if endog_raw is None or instr_raw is None:
            raise ValueError("endog and instruments must both be supplied")
        if instr_raw.shape[1] < endog_raw.shape[1]:
            raise ValueError("at least as many instruments as endogenous regressors are required")
        present = [arr for arr in (y_all, exog_raw, endog_raw, instr_raw, weights_raw)
                   if arr is not None]
        mask = finite_mask(*present)
        dropped = np.nonzero(~mask)[0]
        if dropped.size and self.missing == "raise":
            raise ValueError("missing or non-finite values found in IV inputs")
        if self.missing not in ("drop", "raise"):
            raise ValueError('missing must be "drop" or "raise"')
        if not np.any(mask):
            raise ValueError("no observations remain after removing missing rows")
        y = y_all[mask]
        exog = None if exog_raw is None else exog_raw[mask]
        endog = endog_raw[mask]
        instr = instr_raw[mask]
        if weights_raw is not None:
            if np.any(weights_raw[mask] <= 0):
                raise ValueError("weights must be strictly positive")
            weights = normalize_weights(weights_raw[mask], y.shape[0])
        else:
            weights = np.ones(y.shape[0], dtype=np.float64)
        n = y.shape[0]
        if exog is None:
            exog = np.zeros((n, 0), dtype=np.float64)
            exog_names = []
        elif self.columns is not None:
            nexog = exog.shape[1]
            exog_names = self.columns[:nexog]
        elif hasattr(self.exog_input, "columns"):
            exog_names = [str(c) for c in self.exog_input.columns]
        else:
            exog_names = ["exog%d" % (i + 1) for i in range(exog.shape[1])]
        if hasattr(self.endog_input, "columns"):
            endog_names = [str(c) for c in self.endog_input.columns]
        else:
            endog_names = ["endog%d" % (i + 1) for i in range(endog.shape[1])]
        if hasattr(self.instruments_input, "columns"):
            instr_names = [str(c) for c in self.instruments_input.columns]
        else:
            instr_names = ["instruments%d" % (i + 1) for i in range(instr.shape[1])]
        x = np.hstack([exog, endog])
        z = np.hstack([exog, instr])
        if x.shape[1] == 0:
            raise ValueError("the model must contain at least one regressor")
        # Match the rank checks of the linearmodels pinv path.
        if not column_full_rank(x):
            raise ValueError("[exog, endog] does not have full column rank")
        if not column_full_rank(z):
            raise ValueError("[exog, instruments] does not have full column rank")
        names = exog_names + endog_names
        self._y = y
        self._x = x
        self._z = z
        self._exog = exog
        self._endog = endog
        self._instruments = instr
        self._weights = weights
        self._names = names
        self.exog_names = exog_names
        self.endog_names = endog_names
        self.instrument_names = instr_names
        self._exog_pandas = exog
        self.nobs = int(n)
        self.n_original = int(n_original)
        self.dropped_rows = dropped.tolist()
        self.has_constant = _spans_constant(x)
        self.constant_present = has_constant_column(x)
        self.design_info = DesignInfo(
            names=list(names), n_original=n_original, n_used=int(n),
            dropped_rows=dropped.tolist(), added_constant=False,
            constant_present=bool(self.constant_present),
            rank=matrix_rank(x), ncols=int(x.shape[1]),
        )
        self._rank = matrix_rank(x)
        self._last_result = None

    def _weighted_data(self):
        root_w = np.sqrt(self._weights)
        return (self._y * root_w, self._x * root_w[:, None],
                self._z * root_w[:, None], root_w)

    def fit(self, *, cov_type="robust", debiased=False, clusters=None,
            extra_df=0, use_t=None, method="pinv", **cov_config):
        raw_cov = str(cov_type).strip().lower().replace("-", "_")
        if raw_cov in ("kernel", "driscoll_kraay", "dk", "ac", "autocorrelated"):
            return UnsupportedOperation(
                "IV2SLS.fit",
                "cov_type=%r is not implemented for the native IV estimator"
                % cov_type,
                alternatives=[
                    "use cov_type='robust' for heteroskedasticity",
                    "use cov_type='clustered' with clusters for dependence",
                ],
                supported_options=["unadjusted", "robust", "clustered"],
            )
        cov_name = _normalize_iv_cov_type(cov_type)
        if method is None:
            method = "pinv"
        method_value = str(method).lower()
        if method_value not in ("pinv", "qr"):
            raise ValueError('method must be "pinv" or "qr"')
        if cov_config:
            allowed = {"extra_df", "debiased", "clusters", "center"}
            unknown = sorted(set(cov_config) - allowed)
            if unknown:
                raise ValueError("unknown cov_config keys: %s" % ", ".join(unknown))
        if extra_df < 0:
            raise ValueError("extra_df must be non-negative")
        wy, wx, wz, root_w = self._weighted_data()
        nobs, k = wx.shape
        if nobs - k - int(extra_df) <= 0:
            raise ValueError("the small-sample covariance needs more observations than regressors")
        scale = float(nobs) / float(nobs - k - int(extra_df)) if debiased else 1.0
        if method_value == "qr":
            q_z, r_z = np.linalg.qr(wz, mode="reduced")
            diag_z = np.abs(np.diag(r_z))
            if diag_z.size == 0 or np.min(diag_z) <= 1e-12 * max(1.0, np.max(diag_z)):
                raise ValueError("instrument matrix is rank deficient for method='qr'")
            qx = q_z.T @ wx
            qy = q_z.T @ wy
            q_a, r_a = np.linalg.qr(qx, mode="reduced")
            diag_a = np.abs(np.diag(r_a))
            if diag_a.size == 0 or np.min(diag_a) <= 1e-12 * max(1.0, np.max(diag_a)):
                raise ValueError("regressor matrix is rank deficient for method='qr'")
            beta = np.linalg.solve(r_a, q_a.T @ qy)
            xhat = q_z @ qx
            v = (xhat.T @ xhat) / float(nobs)
        else:
            pinvz = pinv(wz)
            # Keep the arithmetic order of linearmodels.iv.model._kclass_pinv.
            xpz = wx.T @ wz
            pinvz_x = pinvz @ wx
            xpz_pinvz_x = xpz @ pinvz_x
            p1 = xpz_pinvz_x
            p2 = xpz @ (pinvz @ wy)
            beta = np.linalg.inv(p1) @ p2
            xhat = wz @ pinvz_x
            v = xpz_pinvz_x / float(nobs)
        eps = wy - wx @ beta
        vinv = np.linalg.inv(v)
        if cov_name == "unadjusted":
            s2 = float(eps @ eps) / float(nobs)
            s = scale * s2 * v
            cov = vinv @ s @ vinv / float(nobs)
            cluster_counts = None
        elif cov_name == "robust":
            xhat_e = xhat * eps[:, None]
            s = (xhat_e.T @ xhat_e) / float(nobs)
            s = scale * s
            cov = vinv @ s @ vinv / float(nobs)
            cluster_counts = None
        else:
            if clusters is None:
                raise ValueError("clusters are required when cov_type='clustered'")
            encoded = combine_groups(clusters, nobs)
            xhat_e = xhat * eps[:, None]
            s, cluster_counts = _iv_cluster_score_covariance(
                xhat_e, encoded, bool(debiased), scale
            )
            cov = vinv @ s @ vinv / float(nobs)
        cov = symmetrize(cov)
        fitted = self._x @ beta
        residuals = self._y - fitted
        wresid = residuals * root_w
        resid_ss = float(wresid @ wresid)
        if self.has_constant:
            mean_w = float(np.sum(self._weights * self._y) / np.sum(self._weights))
            total_ss = float(np.sum(self._weights * (self._y - mean_w) ** 2))
        else:
            total_ss = float(np.sum(self._weights * self._y * self._y))
        if abs(total_ss) > 0.0:
            rsquared = 1.0 - resid_ss / total_ss
        else:
            rsquared = float("nan")
        df_model = int(k)
        df_resid = int(nobs - k)
        if df_resid > 0 and np.isfinite(rsquared):
            constant_flag = 1 if self.has_constant else 0
            rsquared_adj = 1.0 - (
                float(nobs - constant_flag) / float(df_resid)
            ) * (1.0 - rsquared)
        else:
            rsquared_adj = float("nan")
        # Model Wald test on all coefficients except the intercept, matching the
        # usual robust model F/chi2 summary.
        f_stat, f_pval = self._model_f_test(beta, cov, debiased)
        if use_t is None:
            use_t_value = bool(debiased)
        else:
            use_t_value = bool(use_t)
        df_inference = df_resid if use_t_value else df_resid
        result = IVResult(
            iv_model=self,
            params=beta,
            cov=cov,
            names=self._names,
            nobs=nobs,
            df_resid=df_resid,
            df_inference=df_inference,
            df_model=df_model,
            rank=self._rank,
            residuals=residuals,
            fitted=fitted,
            depname=dependent_name(self.dependent_input, "y"),
            cov_type=cov_name,
            use_t=use_t_value,
            rsquared=rsquared,
            rsquared_adj=rsquared_adj,
            f_statistic=f_stat,
            f_pvalue=f_pval,
            method="iv2sls",
            model=self,
            design_info=self.design_info,
            diagnostics={"cluster_counts": cluster_counts, "extra_df": int(extra_df)},
            weights=self._weights,
            extra={
                "debiased": bool(debiased),
                "scale": scale,
                "wresids": wresid,
                "resid_ss": resid_ss,
                "total_ss": total_ss,
                "s2": resid_ss / float(nobs) * scale,
                "cluster_counts": cluster_counts,
                "kappa": 1.0,
                "fit_method": method_value,
                "endog_names": list(self.endog_names),
                "exog_names": list(self.exog_names),
                "instrument_names": list(self.instrument_names),
            },
        )
        result.cov_config = {
            "debiased": bool(debiased),
            "clusters": clusters,
            "extra_df": int(extra_df),
        }
        result.fit_method = method_value
        self._last_result = result
        return result

    def _model_f_test(self, beta, cov, debiased):
        # Test all parameters except one explicit constant column when present.
        keep = list(range(beta.shape[0]))
        if len(self.exog_names) > 0 and self.constant_present:
            for index, name in enumerate(self._names):
                column = self._x[:, index]
                if np.ptp(column) == 0.0:
                    keep.remove(index)
                    break
        if not keep:
            return None, None
        b = beta[keep]
        v = cov[np.ix_(keep, keep)]
        if not is_positive_definite(v):
            return None, None
        stat = float(b @ np.linalg.inv(v) @ b)
        q = len(keep)
        if debiased:
            stat /= float(q)
            pval = float(f_sf(stat, q, self.nobs - self._x.shape[1]))
        else:
            pval = float(chi2_pvalue(stat, q))
        return stat, pval

    def _auxiliary_ols_cov_type(self, cov_name, debiased):
        if cov_name == "robust":
            return "HC1" if debiased else "HC0"
        if cov_name == "clustered":
            return "cluster"
        return "nonrobust"

    def _auxiliary_ols(self, y, exog, result, cov_type=None):
        from .ols import WLS
        cov_name = result.cov_type
        use_corr = bool(result.extra.get("debiased", False))
        effective_cov = self._auxiliary_ols_cov_type(cov_name, use_corr)
        groups = None
        if cov_name == "clustered":
            groups = result.cov_config.get("clusters") if hasattr(result, "cov_config") else None
        fit = WLS(
            y, exog, weights=self._weights, add_constant=False, missing="raise"
        ).fit(
            cov_type=effective_cov, groups=groups,
            use_correction=use_corr, use_t=False,
        )
        if cov_name == "unadjusted" and not use_corr:
            # linearmodels unadjusted debiased=False scales by n, not n-k.
            n, k = exog.shape
            if n > k:
                fit.cov = fit.cov * (float(n - k) / float(n))
                with np.errstate(invalid="ignore"):
                    fit.std_errors = np.sqrt(np.diag(fit.cov))
                with np.errstate(divide="ignore", invalid="ignore"):
                    fit.tstats = np.where(fit.std_errors > 0,
                                          fit.params / fit.std_errors, np.nan)
                fit.pvalues = np.array([
                    float(math.erfc(abs(v) / math.sqrt(2.0)))
                    for v in fit.tstats
                ])
        return fit

    def first_stage(self, result):
        from .ols import OLS, WLS
        cov_name = result.cov_type
        debiased = bool(result.extra.get("debiased", False))
        z_all = np.hstack([self._exog, self._instruments])
        z_names = list(self.exog_names) + list(self.instrument_names)
        instrument_count = self._instruments.shape[1]
        root_w = np.sqrt(self._weights)
        exog_w = self._exog * root_w[:, None]
        instr_w = self._instruments * root_w[:, None]
        endog_w = self._endog * root_w[:, None]
        if exog_w.shape[1] > 0:
            ez = instr_w - exog_w @ (pinv(exog_w) @ instr_w)
        else:
            ez = instr_w.copy()
        clusters_arg = (result.cov_config.get("clusters")
                        if cov_name == "clustered" else None)
        effective_cov = self._auxiliary_ols_cov_type(cov_name, debiased)
        diagnostics = []
        individual = {}
        for j, name in enumerate(self.endog_names):
            yj = self._endog[:, j:j + 1]
            yj_w = endog_w[:, j:j + 1]
            if exog_w.shape[1] > 0:
                ey = yj_w - exog_w @ (pinv(exog_w) @ yj_w)
            else:
                ey = yj_w.copy()
            # The linearmodels individual first stage is weighted least squares
            # of the endogenous regressor on exog and the excluded instruments.
            full = WLS(
                yj, z_all, weights=self._weights, add_constant=False,
                missing="raise", columns=z_names,
            ).fit(
                cov_type=effective_cov,
                groups=clusters_arg,
                use_correction=debiased,
                use_t=debiased,
            )
            if cov_name == "unadjusted" and not debiased:
                n, kk = z_all.shape
                factor = float(n - kk) / float(n)
                full.cov = full.cov * factor
                with np.errstate(invalid="ignore"):
                    full.std_errors = np.sqrt(np.diag(full.cov))
                with np.errstate(divide="ignore", invalid="ignore"):
                    full.tstats = np.where(full.std_errors > 0,
                                           full.params / full.std_errors, np.nan)
                full.pvalues = np.full(full.tstats.shape, np.nan)
                full.use_t = False
            # Partial R-squared uses already whitened residualized arrays.
            partial = OLS(ey, ez, add_constant=False, missing="raise").fit(
                cov_type="nonrobust", use_t=False,
            )
            params = full.params[-instrument_count:]
            sub_cov = full.cov[-instrument_count:, -instrument_count:]
            if is_positive_definite(sub_cov):
                wald = float(params @ np.linalg.inv(sub_cov) @ params)
                if cov_name == "unadjusted":
                    df_resid_full = full.df_resid
                    stat_f = wald / float(instrument_count)
                    pval = float(f_sf(stat_f, instrument_count, df_resid_full))
                    f_stat = stat_f
                    f_dist = "F(%d,%d)" % (instrument_count, df_resid_full)
                else:
                    f_stat = wald
                    pval = float(chi2_pvalue(wald, instrument_count))
                    f_dist = "chi2(%d)" % instrument_count
            else:
                f_stat = float("nan")
                pval = float("nan")
                f_dist = "invalid"
            # Shea partial R-squared uses unadjusted covariances on the weighted
            # design, matching the linearmodels implementation.
            full_reg = self._x
            rols = WLS(
                self._y, full_reg, weights=self._weights,
                add_constant=False, missing="raise",
            ).fit(cov_type="nonrobust", use_t=False)
            n_all, k_all = full_reg.shape
            factor = float(n_all - k_all) / float(n_all) if n_all > k_all else 1.0
            cov_u = self._unadjusted_cov_from_arrays(result.params)
            with np.errstate(invalid="ignore"):
                se_ols = np.sqrt(np.diag(rols.cov) * factor)
                se_iv = np.sqrt(np.diag(cov_u))
            endog_pos = j + self._exog.shape[1]
            if (1.0 - rols.rsquared) > 0 and se_iv[endog_pos] > 0:
                shea = (se_ols[endog_pos] / se_iv[endog_pos]) ** 2
                shea *= (1.0 - result.rsquared) / (1.0 - rols.rsquared)
            else:
                shea = float("nan")
            item = FirstStageDiagnostic(
                name=name,
                rsquared=float(full.rsquared),
                partial_rsquared=float(partial.rsquared),
                shea_rsquared=float(shea),
                f_stat=float(f_stat),
                f_pvalue=float(pval),
                f_dist=f_dist,
            )
            diagnostics.append(item)
            individual[name] = full
        return FirstStageResults(self.endog_names, diagnostics, individual)

    def _wx_unweighted_resid(self, beta):
        return self._y - self._x @ beta

    def _unadjusted_cov_from_arrays(self, beta):
        root_w = np.sqrt(self._weights)
        wy = self._y * root_w
        wx = self._x * root_w[:, None]
        wz = self._z * root_w[:, None]
        n = wx.shape[0]
        pinvz = pinv(wz)
        xpz = wx.T @ wz
        pinvz_x = pinvz @ wx
        xpz_pinvz_x = xpz @ pinvz_x
        eps = wy - wx @ beta
        v = xpz_pinvz_x / float(n)
        vinv = np.linalg.inv(v)
        s = (float(eps @ eps) / float(n)) * v
        cov = vinv @ s @ vinv / float(n)
        return symmetrize(cov)

    def anderson_rubin_test(self, result, value=None):
        endog_count = self._endog.shape[1]
        if value is None:
            val = np.zeros(endog_count, dtype=np.float64)
        else:
            val = np.asarray(value, dtype=np.float64).reshape(-1)
            if val.shape[0] != endog_count:
                raise ValueError("value must contain one coefficient per endogenous regressor")
            if not np.all(np.isfinite(val)):
                raise ValueError("value must be finite")
        y0 = self._y - self._endog @ val
        exog_aug = np.hstack([self._exog, self._instruments])
        cov_name = result.cov_type
        debiased = bool(result.extra.get("debiased", False))
        aux = self._auxiliary_ols(y0, exog_aug, result)
        k_instr = self._instruments.shape[1]
        b = aux.params[-k_instr:]
        v = aux.cov[-k_instr:, -k_instr:]
        if not is_positive_definite(v):
            return TestStatistic(float("nan"), k_instr, pvalue=float("nan"),
                                 name="Anderson-Rubin Wald test",
                                 dist="chi2" if not debiased else "F")
        stat = float(b @ np.linalg.inv(v) @ b)
        if debiased:
            stat /= float(k_instr)
            return TestStatistic(
                stat, k_instr, df_denom=self.nobs - exog_aug.shape[1],
                name="Anderson-Rubin Wald test", dist="F",
            )
        return TestStatistic(
            stat, k_instr, name="Anderson-Rubin Wald test", dist="chi2",
        )

    def predict(self, params=None, *, exog=None, endog=None):
        """Predict fitted values for new exogenous and endogenous regressors.

        Parameters may be supplied explicitly in the linearmodels order
        ``[exog, endog]``; when omitted, the coefficients of the most recent
        fit are used. Omitting both regressor blocks predicts on the
        estimation sample.
        """
        if params is None:
            if self._last_result is None:
                raise ValueError(
                    "params is required before the model has been fitted"
                )
            values = self._last_result.params
        else:
            values = np.asarray(params, dtype=np.float64).reshape(-1)
        if exog is None and endog is None:
            blocks = [
                column for column in (self._exog, self._endog)
                if column.shape[1] > 0
            ]
            matrix = np.hstack(blocks) if blocks else np.empty((self.nobs, 0))
        else:
            pieces = []
            rows = None
            for name, block, width in (
                ("exog", exog, self._exog.shape[1]),
                ("endog", endog, self._endog.shape[1]),
            ):
                if block is None:
                    if width == 0:
                        continue
                    rows_name = name
                    raise ValueError("%s is required" % rows_name)
                arr = np.asarray(block, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                if arr.ndim != 2:
                    raise ValueError("%s must be two-dimensional" % name)
                if rows is None:
                    rows = arr.shape[0]
                elif arr.shape[0] != rows:
                    raise ValueError("exog and endog must have the same number of rows")
                pieces.append(arr)
            if not pieces:
                matrix = np.empty((0, 0), dtype=np.float64)
            else:
                matrix = np.hstack(pieces)
        if matrix.shape[1] != values.shape[0]:
            raise ValueError(
                "regressors must have %d columns in [exog, endog] order"
                % values.shape[0]
            )
        return matrix @ values