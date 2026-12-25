"""Native OLS and WLS estimators with classical, HC and cluster covariance."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d, names_for, normalize_weights
from ._design import (
    DesignInfo,
    combine_groups,
    constant_column_indices,
    prepare_xy,
)
from ._distributions import f_pvalue, f_sf
from ._linalg import (
    group_sorted_sums,
    matrix_rank,
    pinv,
    pinv_bread,
    symmetrize,
)
from ._result import EmpiricalResult


_COV_CLASSICAL = ("nonrobust", "unadjusted", "homoskedastic", "homo", "classical")
_COV_CLUSTER = ("cluster", "clustered", "one_way", "oneway")


def _normalize_cov_type(cov_type):
    value = str(cov_type).strip().lower().replace("-", "_")
    if value in _COV_CLASSICAL:
        return "nonrobust"
    if value in ("hc0", "hc1", "hc2", "hc3"):
        return value.upper()
    if value in ("robust", "white"):
        return "HC1" if value == "robust" else "HC0"
    if value in _COV_CLUSTER:
        return "cluster"
    raise ValueError(
        "unsupported cov_type %r; use nonrobust, HC0, HC1, HC2, HC3 or cluster"
        % cov_type
    )


def _cluster_union_ids(encoded):
    """Compact ids for the intersection of two cluster variables."""
    raw = np.ascontiguousarray(encoded)
    _, inverse = np.unique(raw, axis=0, return_inverse=True)
    return inverse.astype(np.int64).reshape(-1)


def _group_counts(group_ids):
    return int(np.unique(group_ids).size)


def _cluster_cov_component(bread, scores, groups, ncols, use_correction):
    n_groups = _group_counts(groups)
    if n_groups < 2:
        raise ValueError(
            "a clustered covariance requires at least two clusters, but groups has one"
        )
    nobs = scores.shape[0]
    sums = group_sorted_sums(scores, groups)
    meat = sums.T @ sums
    if use_correction:
        factor = (float(n_groups) / float(n_groups - 1)) * (
            float(nobs - 1) / float(nobs - ncols)
        )
        meat = meat * factor
    return bread @ meat @ bread, n_groups


def classical_covariance(y, x, beta, *, weights=None, extra_df=0):
    """Classical covariance matching statsmodels OLS and WLS."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64).reshape(-1)
    n, ncols = x_arr.shape
    rank = matrix_rank(x_arr)
    df_resid = n - rank - int(extra_df)
    if df_resid <= 0:
        return np.full((ncols, ncols), np.nan)
    residuals = y_arr - x_arr @ beta_arr
    if weights is None:
        xw = x_arr
        yw = y_arr
        rw = residuals
    else:
        w = np.asarray(weights, dtype=np.float64)
        root_w = np.sqrt(w)
        xw = x_arr * root_w[:, None]
        yw = y_arr * root_w
        rw = residuals * root_w
    px = pinv(xw)
    bread = px @ px.T
    ssr = float(rw @ rw)
    scale = ssr / float(df_resid)
    return symmetrize(scale * bread)


class OLS(object):
    """Ordinary least squares with classical, heteroskedastic and cluster covariance.

    Parameters mirror a numeric design matrix. ``add_constant=False`` by default
    so the caller controls the intercept exactly as in statsmodels and
    linearmodels; pass ``add_constant=True`` to prepend a constant.
    """

    def __init__(self, dependent, exog, *, add_constant=False, missing="drop",
                 columns=None):
        self.dependent_input = dependent
        self.exog_input = exog
        self.add_constant = bool(add_constant)
        self.missing = str(missing)
        self.columns = None if columns is None else [str(c) for c in columns]
        y, x, _, info = prepare_xy(
            dependent, exog, add_constant=self.add_constant,
            missing=self.missing, columns=self.columns,
        )
        self._y = y
        self._x = x
        self._weights = None
        self.design_info = info

    @property
    def nobs(self):
        return self._y.shape[0]

    @property
    def ncols(self):
        return self._x.shape[1]

    @property
    def rank(self):
        return matrix_rank(self._x)

    def _fit_weights(self):
        return None, self._x, self._y

    def fit(self, cov_type="nonrobust", *, groups=None, use_correction=True,
            use_t=None, df_correction=True, extra_df=0):
        cov_name = _normalize_cov_type(cov_type)
        weight_input = getattr(self, "_fit_weight_input", None)
        if weight_input is None:
            y, x, weights, info = self._y, self._x, None, self.design_info
        else:
            raw_weights = as_float_1d(weight_input, "weights")
            if (
                raw_weights.shape[0] == self.design_info.n_original
                and np.all(np.isfinite(raw_weights))
                and np.all(raw_weights > 0.0)
            ):
                if self.design_info.dropped_rows:
                    keep_mask = np.ones(self.design_info.n_original, dtype=bool)
                    keep_mask[self.design_info.dropped_rows] = False
                    raw_weights = raw_weights[keep_mask]
                weights = normalize_weights(raw_weights, raw_weights.shape[0])
                y, x, info = self._y, self._x, self.design_info
            else:
                y, x, weights, info = prepare_xy(
                    self.dependent_input, self.exog_input,
                    add_constant=self.add_constant, missing=self.missing,
                    weights=weight_input, columns=self.columns,
                )
        weights, xw, yw = self._fit_weights_for(y, x, weights)
        nobs, ncols = xw.shape
        u, singular, vt = np.linalg.svd(xw, full_matrices=False)
        if singular.size == 0 or singular[0] == 0.0:
            rank = 0
            px = np.zeros((ncols, nobs), dtype=np.float64)
        else:
            rank_tol = max(xw.shape) * float(np.finfo(np.float64).eps) * singular[0]
            rank = int(np.sum(singular > rank_tol))
            keep = singular > 1e-15 * singular[0]
            px = (vt[keep].T / singular[keep]) @ u[:, keep].T
        info.rank = rank
        df_resid = nobs - rank
        df_resid_cov = df_resid - int(extra_df)
        if df_resid_cov <= 0:
            raise ValueError("covariance degrees of freedom must be positive")
        beta = px @ yw
        fitted = x @ beta
        residuals = y - fitted
        if weights is None:
            wresid = y - x @ beta
        else:
            root_w = np.sqrt(weights)
            wresid = (y - x @ beta) * root_w
        bread = px @ px.T
        ssr_w = float(wresid @ wresid)
        scale = ssr_w / float(df_resid_cov)

        cluster_groups = None
        df_inference = df_resid_cov
        if cov_name == "nonrobust":
            cov = symmetrize(scale * bread)
            reported_cov = "nonrobust"
        elif cov_name in ("HC0", "HC1", "HC2", "HC3"):
            h = np.sum((xw @ bread) * xw, axis=1)
            if cov_name == "HC0":
                het_scale = wresid ** 2
            elif cov_name == "HC1":
                het_scale = (float(nobs) / float(df_resid)) * (wresid ** 2)
            elif cov_name == "HC2":
                if np.any(1.0 - h <= 0):
                    raise ValueError("HC2 leverage must be strictly below one")
                het_scale = wresid ** 2 / (1.0 - h)
            else:
                if np.any(1.0 - h <= 0):
                    raise ValueError("HC3 leverage must be strictly below one")
                het_scale = (wresid / (1.0 - h)) ** 2
            cov = pinv_bread_cov(px, het_scale)
            cov = symmetrize(cov)
            reported_cov = cov_name
        elif cov_name == "cluster":
            if groups is None:
                raise ValueError("groups are required when cov_type='cluster'")
            encoded = combine_groups(groups, nobs)
            scores = xw * wresid[:, None]
            if encoded.shape[1] == 1:
                cov, n_groups = _cluster_cov_component(
                    bread, scores, encoded[:, 0], ncols, bool(use_correction)
                )
                cluster_groups = [int(n_groups)]
            else:
                cov0, n0 = _cluster_cov_component(
                    bread, scores, encoded[:, 0], ncols, bool(use_correction)
                )
                cov1, n1 = _cluster_cov_component(
                    bread, scores, encoded[:, 1], ncols, bool(use_correction)
                )
                union_ids = _cluster_union_ids(encoded)
                cov01, n01 = _cluster_cov_component(
                    bread, scores, union_ids, ncols, bool(use_correction)
                )
                cov = cov0 + cov1 - cov01
                cluster_groups = [int(n0), int(n1), int(n01)]
            cov = symmetrize(cov)
            reported_cov = "cluster"
            if df_correction and cluster_groups:
                df_inference = max(0, min(cluster_groups[:2]) - 1)
        else:
            raise AssertionError("unreachable covariance type")

        if use_t is None:
            use_t_value = cov_name == "nonrobust"
        else:
            use_t_value = bool(use_t)
        if cov_name == "cluster" and use_t_value and not df_correction:
            df_inference = df_resid_cov

        # Goodness of fit follows statsmodels: weighted quantities for WLS and
        # centered TSS when a constant is present.
        if weights is None:
            weighted_y = y
            weighted_fitted = fitted
            tss = float(np.sum((y - y.mean()) ** 2)) if info.constant_present else float(y @ y)
        else:
            mean_w = float(np.sum(weights * y) / np.sum(weights))
            tss = (
                float(np.sum(weights * (y - mean_w) ** 2))
                if info.constant_present else float(np.sum(weights * y * y))
            )
            weighted_y = y
            weighted_fitted = fitted
        ssr = ssr_w
        if tss > 0.0:
            rsquared = 1.0 - ssr / tss
        else:
            rsquared = float("nan")
        df_model = rank - (1 if info.constant_present else 0)
        if df_resid > 0 and df_model >= 0 and np.isfinite(rsquared):
            rsquared_adj = 1.0 - (
                float(nobs - (1 if info.constant_present else 0)) / float(df_resid)
            ) * (1.0 - rsquared)
        else:
            rsquared_adj = float("nan")
        if df_model > 0 and df_resid > 0 and 1.0 - rsquared > 0.0:
            f_stat = (rsquared / float(df_model)) / ((1.0 - rsquared) / float(df_resid))
            f_pval = float(f_sf(f_stat, df_model, df_resid))
        else:
            f_stat = None
            f_pval = None

        diagnostics = {
            "ssr": ssr,
            "tss": tss,
            "scale": scale,
            "df_resid_cov": df_resid_cov,
            "cluster_counts": cluster_groups,
            "extra_df": int(extra_df),
            "constant_present": bool(info.constant_present),
            "df_correction": bool(df_correction),
        }
        return EmpiricalResult(
            params=beta,
            cov=cov,
            names=info.names,
            nobs=nobs,
            df_resid=df_resid,
            df_inference=df_inference,
            df_model=df_model,
            rank=rank,
            residuals=residuals,
            fitted=fitted,
            depname=info_depname(self, self.dependent_input),
            cov_type=reported_cov,
            use_t=use_t_value,
            rsquared=rsquared,
            rsquared_adj=rsquared_adj,
            f_statistic=f_stat,
            f_pvalue=f_pval,
            method="wls" if weights is not None else "ols",
            model=self,
            design_info=info,
            diagnostics=diagnostics,
            weights=weights,
            extra={
                "ssr": ssr,
                "tss": tss,
                "scale": scale,
                "df_resid_cov": df_resid_cov,
                "cluster_counts": cluster_groups,
            },
        )

    def _fit_weights_for(self, y, x, weights):
        return weights, x, y

    def predict(self, exog, params):
        from ._design import add_constant_for_prediction
        matrix = add_constant_for_prediction(exog, self.design_info)
        return matrix @ np.asarray(params, dtype=np.float64)


def info_depname(model, dependent_input):
    from ._compat import dependent_name
    return dependent_name(dependent_input, "y")


def pinv_bread_cov(px, het_scale):
    return px @ (het_scale[:, None] * px.T)


class WLS(OLS):
    """Weighted least squares with weights proportional to inverse variance."""

    def __init__(self, dependent, exog, weights=None, *, add_constant=False,
                 missing="drop", columns=None):
        self._fit_weight_input = weights
        super(WLS, self).__init__(
            dependent, exog, add_constant=add_constant, missing=missing,
            columns=columns,
        )

    def _fit_weights_for(self, y, x, weights):
        if weights is None:
            raise ValueError("WLS requires weights")
        root_w = np.sqrt(weights)
        return weights, x * root_w[:, None], y * root_w


def ols(dependent, exog, *, cov_type="nonrobust", add_constant=False,
        missing="drop", columns=None, groups=None, use_correction=True,
        use_t=None):
    """Convenience wrapper returning a fitted OLS result."""
    return OLS(
        dependent, exog, add_constant=add_constant, missing=missing,
        columns=columns,
    ).fit(cov_type=cov_type, groups=groups, use_correction=use_correction,
          use_t=use_t)


def wls(dependent, exog, weights, *, cov_type="nonrobust",
        add_constant=False, missing="drop", columns=None, groups=None,
        use_correction=True, use_t=None):
    """Convenience wrapper returning a fitted WLS result."""
    return WLS(
        dependent, exog, weights=weights, add_constant=add_constant,
        missing=missing, columns=columns,
    ).fit(cov_type=cov_type, groups=groups, use_correction=use_correction,
          use_t=use_t)