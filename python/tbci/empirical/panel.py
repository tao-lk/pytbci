"""Panel fixed-effects estimation compatible with linearmodels PanelOLS.

The implementation covers unweighted one-way and two-way fixed-effects models
with unadjusted, heteroskedastic, one- or two-way clustered, Driscoll-Kraay
and entity autocorrelation-robust covariance. Degrees-of-freedom and
small-sample corrections follow linearmodels 7.1.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from ._compat import as_float_1d, as_float_2d, names_for, to_numpy
from ._design import combine_groups, has_constant_span
from ._distributions import f_sf, t_two_sided_pvalue
from ._linalg import matrix_rank, pinv, symmetrize
from ._result import EmpiricalResult, TestStatistic


def _labels_1d(value, name):
    arr = np.asarray(to_numpy(value))
    if arr.ndim != 1:
        raise ValueError("%s must be one-dimensional" % name)
    if arr.dtype.kind in "fc":
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            raise ValueError("%s cannot contain missing values" % name)
    elif arr.dtype.kind == "O":
        for item in arr:
            if item is None:
                raise ValueError("%s cannot contain missing values" % name)
            if isinstance(item, float) and (np.isnan(item) or np.isinf(item)):
                raise ValueError("%s cannot contain missing values" % name)
    return arr


def _encode_labels(arr):
    _, inverse = np.unique(arr, return_inverse=True)
    return inverse.astype(np.int64).reshape(-1)


def _group_means(values, codes, n_groups):
    arr = np.asarray(values, dtype=np.float64)
    flat = arr.reshape(arr.shape[0], -1)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    out = np.empty_like(flat)
    for j in range(flat.shape[1]):
        sums = np.bincount(codes, weights=flat[:, j], minlength=n_groups)
        out[:, j] = (sums / counts)[codes]
    return out.reshape(arr.shape)


def _demean_one(values, codes, n_groups):
    return np.asarray(values, dtype=np.float64) - _group_means(values, codes, n_groups)


def _dummies(codes, n_groups, drop_first):
    start = 1 if drop_first else 0
    nobs = codes.shape[0]
    if n_groups <= start:
        return np.empty((nobs, 0), dtype=np.float64)
    out = np.zeros((nobs, n_groups - start), dtype=np.float64)
    for j, group in enumerate(range(start, n_groups)):
        out[:, j] = (codes == group).astype(np.float64)
    return out


def _demean_both(values, entity_codes, n_entity, time_codes, n_time):
    """Frisch-Waugh-Lovell two-way demeaning used by linearmodels."""
    if n_entity > n_time:
        group_codes, n_group = entity_codes, n_entity
        other_codes, n_other = time_codes, n_time
    else:
        group_codes, n_group = time_codes, n_time
        other_codes, n_other = entity_codes, n_entity
    eased = _demean_one(values, group_codes, n_group)
    dummies = _dummies(other_codes, n_other, drop_first=True)
    if dummies.shape[1] == 0:
        return eased
    d_demeaned = _demean_one(dummies, group_codes, n_group)
    coef = np.linalg.lstsq(d_demeaned, eased, rcond=None)[0]
    return eased - d_demeaned @ coef


def _normalize_cov_type(cov_type):
    value = str(cov_type).strip().lower().replace("-", "_")
    if value in ("unadjusted", "conventional", "homoskedastic", "homo", "nonrobust", "classical"):
        return "unadjusted"
    if value in ("robust", "heteroskedastic", "white"):
        return "robust"
    if value in ("clustered", "cluster", "one_way", "oneway"):
        return "clustered"
    if value in ("kernel", "driscoll_kraay", "dk"):
        return "kernel"
    if value in ("ac", "autocorrelated"):
        return "ac"
    raise ValueError("unsupported cov_type %r" % cov_type)


def _select_bandwidth(bandwidth, nperiods):
    if bandwidth is None:
        value = float(np.floor(4.0 * (nperiods / 100.0) ** (2.0 / 9.0)))
    else:
        if isinstance(bandwidth, bool):
            raise TypeError("bandwidth must be a non-negative number")
        value = float(bandwidth)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("bandwidth must be a non-negative finite number")
    if value >= nperiods:
        raise ValueError(
            "bandwidth %.6g must be below the number of time periods %d"
            % (value, nperiods)
        )
    return value


def _kernel_weights(name, bandwidth, nlags):
    key = str(name or "newey-west").strip().lower().replace("_", "-")
    if key in ("bartlett", "newey-west"):
        return 1.0 - np.arange(int(bandwidth) + 1, dtype=np.float64) / (
            float(int(bandwidth)) + 1.0
        )
    if key in ("parzen", "gallant"):
        z = np.arange(int(bandwidth) + 1, dtype=np.float64) / (
            float(int(bandwidth)) + 1.0
        )
        weights = 1.0 - 6.0 * z ** 2 + 6.0 * z ** 3
        upper = z > 0.5
        weights[upper] = 2.0 * (1.0 - z[upper]) ** 3
        return weights
    if key in ("qs", "quadratic-spectral", "andrews"):
        if bandwidth == 0:
            weights = np.zeros(nlags + 1, dtype=np.float64)
            weights[0] = 0.0
            return weights
        z = np.arange(nlags + 1, dtype=np.float64) / float(bandwidth)
        weights = 6.0 * math.pi * z / 5.0
        weights[0] = 1.0
        if nlags >= 1:
            denom = weights[1:] ** 2
            weights[1:] = 3.0 / denom * (
                np.sin(weights[1:]) / weights[1:] - np.cos(weights[1:])
            )
        return weights
    raise ValueError("unsupported kernel %r" % name)


def _cov_kernel(scores, weights):
    n = scores.shape[0]
    k = len(weights)
    if k > n:
        raise ValueError(
            "kernel weights length %d exceeds the %d available lags" % (k, n)
        )
    result = scores.T @ scores
    for lag in range(1, k):
        product = scores[lag:].T @ scores[:-lag]
        result = result + weights[lag] * (product + product.T)
    return result / float(n)


def _cluster_union_ids(encoded):
    _, inverse = np.unique(np.ascontiguousarray(encoded), axis=0, return_inverse=True)
    return inverse.astype(np.int64).reshape(-1)


def _cluster_meat(scores, groups):
    """Return sum_g (sum_i x_i e_i)(sum_i x_i e_i)' / n for one cluster column."""
    sort_order = np.argsort(groups, kind="mergesort")
    sorted_groups = groups[sort_order]
    starts = np.flatnonzero(
        np.concatenate([[True], sorted_groups[1:] != sorted_groups[:-1]])
    )
    n_groups = int(starts.shape[0])
    if n_groups < 2:
        raise ValueError("a clustered covariance requires at least two clusters")
    sums = np.add.reduceat(scores[sort_order], starts, axis=0)
    return (sums.T @ sums) / float(scores.shape[0]), n_groups


def _group_debias_factor(groups):
    n_groups = int(np.unique(groups).size)
    n = float(groups.shape[0])
    return (float(n_groups) / float(n_groups - 1)) * ((n - 1.0) / n)


def _nested_in_clusters(effect_codes, cluster_encoded):
    e_count = int(np.unique(effect_codes).size)
    for j in range(cluster_encoded.shape[1]):
        cluster = cluster_encoded[:, j]
        combined = effect_codes.astype(np.int64) * (int(cluster.max()) + 1) + cluster
        if int(np.unique(combined).size) != e_count:
            return False
    return True


class PanelResult(EmpiricalResult):
    """Result container for panel fixed-effects estimates."""

    def __init__(self, *, entity_effects=False, time_effects=False, nobs_entity=None,
                 nobs_time=None, f_pooled=None, r2_inclusive=None,
                 effects=None, sigma2_eps=None, sigma2_effects=None, rho=None, **kwargs):
        super(PanelResult, self).__init__(**kwargs)
        self.entity_effects = bool(entity_effects)
        self.time_effects = bool(time_effects)
        self.nobs_entity = nobs_entity
        self.nobs_time = nobs_time
        self.f_pooled = f_pooled
        self.rsquared_inclusive = r2_inclusive
        self.r2_inclusive = r2_inclusive
        self.effects = effects
        self.sigma2_eps = sigma2_eps
        self.sigma2_effects = sigma2_effects
        self.rho = rho

    @property
    def f_pooled_statistic(self):
        return None if self.f_pooled is None else float(self.f_pooled.stat)

    @property
    def f_pooled_pvalue(self):
        return None if self.f_pooled is None else float(self.f_pooled.pvalue)


class PanelOLS(object):
    """Unweighted panel fixed-effects estimator.

    Parameters follow a numeric interface: ``dependent`` and ``exog`` are row
    aligned arrays, while ``entity`` and ``time`` give the panel labels for
    each row. At least one effect must be enabled.
    """

    def __init__(self, dependent, exog, entity, time, *, entity_effects=True,
                 time_effects=False, add_constant=False, missing="drop",
                 columns=None, drop_absorbed=False):
        self.dependent_input = dependent
        self.exog_input = exog
        self.entity_input = entity
        self.time_input = time
        self.entity_effects = bool(entity_effects)
        self.time_effects = bool(time_effects)
        self.add_constant = bool(add_constant)
        self.missing = str(missing)
        self.columns = None if columns is None else [str(c) for c in columns]
        self.drop_absorbed = bool(drop_absorbed)

        y = as_float_1d(dependent, "dependent")
        x = as_float_2d(exog, "exog")
        ent = _labels_1d(entity, "entity")
        tim = _labels_1d(time, "time")
        if not (y.shape[0] == x.shape[0] == ent.shape[0] == tim.shape[0]):
            raise ValueError("dependent, exog, entity and time must have the same length")
        if not (self.entity_effects or self.time_effects):
            raise ValueError("at least one of entity_effects or time_effects must be True")
        if self.columns is not None and len(self.columns) != x.shape[1]:
            raise ValueError("columns must name every exog column")
        if not self.columns:
            self.columns = names_for(exog, x.shape[1], "x")
        dep_name = "y"

        keep = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        dropped = int(np.size(keep) - np.sum(keep))
        if self.missing == "drop":
            y = y[keep]
            x = x[keep]
            ent = ent[keep]
            tim = tim[keep]
        elif self.missing == "raise":
            if dropped:
                raise ValueError("missing values are not allowed when missing='raise'")
        else:
            raise ValueError("missing must be 'drop' or 'raise'")
        if y.shape[0] == 0:
            raise ValueError("no observations remain after removing missing rows")
        if self.add_constant and not has_constant_span(x):
            x = np.column_stack([np.ones(y.shape[0], dtype=np.float64), x])
            self.columns = ["const"] + list(self.columns)
        if x.shape[1] == 0:
            raise ValueError("exog must contain at least one regressor after constant handling")
        if matrix_rank(x) < x.shape[1]:
            raise ValueError("exog is rank deficient; reduce collinear columns first")

        self._y = y
        self._x = x
        self._entity = ent
        self._time = tim
        self._entity_codes = _encode_labels(ent)
        self._time_codes = _encode_labels(tim)
        self._n_entity = int(np.unique(self._entity_codes).size)
        self._n_time = int(np.unique(self._time_codes).size)
        self._has_constant = has_constant_span(x)
        self._dropped = dropped
        self.depname = dep_name
        self.names = list(self.columns)

    @property
    def nobs(self):
        return self._y.shape[0]

    def _neffects(self):
        drop_first = self._has_constant
        neffects = 0
        if self.entity_effects:
            neffects += self._n_entity - (1 if drop_first else 0)
            drop_first = True
        if self.time_effects:
            neffects += self._n_time - (1 if drop_first else 0)
        return neffects

    def _transform(self):
        y = self._y.copy()
        x = self._x.copy()
        y_gm = float(np.mean(self._y))
        x_gm = np.mean(self._x, axis=0)
        if self.entity_effects and self.time_effects:
            values = np.column_stack([y, x])
            transformed = _demean_both(
                values, self._entity_codes, self._n_entity,
                self._time_codes, self._n_time,
            )
            y = transformed[:, 0]
            x = transformed[:, 1:]
        elif self.entity_effects:
            y = _demean_one(y, self._entity_codes, self._n_entity)
            x = _demean_one(x, self._entity_codes, self._n_entity)
        else:
            y = _demean_one(y, self._time_codes, self._n_time)
            x = _demean_one(x, self._time_codes, self._n_time)
        if self._has_constant:
            y = y + y_gm
            x = x + x_gm
        return y, x

    def fit(self, cov_type="unadjusted", *, debiased=True, auto_df=True,
            count_effects=True, clusters=None, cluster_entity=False,
            cluster_time=False, group_debias=False, kernel=None,
            bandwidth=None):
        cov_name = _normalize_cov_type(cov_type)
        if cov_name not in ("kernel", "ac") and (
                kernel is not None or bandwidth is not None):
            raise ValueError("kernel and bandwidth apply only to kernel or ac covariance")
        if cov_name in ("kernel", "ac"):
            # Validate kernel and bandwidth before any estimation work.
            bw_value = _select_bandwidth(bandwidth, self._n_time)
            _kernel_weights(kernel, bw_value, self.nobs - 1)
        else:
            bw_value = None
        if matrix_rank(self._x) < self._x.shape[1]:
            raise ValueError("exog is rank deficient")
        y_t, x_t = self._transform()
        if matrix_rank(x_t) < x_t.shape[1]:
            raise ValueError(
                "one or more exog columns are absorbed by the fixed effects"
            )
        nobs, k = x_t.shape
        neffects = self._neffects()
        df_model = k + neffects
        df_resid = nobs - df_model
        if df_resid <= 0:
            raise ValueError("the model has no residual degrees of freedom")

        cluster_encoded = None
        if cov_name == "clustered":
            pieces = []
            if clusters is not None:
                raw = combine_groups(clusters, nobs)
                pieces.append(raw)
            if cluster_entity:
                pieces.append(self._entity_codes.reshape(-1, 1))
            if cluster_time:
                pieces.append(self._time_codes.reshape(-1, 1))
            if not pieces:
                raise ValueError(
                    "clustered covariance requires clusters, cluster_entity or cluster_time"
                )
            cluster_encoded = np.column_stack(pieces)
            if cluster_encoded.shape[1] > 2:
                raise ValueError("only one-way or two-way clustering is supported")

        count = bool(count_effects)
        if auto_df and cov_name == "clustered":
            num_effects = int(self.entity_effects) + int(self.time_effects)
            if num_effects == 1 and cluster_encoded is not None:
                effect_codes = (
                    self._entity_codes if self.entity_effects else self._time_codes
                )
                count = not _nested_in_clusters(effect_codes, cluster_encoded.astype(np.int64))
        extra_df = neffects if count else 0
        nobs_eff = nobs - extra_df - (k if debiased else 0)
        if nobs_eff <= 0:
            raise ValueError(
                "the covariance cannot be estimated because residual degrees of freedom are zero"
            )
        scale = float(nobs) / float(nobs_eff)

        beta = np.linalg.lstsq(x_t, y_t, rcond=None)[0]
        eps = y_t - x_t @ beta
        bread = pinv(x_t.T @ x_t)
        if cov_name == "unadjusted":
            s2 = scale * float(eps @ eps) / float(nobs)
            cov = s2 * bread
        elif cov_name == "robust":
            scores = x_t * eps[:, None]
            meat = scale * (scores.T @ scores)
            cov = bread @ meat @ bread
        elif cov_name in ("kernel", "ac"):
            scores = x_t * eps[:, None]
            xpxi = np.linalg.inv(x_t.T @ x_t / float(nobs))
            if cov_name == "kernel":
                order = np.argsort(self._time_codes, kind="stable")
                sorted_codes = self._time_codes[order]
                starts = np.concatenate([
                    np.array([0], dtype=np.int64),
                    np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1,
                ])
                grouped = np.add.reduceat(scores[order], starts, axis=0)
                weights = _kernel_weights(kernel, bw_value, grouped.shape[0] - 1)
                meat = _cov_kernel(grouped, weights) * (
                    float(grouped.shape[0]) / float(nobs)
                )
            else:
                all_weights = _kernel_weights(kernel, bw_value, nobs - 1)
                order = np.lexsort((self._time_codes, self._entity_codes))
                sorted_entities = self._entity_codes[order]
                starts = np.concatenate([
                    np.array([0], dtype=np.int64),
                    np.flatnonzero(sorted_entities[1:] != sorted_entities[:-1]) + 1,
                ])
                ends = np.concatenate([
                    starts[1:], np.array([nobs], dtype=np.int64),
                ])
                ordered_scores = scores[order]
                meat_sum = np.zeros((k, k), dtype=np.float64)
                for start, end in zip(starts, ends):
                    entity_scores = ordered_scores[start:end]
                    weights = all_weights[:entity_scores.shape[0]]
                    entity_meat = _cov_kernel(entity_scores, weights)
                    meat_sum += entity_meat * float(entity_scores.shape[0])
                meat = meat_sum / float(nobs)
            meat = meat * scale
            cov = (xpxi @ meat @ xpxi) / float(nobs)
        else:
            scores = x_t * eps[:, None]
            if cluster_encoded.shape[1] == 1:
                meat0, _ = _cluster_meat(scores, cluster_encoded[:, 0])
                if group_debias:
                    meat0 = meat0 * _group_debias_factor(cluster_encoded[:, 0])
                meat = meat0
            else:
                meat0, _ = _cluster_meat(scores, cluster_encoded[:, 0])
                meat1, _ = _cluster_meat(scores, cluster_encoded[:, 1])
                union_ids = _cluster_union_ids(cluster_encoded)
                meat01, _ = _cluster_meat(scores, union_ids)
                if group_debias:
                    meat0 = meat0 * _group_debias_factor(cluster_encoded[:, 0])
                    meat1 = meat1 * _group_debias_factor(cluster_encoded[:, 1])
                    meat01 = meat01 * _group_debias_factor(union_ids)
                meat = meat0 + meat1 - meat01
            cov = scale * bread @ (meat * float(nobs)) @ bread
            # bread @ meat_full @ bread where meat_full is sum_g s_g s_g'
            # (cov_cluster = meat_full / n and scale is applied by the estimator)
        cov = symmetrize(cov)

        # Within and inclusive R-squared follow linearmodels exactly.
        resid_ss = float(eps @ eps)
        mu = float(np.mean(y_t)) if self._has_constant else 0.0
        total_ss = float(np.sum((y_t - mu) ** 2))
        y_ss = float(self._y @ self._y)
        if total_ss > 0.0:
            r2 = 1.0 - resid_ss / total_ss
            r2_inclusive = 1.0 - resid_ss / float(
                np.sum((self._y - float(np.mean(self._y))) ** 2)
            )
        else:
            r2 = float("nan")
            r2_inclusive = float("nan")
        r2_adj = float("nan")
        if np.isfinite(r2) and df_resid > 0:
            r2_adj = 1.0 - (
                float(nobs - (1 if self._has_constant else 0)) / float(df_resid)
            ) * (1.0 - r2)

        # Pooled F test of the fixed effects.
        f_pooled = None
        wy = self._y.copy()
        wx = self._x.copy()
        df_num = df_model - k
        if not self._has_constant:
            wy = wy - float(np.mean(wy))
            wx = wx - np.mean(wx, axis=0)
            df_num -= 1
        beta_pool = np.linalg.lstsq(wx, wy, rcond=None)[0]
        pooled_eps = wy - wx @ beta_pool
        resid_ss_pooled = float(pooled_eps @ pooled_eps)
        if df_num > 0 and df_resid > 0 and resid_ss > 0.0:
            stat = ((resid_ss_pooled - resid_ss) / float(df_num)) / (
                resid_ss / float(df_resid)
            )
            f_pooled = TestStatistic(
                stat=stat, df=df_num, df_denom=df_resid,
                name="Pooled F-statistic", null="Effects are zero",
            )

        fitted = self._x @ beta
        estimated_effects = self._y - fitted - eps
        df_inference = df_resid if debiased else nobs
        result = PanelResult(
            entity_effects=self.entity_effects,
            time_effects=self.time_effects,
            nobs_entity=self._n_entity,
            nobs_time=self._n_time,
            f_pooled=f_pooled,
            r2_inclusive=r2_inclusive,
            effects=estimated_effects,
            sigma2_eps=resid_ss / float(nobs),
            sigma2_effects=float(np.sum(estimated_effects ** 2)) / float(nobs),
            rho=(
                float(np.sum(estimated_effects ** 2)) / float(np.sum((self._y - self._x @ beta) ** 2))
                if float(np.sum((self._y - self._x @ beta) ** 2)) > 0.0 else 0.0
            ),
            params=beta,
            cov=cov,
            names=self.names,
            nobs=nobs,
            df_resid=df_resid,
            df_inference=df_inference,
            df_model=df_model,
            rank=k,
            residuals=eps,
            fitted=fitted,
            depname=self.depname,
            cov_type=cov_name,
            use_t=bool(debiased),
            rsquared=r2,
            rsquared_adj=r2_adj,
            method="panel_ols",
            model=self,
            metadata={
                "nobs_entity": self._n_entity,
                "nobs_time": self._n_time,
                "neffects": neffects,
                "extra_df": extra_df,
                "count_effects": count,
                "dropped": self._dropped,
                "has_constant": self._has_constant,
            },
        )
        return result