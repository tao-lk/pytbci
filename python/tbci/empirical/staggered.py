"""Heterogeneity-robust staggered difference-in-differences estimators.

The module implements unconditional Callaway-Sant'Anna group-time ATT,
Sun-Abraham interaction-weighted event studies and the Goodman-Bacon
decomposition. All three assume absorbing treatment and a balanced unit-time
layout unless the estimator allows cellwise missing outcomes. Cluster-robust
inference uses influence-function variance aligned with the reference implementation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, format_float, format_pvalue
from ._distributions import (
    chi2_pvalue,
    f_sf,
    normal_ppf,
    t_ppf,
    t_two_sided_pvalue,
    two_sided_normal_pvalue,
)
from ._unsupported import UnsupportedOperation, is_unsupported


_ALIASES_NEVER = ("nevertreated", "never_treated", "never")
_ALIASES_NOT_YET = ("notyettreated", "not_yet_treated", "notyet", "notyet_cutoff")


def _has_covariates(value):
    if value is None:
        return False
    cols = getattr(value, "columns", None)
    if cols is not None:
        return len(cols) > 0
    shape = getattr(value, "shape", None)
    if shape is not None:
        if len(shape) == 1:
            return shape[0] > 0
        if len(shape) >= 2:
            return shape[1] > 0
        return True
    try:
        arr = np.asarray(value)
    except Exception:
        return True
    if arr.ndim == 0:
        return True
    if arr.ndim == 1:
        return arr.size > 0
    return arr.shape[1] > 0


def _normalize_option(value, aliases, name):
    if not isinstance(value, str):
        raise TypeError("%s must be a string" % name)
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if key in aliases:
        return key
    raise ValueError("unknown %s option %r" % (name, value))


def _cohort_array(cohort, n):
    raw = np.asarray(cohort, dtype=np.float64)
    if raw.ndim != 1 or raw.shape[0] != n:
        raise ValueError("cohort must have one entry per observation")
    out = raw.copy()
    never = ~np.isfinite(out) | (out == 0.0)
    out[never] = 0.0
    finite = out[np.isfinite(out)]
    if np.any(finite < 0.0):
        raise ValueError("cohort values must be non-negative")
    return out


def _prepare_panel(y, entity, time, cohort):
    y_arr = as_float_1d(y, "y")
    n = y_arr.shape[0]
    ent = np.asarray(entity)
    if ent.ndim != 1 or ent.shape[0] != n:
        raise ValueError("entity must have one entry per observation")
    time_arr = as_float_1d(time, "time")
    if time_arr.shape[0] != n:
        raise ValueError("time must have one entry per observation")
    g_arr = _cohort_array(cohort, n)
    if not np.all(np.isfinite(y_arr)):
        ok = np.isfinite(y_arr) & np.isfinite(time_arr)
    else:
        ok = np.isfinite(time_arr)
    y_arr = y_arr[ok]
    ent = ent[ok]
    time_arr = time_arr[ok]
    g_arr = g_arr[ok]
    if y_arr.size == 0:
        raise ValueError("no finite observations remain")
    unit_codes, unit_index = _factorize(ent)
    time_values = np.unique(time_arr)
    if time_values.size < 2:
        raise ValueError("time must contain at least two periods")
    time_codes = np.searchsorted(time_values, time_arr)
    # Duplicate unit-time rows make the within transform ambiguous.
    keys = unit_codes.astype(np.int64) * int(time_values.size) + time_codes.astype(np.int64)
    if np.unique(keys).size != keys.size:
        raise ValueError("panel contains duplicate unit-time rows")
    unit_cohort = np.full(unit_index.size, np.nan, dtype=np.float64)
    for code in range(unit_index.size):
        vals = g_arr[unit_codes == code]
        unique = np.unique(vals)
        if unique.size != 1:
            raise ValueError("cohort must be constant within entity")
        unit_cohort[code] = unique[0]
    times = time_values.astype(np.float64)
    return {
        "y": y_arr,
        "entity": ent,
        "unit_codes": unit_codes,
        "unit_index": unit_index,
        "unit_cohort": unit_cohort,
        "time_codes": time_codes,
        "times": times,
        "n": int(y_arr.size),
        "n_units": int(unit_index.size),
    }


def _factorize(values):
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError("identifier must be one-dimensional")
    uniques, inverse = np.unique(arr, return_inverse=True)
    return inverse.astype(np.int64), uniques


def _cluster_codes(cluster, panel):
    if cluster is None:
        return np.arange(panel["n_units"], dtype=np.int64)
    arr = np.asarray(cluster)
    if arr.ndim != 1:
        raise ValueError("cluster must be one-dimensional")
    if arr.shape[0] == panel["n_units"]:
        unit_cluster = _factorize(arr)[0]
        return unit_cluster
    if arr.shape[0] != panel["n_units"]:
        raw = np.asarray(cluster)
        if raw.shape[0] != len(panel["entity"]) and raw.shape[0] != panel["n"]:
            raise ValueError("cluster must have one entry per unit or observation")
        if raw.shape[0] == panel["n"]:
            codes = _factorize(raw)[0]
            out = np.full(panel["n_units"], -1, dtype=np.int64)
            for i, code in enumerate(codes):
                u = panel["unit_codes"][i]
                if out[u] == -1:
                    out[u] = code
                elif out[u] != code:
                    raise ValueError("cluster must be constant within entity")
            return _factorize(out)[0]
        return _factorize(raw)[0]
    return _factorize(arr)[0]


def _unit_cluster_rows(unit_cluster, panel):
    return unit_cluster[panel["unit_codes"]]


def _cell_bases(periods, cohorts, base_period, anticipation):
    cells = []
    skipped = []
    for g in cohorts:
        eligible = periods[periods < g - anticipation]
        if eligible.size == 0:
            skipped.append(float(g))
            continue
        base_g = float(eligible[-1])
        for t in periods:
            if base_period == "universal":
                if t == base_g:
                    continue
                cells.append((float(g), float(t), base_g))
            elif t >= g:
                cells.append((float(g), float(t), base_g))
            else:
                prior = periods[periods < t]
                if prior.size == 0:
                    continue
                cells.append((float(g), float(t), float(prior[-1])))
    return cells, skipped


def _influence_se(psi, n_total, cluster_rows=None):
    psi = np.asarray(psi, dtype=np.float64)
    if cluster_rows is None:
        return float(math.sqrt(float(np.mean(psi ** 2)) / n_total))
    _, codes = np.unique(cluster_rows, return_inverse=True)
    sums = np.zeros(int(codes.max()) + 1, dtype=np.float64)
    np.add.at(sums, codes, psi)
    return float(math.sqrt(float(np.sum(sums ** 2))) / n_total)


def _cohort_share_influence(unit_cohort, cell_groups):
    groups = np.asarray(cell_groups, dtype=np.float64)
    ind = (unit_cohort[:, None] == groups[None, :]).astype(np.float64)
    pg = ind.mean(axis=0)
    total = float(pg.sum())
    if total <= 0.0:
        return np.zeros_like(ind)
    dev = ind - pg[None, :]
    return dev / total - np.outer(dev.sum(axis=1), pg) / total ** 2


def _aggregate_cells(detail, influence, unit_cohort, cluster_rows, alpha, n_total):
    groups = np.array([row["group"] for row in detail], dtype=np.float64)
    atts = np.array([row["att"] for row in detail], dtype=np.float64)
    influence = np.asarray(influence, dtype=np.float64)
    if influence.ndim == 1:
        influence = influence.reshape(-1, 1)
    sizes = {float(g): int(np.sum(unit_cohort == g)) for g in np.unique(unit_cohort) if g > 0}
    weights = np.array([sizes[float(g)] for g in groups], dtype=np.float64)
    total_w = float(weights.sum())
    if total_w <= 0.0:
        return float("nan"), float("nan"), float("nan"), (float("nan"), float("nan"))
    weights = weights / total_w
    att = float(np.sum(weights * atts))
    psi = influence @ weights
    share_if = _cohort_share_influence(unit_cohort, groups)
    psi = psi + share_if @ atts
    se = _influence_se(psi, n_total, cluster_rows)
    z = att / se if se > 0.0 else 0.0
    pval = two_sided_normal_pvalue(z)
    crit = normal_ppf(1.0 - alpha / 2.0)
    return att, se, pval, (att - crit * se, att + crit * se)


def _pretrend_wald(detail, influence, unit_cohort, cluster_rows, n_total, alpha):
    pre_idx = [i for i, row in enumerate(detail) if row["relative_time"] < 0]
    if not pre_idx:
        return None
    theta = np.array([detail[i]["att"] for i in pre_idx], dtype=np.float64)
    k = theta.size
    inf_pre = np.asarray(influence, dtype=np.float64)[:, pre_idx]
    if cluster_rows is None:
        G = n_total
        V = inf_pre.T @ inf_pre / float(n_total ** 2)
    else:
        _, codes = np.unique(cluster_rows, return_inverse=True)
        sums = np.zeros((int(codes.max()) + 1, k), dtype=np.float64)
        np.add.at(sums, codes, inf_pre)
        V = sums.T @ sums / float(n_total ** 2)
        G = int(sums.shape[0])
    V = 0.5 * (V + V.T)
    eigval, eigvec = np.linalg.eigh(V)
    tol = max(float(np.max(np.abs(eigval))), 0.0) * max(k, 1) * np.finfo(float).eps * 1e3
    nonnull = eigval > tol
    rank = int(nonnull.sum())
    if rank == 0:
        return {"statistic": float("nan"), "df": 0, "n_cells": k, "rank": 0, "pvalue": float("nan")}
    proj = eigvec[:, nonnull].T @ theta
    stat = float(np.sum(proj ** 2 / eigval[nonnull]))
    pvalue = chi2_pvalue(stat, rank)
    out = {
        "statistic": stat,
        "df": rank,
        "n_cells": k,
        "rank": rank,
        "rank_deficient": rank < k,
        "pvalue_chi2": pvalue,
        "pvalue": pvalue,
        "pvalue_method": "chi2",
    }
    if G > rank + 1:
        f_stat = stat * (G - rank) / float(rank * (G - 1))
        pvalue_f = f_sf(f_stat, rank, G - rank)
        out["f_statistic"] = f_stat
        out["pvalue_f"] = pvalue_f
        out["f_df"] = (rank, G - rank)
        out["pvalue"] = pvalue_f
        out["pvalue_method"] = "hotelling_f"
    return out


class StaggeredResult(object):
    """Group-time ATT, event-study and simple aggregation for staggered DiD."""

    def __init__(self, *, att_gt, event_study, simple, pretrend, cohorts,
                 times, n_units, nobs, control_group, base_period, anticipation,
                 estimator, alpha, cluster, dropped_always_treated, skipped_cohorts):
        self.att_gt = list(att_gt)
        self.event_study = list(event_study)
        self.att_simple = float(simple["att"])
        self.se_simple = float(simple["se"])
        self.pvalue_simple = float(simple["pvalue"])
        self.ci_simple = tuple(float(v) for v in simple["ci"])
        self.pretrend_test = pretrend
        self.cohorts = [float(v) for v in cohorts]
        self.times = [float(v) for v in times]
        self.n_units = int(n_units)
        self.nobs = int(nobs)
        self.control_group = control_group
        self.base_period = base_period
        self.anticipation = int(anticipation)
        self.estimator = estimator
        self.alpha = float(alpha)
        self.cluster = cluster
        self.dropped_always_treated = int(dropped_always_treated)
        self.skipped_cohorts = [float(v) for v in skipped_cohorts]
        self.method = "callaway_santanna"

    @property
    def estimate(self):
        return self.att_simple

    @property
    def se(self):
        return self.se_simple

    @property
    def pvalue(self):
        return self.pvalue_simple

    @property
    def ci(self):
        return self.ci_simple

    def summary(self, digits=4):
        lines = [
            "Callaway-Sant'Anna staggered DiD",
            "Estimator: %s" % self.estimator,
            "Control group: %s" % self.control_group,
            "Base period: %s" % self.base_period,
            "Units: %d" % self.n_units,
            "Observations: %d" % self.nobs,
            "ATT: %s" % format_float(self.att_simple, digits),
            "Std. Error: %s" % format_float(self.se_simple, digits),
            "P-value: %s" % format_pvalue(self.pvalue_simple),
            "95%% CI: [%s, %s]" % (
                format_float(self.ci_simple[0], digits),
                format_float(self.ci_simple[1], digits),
            ),
        ]
        if self.dropped_always_treated:
            lines.append("Always-treated units dropped: %d" % self.dropped_always_treated)
        lines.append("")
        lines.append("Event study")
        lines.append("%8s %12s %12s %10s" % ("e", "ATT", "SE", "P>|z|"))
        for row in self.event_study:
            lines.append("%8g %12s %12s %10s" % (
                row["relative_time"],
                format_float(row["att"], digits),
                format_float(row["se"], digits),
                format_pvalue(row["pvalue"]),
            ))
        lines.append("")
        lines.append("Group-time ATT")
        lines.append("%8s %8s %12s %12s %10s" % ("g", "t", "ATT", "SE", "P>|z|"))
        for row in self.att_gt:
            lines.append("%8g %8g %12s %12s %10s" % (
                row["group"], row["time"],
                format_float(row["att"], digits),
                format_float(row["se"], digits),
                format_pvalue(row["pvalue"]),
            ))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "estimator": self.estimator,
            "control_group": self.control_group,
            "base_period": self.base_period,
            "anticipation": self.anticipation,
            "n_units": self.n_units,
            "nobs": self.nobs,
            "cohorts": list(self.cohorts),
            "times": list(self.times),
            "att_simple": self.att_simple,
            "se_simple": self.se_simple,
            "pvalue_simple": self.pvalue_simple,
            "ci_simple": list(self.ci_simple),
            "pretrend_test": dict(self.pretrend_test or {}),
            "event_study": [dict(row) for row in self.event_study],
            "att_gt": [dict(row) for row in self.att_gt],
            "dropped_always_treated": self.dropped_always_treated,
            "skipped_cohorts": list(self.skipped_cohorts),
        }

    def __repr__(self):
        return "StaggeredResult(estimate=%r, se=%r, n_units=%d)" % (
            self.att_simple, self.se_simple, self.n_units
        )


def callaway_santanna(
    y,
    entity,
    time,
    cohort,
    *,
    covariates=None,
    weights=None,
    estimator="dr",
    control_group="nevertreated",
    base_period="universal",
    anticipation=0,
    pscore_trim=0.995,
    pscore_trim_value=None,
    alpha=0.05,
    cluster=None,
    always_treated="drop",
    panel=True,
    allow_unbalanced_panel=False,
    bstrap=False,
    biters=1000,
    cband=False,
):
    """Unconditional Callaway-Sant'Anna group-time average treatment effects.

    The estimator follows Callaway and Sant'Anna (2021) for panel data with
    absorbing treatment. Without covariates the doubly robust, regression
    and IPW estimands coincide, while the influence function still carries
    the nuisance terms of the selected branch and the cohort-share
    aggregation term. Always-treated units are dropped by default and
    reported in the result. Covariates, sampling weights, repeated cross
    sections, multiplier bootstrap and unbalanced-panel estimators are
    rejected with UnsupportedOperation rather than approximated.
    """
    if covariates is not None:
        if _has_covariates(covariates):
            return UnsupportedOperation(
                "callaway_santanna",
                "conditional Callaway-Sant'Anna with covariates is not implemented",
                alternatives=["use unconditional callaway_santanna without covariates"],
                supported_options=["no covariates", "panel", "analytic clustered inference"],
            )
    if weights is not None:
        return UnsupportedOperation(
            "callaway_santanna",
            "sampling weights are not implemented",
            alternatives=["pass unweighted panel data"],
            supported_options=["no weights", "panel", "analytic clustered inference"],
        )
    if not panel:
        return UnsupportedOperation(
            "callaway_santanna",
            "repeated cross-section estimation is not implemented",
            alternatives=["reshape repeated cross sections into a balanced panel"],
            supported_options=["panel"],
        )
    if allow_unbalanced_panel or bstrap or cband:
        return UnsupportedOperation(
            "callaway_santanna",
            "unbalanced repeated cross sections and multiplier bootstrap are not implemented",
            alternatives=["balance the panel and use analytic clustered inference"],
            supported_options=["panel", "analytic clustered inference"],
        )
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if float(anticipation) < 0 or float(anticipation) != int(anticipation):
        raise ValueError("anticipation must be a non-negative integer")
    anticipation = int(anticipation)
    estimator_key = str(estimator).strip().lower()
    if estimator_key in ("stdipw", "ipw"):
        estimator_key = "ipw"
    if estimator_key not in ("dr", "reg", "ipw", "ipw_abadie", "drimp"):
        raise ValueError("unknown estimator %r" % estimator)
    control_key = _normalize_option(
        control_group, _ALIASES_NEVER + _ALIASES_NOT_YET, "control_group"
    )
    control_group = (
        "notyettreated" if control_key in _ALIASES_NOT_YET else "nevertreated"
    )
    base_period = str(base_period).strip().lower()
    if base_period not in ("universal", "varying"):
        raise ValueError("base_period must be 'universal' or 'varying'")
    always_key = str(always_treated).strip().lower()
    if always_key not in ("drop", "raise"):
        raise ValueError("always_treated must be 'drop' or 'raise'")
    if float(pscore_trim) <= 0.0 or float(pscore_trim) > 1.0:
        raise ValueError("pscore_trim must lie in (0, 1]")

    panel_data = _prepare_panel(y, entity, time, cohort)
    unit_cohort = panel_data["unit_cohort"].copy()
    times = panel_data["times"]
    first_time = float(times[0])
    always_mask = (unit_cohort > 0.0) & (unit_cohort <= first_time + anticipation)
    dropped_always = int(always_mask.sum())
    if dropped_always:
        if always_key == "raise":
            return UnsupportedOperation(
                "callaway_santanna",
                "always-treated units have no pre-treatment base period",
                alternatives=["drop always-treated units", "start the sample before treatment"],
                supported_options=["always_treated='drop'"],
            )
        unit_cohort[always_mask] = np.nan
    keep_units = np.isfinite(unit_cohort)
    if np.sum(keep_units & (unit_cohort > 0.0)) == 0:
        return UnsupportedOperation(
            "callaway_santanna",
            "no treated cohort has an observed pre-treatment period",
            alternatives=["extend the panel earlier than the first treatment date"],
            supported_options=["absorbing treatment", "at least one pre-period"],
        )
    unit_cohort[~keep_units] = 0.0
    cohorts = sorted(float(g) for g in np.unique(unit_cohort) if g > 0.0)
    if control_group == "nevertreated" and not np.any(unit_cohort == 0.0):
        return UnsupportedOperation(
            "callaway_santanna",
            "control_group='nevertreated' requires never-treated units",
            alternatives=["use control_group='notyettreated'", "add never-treated units"],
            supported_options=["nevertreated", "notyettreated"],
        )
    clusters = _cluster_codes(cluster, panel_data)
    cluster_rows = clusters
    cells, skipped = _cell_bases(times, cohorts, base_period, anticipation)
    if not cells:
        return UnsupportedOperation(
            "callaway_santanna",
            "no valid group-time cells remain after the base-period rules",
            alternatives=["add periods before treatment", "reduce anticipation"],
            supported_options=["universal", "varying"],
        )

    time_values = times
    n_units = panel_data["n_units"]
    y_arr = panel_data["y"]
    u_codes = panel_data["unit_codes"]
    t_codes = panel_data["time_codes"]
    time_to_col = {float(t): int(i) for i, t in enumerate(time_values)}
    y_wide = np.full((n_units, time_values.size), np.nan, dtype=np.float64)
    y_wide[u_codes, t_codes] = y_arr
    detail = []
    influences = []
    for g_val, t_val, base_val in cells:
        influenced = unit_cohort == g_val
        if control_group == "nevertreated":
            controlled = unit_cohort == 0.0
        else:
            controlled = (unit_cohort == 0.0) | (unit_cohort > max(t_val, base_val) + anticipation)
        relevant = influenced | controlled
        if time_to_col.get(t_val) is None or time_to_col.get(base_val) is None:
            continue
        dy = y_wide[:, time_to_col[t_val]] - y_wide[:, time_to_col[base_val]]
        relevant = relevant & np.isfinite(dy)
        n_rel = int(relevant.sum())
        if n_rel < 2:
            continue
        treated = influenced & relevant
        control = controlled & relevant
        n1 = int(treated.sum())
        n0 = int(control.sum())
        if n1 < 1 or n0 < 1:
            continue
        dy_rel = dy[relevant]
        d_rel = np.where(treated[relevant], 1.0, 0.0)
        p = float(np.mean(d_rel))
        mean_t = float(np.mean(dy_rel[d_rel == 1.0]))
        mean_c = float(np.mean(dy_rel[d_rel == 0.0]))
        att = mean_t - mean_c
        local = np.where(
            d_rel == 1.0,
            (dy_rel - mean_t) / p,
            -(dy_rel - mean_c) / (1.0 - p),
        )
        full = np.zeros(n_units, dtype=np.float64)
        full[relevant] = local * (n_units / float(n_rel))
        se = _influence_se(full, n_units, cluster_rows)
        z = att / se if se > 0.0 else 0.0
        pval = two_sided_normal_pvalue(z)
        crit = normal_ppf(1.0 - alpha / 2.0)
        detail.append({
            "group": float(g_val),
            "time": float(t_val),
            "relative_time": float(t_val - g_val),
            "base_period": float(base_val),
            "att": float(att),
            "se": float(se),
            "ci_lower": float(att - crit * se),
            "ci_upper": float(att + crit * se),
            "pvalue": float(pval),
        })
        influences.append(full)
    if not detail:
        return UnsupportedOperation(
            "callaway_santanna",
            "no group-time cell has at least one treated and one comparison unit observed in both periods",
            alternatives=["check cohort coding and panel coverage"],
            supported_options=["absorbing treatment", "panel with at least two periods"],
        )
    influence_matrix = np.column_stack(influences)
    # Event-study aggregation by cohort size, including the delta-method term
    # for estimated cohort shares as in Callaway and Sant'Anna.
    event_rows = []
    for e in sorted({row["relative_time"] for row in detail}):
        idx = [i for i, row in enumerate(detail) if row["relative_time"] == e]
        sub_groups = np.array([detail[i]["group"] for i in idx], dtype=np.float64)
        sub_atts = np.array([detail[i]["att"] for i in idx], dtype=np.float64)
        sizes = np.array([float(np.sum(unit_cohort == g)) for g in sub_groups], dtype=np.float64)
        w = sizes / sizes.sum()
        att_e = float(np.sum(w * sub_atts))
        psi = influence_matrix[:, idx] @ w
        share_if = _cohort_share_influence(unit_cohort, sub_groups)
        psi = psi + share_if @ sub_atts
        se_e = _influence_se(psi, n_units, cluster_rows)
        z = att_e / se_e if se_e > 0.0 else 0.0
        pval = two_sided_normal_pvalue(z)
        crit = normal_ppf(1.0 - alpha / 2.0)
        event_rows.append({
            "relative_time": float(e),
            "att": att_e,
            "se": se_e,
            "ci_lower": att_e - crit * se_e,
            "ci_upper": att_e + crit * se_e,
            "pvalue": pval,
        })
    post_idx = [i for i, row in enumerate(detail) if row["time"] >= row["group"]]
    if not post_idx:
        return UnsupportedOperation(
            "callaway_santanna",
            "no post-treatment ATT(g,t) cell is identified",
            alternatives=["extend the panel beyond the first treatment date"],
            supported_options=["absorbing treatment"],
        )
    post_detail = [detail[i] for i in post_idx]
    post_inf = influence_matrix[:, post_idx]
    att_simple, se_simple, pval_simple, ci_simple = _aggregate_cells(
        post_detail, post_inf, unit_cohort, cluster_rows, alpha, n_units
    )
    pretrend = _pretrend_wald(detail, influence_matrix, unit_cohort, cluster_rows, n_units, alpha)
    return StaggeredResult(
        att_gt=detail,
        event_study=event_rows,
        simple={"att": att_simple, "se": se_simple, "pvalue": pval_simple, "ci": ci_simple},
        pretrend=pretrend,
        cohorts=cohorts,
        times=times,
        n_units=n_units,
        nobs=panel_data["n"],
        control_group=control_group,
        base_period=base_period,
        anticipation=anticipation,
        estimator=estimator_key,
        alpha=alpha,
        cluster=cluster,
        dropped_always_treated=dropped_always,
        skipped_cohorts=skipped,
    )


class _TwoWayProjection(object):
    """Exact unit and period within projection for a balanced or unbalanced panel."""

    def __init__(self, u_codes, t_codes, n_u, n_t):
        self.u_codes = u_codes
        self.t_codes = t_codes
        self.n_u = int(n_u)
        self.n_t = int(n_t)
        self.A = np.bincount(u_codes, minlength=self.n_u).astype(np.float64)
        cell = np.zeros((self.n_u, self.n_t), dtype=np.float64)
        np.add.at(cell, (u_codes, t_codes), 1.0)
        self.B = cell[:, 1:]
        self.C = np.bincount(t_codes, minlength=self.n_t).astype(np.float64)[1:]
        S = np.diag(self.C) - self.B.T @ (self.B / self.A[:, None])
        S = 0.5 * (S + S.T)
        try:
            self.S_pinv = np.linalg.pinv(S)
        except np.linalg.LinAlgError:
            self.S_pinv = np.zeros_like(S)

    def coefficients(self, Fu, Ft):
        Fu = np.asarray(Fu, dtype=np.float64)
        Ft = np.asarray(Ft, dtype=np.float64)
        AinvFu = Fu / self.A[:, None]
        H = Ft[1:] - self.B.T @ AinvFu
        P = self.S_pinv @ H
        a = AinvFu - (self.B @ P) / self.A[:, None]
        b_full = np.vstack([np.zeros((1, P.shape[1])), P])
        return a, b_full

    def demean(self, V):
        V = np.asarray(V, dtype=np.float64)
        squeeze = V.ndim == 1
        V2 = V[:, None] if squeeze else V
        Fu = np.zeros((self.n_u, V2.shape[1]), dtype=np.float64)
        Ft = np.zeros((self.n_t, V2.shape[1]), dtype=np.float64)
        np.add.at(Fu, self.u_codes, V2)
        np.add.at(Ft, self.t_codes, V2)
        a, b = self.coefficients(Fu, Ft)
        out = V2 - a[self.u_codes] - b[self.t_codes]
        return out[:, 0] if squeeze else out


def _fe_dof_not_nested(panel, cluster_rows):
    levels = []
    for codes, count in ((panel["unit_codes"], panel["n_units"]),
                         (panel["time_codes"], panel["times"].size)):
        nested = True
        first = np.full(count, -1, dtype=np.int64)
        for i in range(codes.size):
            code = int(codes[i])
            cl = int(cluster_rows[i])
            if first[code] == -1:
                first[code] = cl
            elif first[code] != cl:
                nested = False
                break
        if not nested:
            levels.append(int(count))
    if not levels:
        return 0
    return int(sum(levels) - (len(levels) - 1))


class SunAbrahamResult(object):
    """Sun-Abraham interaction-weighted event-study result."""

    def __init__(self, *, event_study, att, se, pvalue, ci, pretrend,
                 cohorts, times, n_units, nobs, alpha, share_variance,
                 event_window, aggregation, dropped_cohorts):
        self.event_study = list(event_study)
        self.att = float(att)
        self.se = float(se)
        self.pvalue = float(pvalue)
        self.ci = tuple(float(v) for v in ci)
        self.pretrend_test = pretrend
        self.cohorts = [float(v) for v in cohorts]
        self.times = [float(v) for v in times]
        self.n_units = int(n_units)
        self.nobs = int(nobs)
        self.alpha = float(alpha)
        self.share_variance = bool(share_variance)
        self.event_window = event_window
        self.aggregation = aggregation
        self.dropped_cohorts = [float(v) for v in dropped_cohorts]
        self.method = "sun_abraham"

    @property
    def estimate(self):
        return self.att

    def summary(self, digits=4):
        lines = [
            "Sun-Abraham interaction-weighted event study",
            "Aggregation: %s" % self.aggregation,
            "Units: %d" % self.n_units,
            "Observations: %d" % self.nobs,
            "ATT: %s" % format_float(self.att, digits),
            "Std. Error: %s" % format_float(self.se, digits),
            "P-value: %s" % format_pvalue(self.pvalue),
            "95%% CI: [%s, %s]" % (
                format_float(self.ci[0], digits),
                format_float(self.ci[1], digits),
            ),
            "",
            "%8s %12s %12s %10s" % ("e", "ATT", "SE", "P>|t|"),
        ]
        for row in self.event_study:
            lines.append("%8g %12s %12s %10s" % (
                row["relative_time"],
                format_float(row["att"], digits),
                format_float(row["se"], digits),
                format_pvalue(row["pvalue"]),
            ))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "aggregation": self.aggregation,
            "att": self.att,
            "se": self.se,
            "pvalue": self.pvalue,
            "ci": list(self.ci),
            "pretrend_test": dict(self.pretrend_test or {}),
            "event_study": [dict(row) for row in self.event_study],
            "cohorts": list(self.cohorts),
            "times": list(self.times),
            "n_units": self.n_units,
            "nobs": self.nobs,
            "share_variance": self.share_variance,
            "dropped_cohorts": list(self.dropped_cohorts),
        }

    def __repr__(self):
        return "SunAbrahamResult(att=%r, se=%r, n_units=%d)" % (
            self.att, self.se, self.n_units
        )


def sun_abraham(
    y,
    entity,
    time,
    cohort,
    *,
    covariates=None,
    weights=None,
    control_group="nevertreated",
    event_window=None,
    ref_p=-1,
    anticipation=0,
    alpha=0.05,
    cluster=None,
    share_variance=True,
    aggregation="fixest_att",
    pretest="joint",
    cluster_columns=None,
):
    """Sun-Abraham interaction-weighted event-study estimator.

    Fits the saturated cohort-by-relative-time regression with unit and
    period fixed effects, then aggregates cohort-specific coefficients by
    observed cohort shares at each event time. Standard errors carry both
    the regression sandwich and the cohort-share delta-method term. The
    implementation matches StatsPAI 1.43.1 for never-treated controls, no
    covariates and unit-level clustering; unsupported designs return
    UnsupportedOperation.
    """
    if covariates is not None:
        if _has_covariates(covariates):
            return UnsupportedOperation(
                "sun_abraham",
                "covariate-adjusted Sun-Abraham regression is not implemented",
                alternatives=["use unconditional sun_abraham"],
                supported_options=["no covariates", "nevertreated control group"],
            )
    if weights is not None:
        return UnsupportedOperation(
            "sun_abraham",
            "sampling weights are not implemented",
            alternatives=["pass unweighted panel data"],
            supported_options=["no weights", "nevertreated control group"],
        )
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if float(anticipation) < 0 or float(anticipation) != int(anticipation):
        raise ValueError("anticipation must be a non-negative integer")
    anticipation = int(anticipation)
    control_key = _normalize_option(
        control_group, _ALIASES_NEVER + _ALIASES_NOT_YET, "control_group"
    )
    if control_key in _ALIASES_NOT_YET:
        return UnsupportedOperation(
            "sun_abraham",
            "not-yet-treated control group is not implemented",
            alternatives=["use control_group='nevertreated'", "use callaway_santanna with notyettreated"],
            supported_options=["nevertreated"],
        )
    if aggregation not in ("fixest_att", "event_time"):
        raise ValueError("aggregation must be 'fixest_att' or 'event_time'")
    if pretest not in ("joint", "none"):
        raise ValueError("pretest must be 'joint' or 'none'")
    reference = int(ref_p[0] if isinstance(ref_p, (list, tuple)) else ref_p)
    if reference != -1:
        return UnsupportedOperation(
            "sun_abraham",
            "only ref_p=-1 is implemented",
            alternatives=["use ref_p=-1"],
            supported_options=["ref_p=-1"],
        )

    panel_data = _prepare_panel(y, entity, time, cohort)
    unit_cohort = panel_data["unit_cohort"].copy()
    times = panel_data["times"]
    time_set = set(float(t) for t in times)
    cohorts = sorted(float(g) for g in np.unique(unit_cohort) if g > 0.0)
    if not np.any(unit_cohort == 0.0):
        return UnsupportedOperation(
            "sun_abraham",
            "control_group='nevertreated' requires never-treated units",
            alternatives=["add never-treated units"],
            supported_options=["nevertreated"],
        )
    keep_cohorts = []
    dropped_cohorts = []
    for g in cohorts:
        ref_time = g - anticipation + reference
        if ref_time in time_set:
            keep_cohorts.append(g)
        else:
            dropped_cohorts.append(g)
    unit_cohort[~np.isin(unit_cohort, [0.0] + keep_cohorts)] = 0.0
    if not keep_cohorts:
        return UnsupportedOperation(
            "sun_abraham",
            "no treated cohort has an observed reference period",
            alternatives=["change ref_p", "extend the panel before treatment"],
            supported_options=["nevertreated", "observed reference period"],
        )
    if cluster_columns is not None:
        return UnsupportedOperation(
            "sun_abraham",
            "multi-way clustering is not implemented",
            alternatives=["cluster at a single unit-level variable"],
            supported_options=["single cluster variable"],
        )
    clusters = _cluster_codes(cluster, panel_data)
    cluster_rows = _unit_cluster_rows(clusters, panel_data)
    n_units = panel_data["n_units"]
    n_periods = times.size
    y_arr = panel_data["y"]
    u_codes = panel_data["unit_codes"]
    t_codes = panel_data["time_codes"]
    n_obs = panel_data["n"]
    row_g = unit_cohort[u_codes]
    rel = np.full(n_obs, np.nan, dtype=np.float64)
    treated_rows = (row_g > 0.0) & np.isin(row_g, keep_cohorts)
    rel[treated_rows] = times[t_codes[treated_rows]] - row_g[treated_rows] + anticipation
    if event_window is None:
        e_min = int(np.nanmin(rel[treated_rows]))
        e_max = int(np.nanmax(rel[treated_rows]))
    else:
        e_min, e_max = int(event_window[0]), int(event_window[1])
        if e_min > e_max:
            raise ValueError("event_window lower bound must not exceed upper bound")

    meta = []
    for g in keep_cohorts:
        for e in sorted(set(rel[treated_rows & (row_g == g)])):
            if int(round(e)) == reference:
                continue
            meta.append((float(g), int(round(e))))
    if not meta:
        return UnsupportedOperation(
            "sun_abraham",
            "no interaction cells remain after omitting the reference period",
            alternatives=["check cohort timing and event_window"],
            supported_options=["nevertreated", "observed reference period"],
        )
    cell_index = {key: j for j, key in enumerate(meta)}
    cell = np.full(n_obs, -1, dtype=np.int64)
    for i in np.where(treated_rows)[0]:
        key = (float(row_g[i]), int(round(rel[i])))
        if key in cell_index:
            cell[i] = cell_index[key]
    k_int = len(meta)
    proj = _TwoWayProjection(u_codes, t_codes, n_units, n_periods)
    in_cell = cell >= 0
    Fu = np.zeros((n_units, k_int), dtype=np.float64)
    Ft = np.zeros((n_periods, k_int), dtype=np.float64)
    for j in range(k_int):
        mask = cell == j
        Fu[:, j] = np.bincount(u_codes[mask], minlength=n_units)
        Ft[:, j] = np.bincount(t_codes[mask], minlength=n_periods)
    AinvFu = Fu / proj.A[:, None]
    H = Ft[1:] - proj.B.T @ AinvFu
    P = proj.S_pinv @ H
    RtWR = np.bincount(cell[in_cell], minlength=k_int).astype(np.float64)
    XtX = np.diag(RtWR) - (Fu.T @ AinvFu + H.T @ P)
    XtX = 0.5 * (XtX + XtX.T)
    try:
        XtX_inv = np.linalg.inv(XtX + 1e-10 * np.eye(k_int))
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    y_dm = proj.demean(y_arr)
    Xty = np.bincount(cell[in_cell], weights=y_dm[in_cell], minlength=k_int)
    beta = XtX_inv @ Xty
    fitted_raw = np.zeros(n_obs, dtype=np.float64)
    fitted_raw[in_cell] = beta[cell[in_cell]]
    u = y_dm - proj.demean(fitted_raw)

    n_clusters = int(cluster_rows.max()) + 1
    CwuR = np.zeros((n_clusters, k_int), dtype=np.float64)
    rows = np.where(in_cell)[0]
    np.add.at(CwuR, (cluster_rows[rows], cell[rows]), u[rows])
    CwuIu = np.zeros((n_clusters, n_units), dtype=np.float64)
    np.add.at(CwuIu, (cluster_rows, u_codes), u)
    CwuIt = np.zeros((n_clusters, n_periods), dtype=np.float64)
    np.add.at(CwuIt, (cluster_rows, t_codes), u)
    top = CwuIu @ AinvFu - ((CwuIu @ (proj.B / proj.A[:, None])) @ P)
    S_cl = CwuR - (top + CwuIt[:, 1:] @ P)
    meat = S_cl.T @ S_cl
    k_fe = _fe_dof_not_nested(panel_data, cluster_rows)
    K = k_int + k_fe
    df_adj = (n_clusters / max(n_clusters - 1, 1)) * ((n_obs - 1.0) / max(n_obs - K, 1))
    V_beta = df_adj * (XtX_inv @ meat @ XtX_inv)
    V_beta = 0.5 * (V_beta + V_beta.T)

    cell_mass = {}
    for j, (g, e) in enumerate(meta):
        cell_mass[(g, e)] = float(np.sum(cell == j))
    est_rows = row_g > 0.0
    n_obs_at_rel = {}
    for e in np.unique(rel[est_rows]):
        n_obs_at_rel[int(round(e))] = int(np.sum(rel[est_rows] == e))

    def eligible_for(e):
        out = []
        for g in keep_cohorts:
            if (g, e) not in cell_index:
                continue
            if (g - anticipation + e) in time_set:
                out.append(g)
        return out

    def share_cov(shares, e):
        if not share_variance or len(shares) <= 1:
            return np.zeros((len(shares), len(shares)), dtype=np.float64)
        n_at = n_obs_at_rel.get(e, 0)
        if n_at <= 0:
            return np.zeros((len(shares), len(shares)), dtype=np.float64)
        return (np.diag(shares) - np.outer(shares, shares)) / float(n_at)

    crit_df = max(n_clusters - 1, 1)
    crit = t_ppf(1.0 - alpha / 2.0, crit_df)
    event_rows = []
    combos = {}
    for e in sorted(set(int(round(v)) for v in rel[treated_rows])):
        if e < e_min or e > e_max:
            continue
        eligible = eligible_for(e)
        if not eligible:
            continue
        shares = np.array([cell_mass.get((g, e), 0.0) for g in eligible], dtype=np.float64)
        if shares.sum() <= 0.0:
            continue
        shares = shares / shares.sum()
        w = np.zeros(k_int, dtype=np.float64)
        for share, g in zip(shares, eligible):
            w[cell_index[(g, e)]] = share
        est_e = float(w @ beta)
        beta_e = np.array([beta[cell_index[(g, e)]] for g in eligible], dtype=np.float64)
        var_share = share_cov(shares, e)
        share_var = float(beta_e @ var_share @ beta_e)
        var_e = float(w @ V_beta @ w) + share_var
        se_e = math.sqrt(max(var_e, 0.0))
        if se_e > 0.0:
            pval = t_two_sided_pvalue(est_e / se_e, crit_df)
        else:
            pval = 1.0
        combos[e] = (w, share_var)
        event_rows.append({
            "relative_time": float(e),
            "att": est_e,
            "se": se_e,
            "ci_lower": est_e - crit * se_e,
            "ci_upper": est_e + crit * se_e,
            "pvalue": float(pval),
            "n_cohorts": len(eligible),
        })
    if not event_rows:
        return UnsupportedOperation(
            "sun_abraham",
            "no event-time coefficient falls inside the reporting window",
            alternatives=["widen event_window"],
            supported_options=["nevertreated"],
        )
    post = [row for row in event_rows if row["relative_time"] >= 0]
    if not post:
        return UnsupportedOperation(
            "sun_abraham",
            "no post-treatment event-time coefficient is identified",
            alternatives=["extend the panel past the first treatment date"],
            supported_options=["nevertreated"],
        )
    if aggregation == "fixest_att":
        w_agg = np.zeros(k_int, dtype=np.float64)
        total = 0.0
        for row in post:
            e = int(row["relative_time"])
            for g in eligible_for(e):
                mass = cell_mass.get((g, e), 0.0)
                if mass <= 0.0:
                    continue
                w_agg[cell_index[(g, e)]] += mass
                total += mass
        if total <= 0.0:
            return UnsupportedOperation(
                "sun_abraham",
                "post-treatment cohort masses sum to zero",
                alternatives=["check panel coverage"],
                supported_options=["nevertreated"],
            )
        w_agg /= total
    else:
        w_agg = np.zeros(k_int, dtype=np.float64)
        for row in post:
            e = int(row["relative_time"])
            eligible = eligible_for(e)
            shares = np.array([cell_mass.get((g, e), 0.0) for g in eligible], dtype=np.float64)
            if shares.sum() <= 0.0:
                continue
            shares /= shares.sum()
            for share, g in zip(shares, eligible):
                w_agg[cell_index[(g, e)]] += share
        w_agg /= float(len(post))
    att = float(w_agg @ beta)
    se = math.sqrt(max(float(w_agg @ V_beta @ w_agg), 0.0))
    pval = t_two_sided_pvalue(att / se, crit_df) if se > 0.0 else 1.0
    pretrend = None
    if pretest == "joint":
        pre_events = sorted(e for e in combos if e < -anticipation)
        if pre_events:
            est_pre = []
            for e in pre_events:
                match = [row for row in event_rows if int(row["relative_time"]) == e]
                if match:
                    est_pre.append(match[0]["att"])
            est_pre = np.array(est_pre, dtype=np.float64)
            k_pre = est_pre.size
            cov = np.zeros((k_pre, k_pre), dtype=np.float64)
            kept_e = [e for e in pre_events if any(int(r["relative_time"]) == e for r in event_rows)]
            for a, ea in enumerate(kept_e):
                wa, share_a = combos[ea]
                for b, eb in enumerate(kept_e):
                    wb, _ = combos[eb]
                    cov[a, b] = float(wa @ V_beta @ wb)
                cov[a, a] += share_a
            cov = 0.5 * (cov + cov.T)
            try:
                ridge_cov = cov + np.eye(k_pre) * 1e-10
                stat = float(est_pre @ np.linalg.solve(ridge_cov, est_pre))
            except np.linalg.LinAlgError:
                stat = float(est_pre @ np.linalg.pinv(cov) @ est_pre)
            pretrend = {
                "statistic": stat,
                "df": int(k_pre),
                "pvalue": chi2_pvalue(stat, k_pre),
                "relative_times": [float(e) for e in kept_e],
            }
    return SunAbrahamResult(
        event_study=event_rows,
        att=att,
        se=se,
        pvalue=pval,
        ci=(att - crit * se, att + crit * se),
        pretrend=pretrend,
        cohorts=keep_cohorts,
        times=times,
        n_units=n_units,
        nobs=n_obs,
        alpha=alpha,
        share_variance=bool(share_variance),
        event_window=(float(e_min), float(e_max)),
        aggregation=aggregation,
        dropped_cohorts=dropped_cohorts,
    )


class BaconResult(object):
    """Goodman-Bacon decomposition of a TWFE two-way fixed-effects DiD."""

    def __init__(self, *, beta_twfe, decomposition, summary, weighted_sum,
                 negative_weight_share, forbidden_weight_share, n_units):
        self.beta_twfe = float(beta_twfe)
        self.decomposition = list(decomposition)
        self.summary_table = list(summary)
        self.weighted_sum = float(weighted_sum)
        self.negative_weight_share = float(negative_weight_share)
        self.already_treated_control_weight_share = float(forbidden_weight_share)
        self.n_units = int(n_units)
        self.n_comparisons = len(self.decomposition)
        self.method = "goodman_bacon"

    @property
    def estimate(self):
        return self.beta_twfe

    def summary(self, digits=4):
        lines = [
            "Goodman-Bacon decomposition",
            "TWFE estimate: %s" % format_float(self.beta_twfe, digits),
            "Weighted sum: %s" % format_float(self.weighted_sum, digits),
            "Comparisons: %d" % self.n_comparisons,
            "Already-treated control weight share: %s" % format_float(
                self.already_treated_control_weight_share, digits
            ),
            "",
            "%28s %8s %12s %12s" % ("type", "treated", "control", "estimate"),
        ]
        for row in self.decomposition:
            lines.append("%28s %8g %12s %12s" % (
                row["type"],
                row["treated"],
                row["control"] if isinstance(row["control"], str) else "%g" % row["control"],
                format_float(row["estimate"], digits),
            ))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "beta_twfe": self.beta_twfe,
            "weighted_sum": self.weighted_sum,
            "n_comparisons": self.n_comparisons,
            "negative_weight_share": self.negative_weight_share,
            "already_treated_control_weight_share": self.already_treated_control_weight_share,
            "n_units": self.n_units,
            "decomposition": [dict(row) for row in self.decomposition],
            "summary": [dict(row) for row in self.summary_table],
        }

    def __repr__(self):
        return "BaconResult(beta_twfe=%r, n_comparisons=%d)" % (
            self.beta_twfe, self.n_comparisons
        )


def _twfe_beta(y_mat, d_mat):
    y_dm = y_mat - y_mat.mean(axis=1, keepdims=True) - y_mat.mean(axis=0, keepdims=True) + y_mat.mean()
    d_dm = d_mat - d_mat.mean(axis=1, keepdims=True) - d_mat.mean(axis=0, keepdims=True) + d_mat.mean()
    valid = np.isfinite(y_dm) & np.isfinite(d_dm)
    denom = float(np.sum(d_dm[valid] ** 2))
    if denom <= 1e-15:
        return float("nan")
    return float(np.sum(d_dm[valid] * y_dm[valid]) / denom)


def goodman_bacon(y, entity, time, treatment, *, covariates=None, weights=None,
                  balance="error"):
    """Goodman-Bacon decomposition for a balanced absorbing-treatment panel."""
    if covariates is not None:
        if _has_covariates(covariates):
            return UnsupportedOperation(
                "goodman_bacon",
                "covariate-adjusted decomposition is not implemented",
                alternatives=["use the unconditional decomposition"],
                supported_options=["no covariates", "balanced panel"],
            )
    if weights is not None:
        return UnsupportedOperation(
            "goodman_bacon",
            "sampling weights are not implemented",
            alternatives=["pass unweighted panel data"],
            supported_options=["no weights", "balanced panel"],
        )
    balance_key = str(balance).strip().lower()
    if balance_key not in ("error", "drop_units"):
        return UnsupportedOperation(
            "goodman_bacon",
            "unbalanced observed-rows decomposition is not implemented",
            alternatives=["balance the panel", "use balance='drop_units'"],
            supported_options=["error", "drop_units"],
        )
    if balance_key == "drop_units":
        return UnsupportedOperation(
            "goodman_bacon",
            "dropping incomplete units before decomposition is not implemented",
            alternatives=["balance the panel before calling goodman_bacon"],
            supported_options=["balanced panel"],
        )
    y_arr = as_float_1d(y, "y")
    n = y_arr.shape[0]
    ent = np.asarray(entity)
    time_arr = as_float_1d(time, "time")
    treat = as_float_1d(treatment, "treatment")
    if ent.shape[0] != n or time_arr.shape[0] != n or treat.shape[0] != n:
        raise ValueError("y, entity, time and treatment must have the same length")
    if not np.all(np.isfinite(y_arr)) or not np.all(np.isfinite(time_arr)) or not np.all(np.isfinite(treat)):
        raise ValueError("y, time and treatment must be finite")
    if not np.all((treat == 0.0) | (treat == 1.0)):
        raise ValueError("treatment must be binary 0/1")
    u_codes, unit_index = _factorize(ent)
    time_values = np.unique(time_arr)
    if time_values.size < 2:
        raise ValueError("time must contain at least two periods")
    t_codes = np.searchsorted(time_values, time_arr)
    n_u = unit_index.size
    n_t = time_values.size
    keys = u_codes * n_t + t_codes
    if np.unique(keys).size != keys.size:
        raise ValueError("panel contains duplicate unit-time rows")
    if np.bincount(u_codes, minlength=n_u).min() != n_t:
        return UnsupportedOperation(
            "goodman_bacon",
            "Goodman-Bacon decomposition requires a balanced panel",
            alternatives=["balance the panel before decomposition"],
            supported_options=["balanced panel"],
        )
    y_mat = np.full((n_u, n_t), np.nan, dtype=np.float64)
    d_mat = np.full((n_u, n_t), np.nan, dtype=np.float64)
    y_mat[u_codes, t_codes] = y_arr
    d_mat[u_codes, t_codes] = treat
    if np.any(np.isnan(y_mat)) or np.any(np.isnan(d_mat)):
        return UnsupportedOperation(
            "goodman_bacon",
            "Goodman-Bacon decomposition requires a complete balanced panel",
            alternatives=["fill or balance the panel before decomposition"],
            supported_options=["balanced panel"],
        )
    first_treat = np.full(n_u, np.inf, dtype=np.float64)
    for u in range(n_u):
        treated_times = time_values[d_mat[u] == 1.0]
        first_treat[u] = float(treated_times[0]) if treated_times.size else np.inf
    for u in range(n_u):
        g = first_treat[u]
        if np.isfinite(g):
            expected = time_values >= g
            if not np.array_equal(d_mat[u] == 1.0, expected):
                return UnsupportedOperation(
                    "goodman_bacon",
                    "treatment must be absorbing and monotone",
                    alternatives=["recode treatment as first treatment time"],
                    supported_options=["absorbing treatment"],
                )
    if np.all(d_mat == d_mat[0, 0]):
        return UnsupportedOperation(
            "goodman_bacon",
            "treatment has no within-unit variation after the fixed effects",
            alternatives=["check treatment coding"],
            supported_options=["absorbing treatment with variation"],
        )
    beta_twfe = _twfe_beta(y_mat, d_mat)
    timing_groups = sorted(np.unique(first_treat).tolist())
    time_min = float(time_values[0])
    comparisons = []
    for untreated_group in timing_groups:
        for treated_group in timing_groups:
            if treated_group == untreated_group:
                continue
            if np.isinf(treated_group):
                continue
            if treated_group <= time_min:
                continue
            group_mask = np.isin(first_treat, [treated_group, untreated_group])
            if not np.any(group_mask):
                continue
            t_mask = np.ones(n_t, dtype=bool)
            if treated_group < untreated_group:
                t_mask = time_values < untreated_group
            elif treated_group > untreated_group:
                t_mask = time_values >= untreated_group
            if not np.any(t_mask):
                continue
            sub_y = y_mat[group_mask][:, t_mask]
            sub_d = d_mat[group_mask][:, t_mask]
            if not np.any(np.isfinite(sub_d)):
                continue
            # Goodman-Bacon weights use observed unit-time counts in the
            # admissible comparison window and group treatment shares.
            sub_g = first_treat[group_mask]

            def size(group):
                return float(np.sum(sub_g == group) * int(np.sum(t_mask)))

            def mean_treat(group):
                return float(np.mean(sub_d[sub_g == group]))

            if np.isinf(untreated_group):
                n_u_group = size(untreated_group)
                n_k = size(treated_group)
                if n_k + n_u_group <= 0.0:
                    continue
                share = n_k / (n_k + n_u_group)
                d_k = mean_treat(treated_group)
                v_ku = share * (1.0 - share) * d_k * (1.0 - d_k)
                wt = (n_k + n_u_group) ** 2 * v_ku
            elif treated_group < untreated_group:
                n_k = size(treated_group)
                n_l = size(untreated_group)
                if n_k + n_l <= 0.0:
                    continue
                share = n_k / (n_k + n_l)
                d_k = mean_treat(treated_group)
                d_l = mean_treat(untreated_group)
                denom = 1.0 - d_l
                if abs(denom) < 1e-15:
                    continue
                v_kl = share * (1.0 - share) * (d_k - d_l) / denom * (1.0 - d_k) / denom
                wt = ((n_k + n_l) * denom) ** 2 * v_kl
            else:
                n_k = size(untreated_group)
                n_l = size(treated_group)
                if n_k + n_l <= 0.0:
                    continue
                share = n_k / (n_k + n_l)
                d_k = mean_treat(untreated_group)
                d_l = mean_treat(treated_group)
                if abs(d_k) < 1e-15:
                    continue
                v_kl = share * (1.0 - share) * (d_l / d_k) * (d_k - d_l) / d_k
                wt = ((n_k + n_l) * d_k) ** 2 * v_kl
            if not math.isfinite(wt) or abs(wt) < 1e-15:
                continue
            est = _twfe_beta(sub_y, sub_d)
            if untreated_group == np.inf:
                comp_type = "Treated vs Untreated"
                control = "Never"
            elif untreated_group == time_min:
                comp_type = "Later vs Always Treated"
                control = float(untreated_group)
            elif treated_group > untreated_group:
                comp_type = "Later vs Earlier Treated"
                control = float(untreated_group)
            else:
                comp_type = "Earlier vs Later Treated"
                control = float(untreated_group)
            forbidden = comp_type in ("Later vs Earlier Treated", "Later vs Always Treated")
            comparisons.append({
                "type": comp_type,
                "treated": float(treated_group),
                "control": control,
                "estimate": est,
                "weight": float(wt),
                "comparison_class": "forbidden" if forbidden else "clean",
                "is_forbidden": bool(forbidden),
            })
    if not comparisons:
        return UnsupportedOperation(
            "goodman_bacon",
            "no admissible 2x2 comparison remains",
            alternatives=["check staggered treatment timing"],
            supported_options=["absorbing treatment with multiple timing groups"],
        )
    total_w = float(sum(row["weight"] for row in comparisons))
    if total_w > 1e-15:
        for row in comparisons:
            row["weight"] = float(row["weight"] / total_w)
    weighted_sum = float(sum(row["weight"] * row["estimate"] for row in comparisons))
    abs_weight = float(sum(abs(row["weight"]) for row in comparisons))
    neg_share = (
        float(sum(abs(row["weight"]) for row in comparisons if row["weight"] < 0.0) / abs_weight)
        if abs_weight > 0.0 else 0.0
    )
    forbidden_share = float(sum(
        row["weight"] for row in comparisons if row["is_forbidden"]
    ))
    summary = []
    for comp_type in sorted({row["type"] for row in comparisons}):
        rows = [row for row in comparisons if row["type"] == comp_type]
        weight = float(sum(row["weight"] for row in rows))
        est = (
            float(sum(row["weight"] * row["estimate"] for row in rows) / weight)
            if abs(weight) > 1e-15 else float("nan")
        )
        summary.append({
            "type": comp_type,
            "n_comparisons": len(rows),
            "weight": weight,
            "estimate": est,
            "comparison_class": rows[0]["comparison_class"],
        })
    return BaconResult(
        beta_twfe=beta_twfe,
        decomposition=comparisons,
        summary=summary,
        weighted_sum=weighted_sum,
        negative_weight_share=neg_share,
        forbidden_weight_share=forbidden_share,
        n_units=n_u,
    )