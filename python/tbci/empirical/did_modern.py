"""Modern difference-in-differences estimators.

The module provides the Borusyak-Jaravel-Spiess imputation estimator,
Wooldridge extended two-way fixed effects, de Chaisemartin-D'Haultfoeuille
DID_M, the Cengiz-Dube-Lindner-Zipperer stacked estimator and the
Sant'Anna-Zhao doubly robust 2x2 estimator. Identification relies on the
staggered or absorbing-treatment designs described in the original papers;
the functions estimate and aggregate causal parameters under those designs.

Panel fixed effects are absorbed with exact two-way within projection for
balanced and unbalanced panels. Cluster-robust inference follows the
finite-sample conventions of the reference implementations where they are
explicitly defined.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d, format_float, format_pvalue
from ._distributions import (
    normal_ppf,
    t_ppf,
    t_two_sided_pvalue,
    two_sided_normal_pvalue,
)
from ._unsupported import UnsupportedOperation
from .staggered import (
    _TwoWayProjection,
    _cluster_codes,
    _factorize,
    _fe_dof_not_nested,
    _prepare_panel,
)


def _covariate_matrix(covariates, n, names=None):
    if covariates is None:
        return None, []
    arr = as_float_2d(covariates, "covariates")
    if arr.shape[0] != n:
        raise ValueError("covariates must have one row per observation")
    if not np.all(np.isfinite(arr)):
        raise ValueError("covariates must be finite")
    if names is None:
        names = ["cov_%d" % (j + 1) for j in range(arr.shape[1])]
    else:
        names = [str(name) for name in names]
        if len(names) != arr.shape[1]:
            raise ValueError("covariate names must match covariates columns")
    return arr, names


def _cohort_for_panel(panel, drop_always=False):
    unit_cohort = panel["unit_cohort"].copy()
    first_time = float(panel["times"][0])
    always = (unit_cohort > 0.0) & (unit_cohort <= first_time)
    dropped = 0
    if drop_always and np.any(always):
        dropped = int(always.sum())
        unit_cohort[always] = 0.0
    return unit_cohort, dropped


def _ols_cluster(X, y, cluster_rows=None, dof_k=None):
    """Least squares with CR1 cluster covariance, matching reference conventions."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, k = X.shape
    if n == 0 or k == 0:
        raise ValueError("design matrix is empty")
    beta = np.zeros(k, dtype=np.float64)
    XtX_inv = np.zeros((k, k), dtype=np.float64)
    try:
        Q, R = np.linalg.qr(X, mode="reduced")
        R_inv = np.linalg.inv(R)
        beta = R_inv @ (Q.T @ y)
        XtX_inv = R_inv @ R_inv.T
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    if cluster_rows is not None:
        codes, uniques = _factorize(np.asarray(cluster_rows))
        n_cl = int(uniques.size)
        if n_cl < 2:
            raise ValueError("cluster-robust inference requires at least two clusters")
        scores = np.zeros((n_cl, k), dtype=np.float64)
        np.add.at(scores, codes, X * resid[:, None])
        meat = scores.T @ scores
        k_eff = int(dof_k) if dof_k is not None else k
        k_eff = min(max(k_eff, 1), n - 1)
        correction = (n_cl / (n_cl - 1.0)) * ((n - 1.0) / (n - k_eff))
        vcov = correction * (XtX_inv @ meat @ XtX_inv)
    else:
        k_eff = int(dof_k) if dof_k is not None else k
        k_eff = min(max(k_eff, 1), n - 1)
        meat = X.T @ (X * (resid ** 2)[:, None])
        vcov = (n / (n - k_eff)) * (XtX_inv @ meat @ XtX_inv)
    return beta, vcov, resid


def _select_independent_columns(X, tol=1e-10):
    """Return indices of numerically independent columns."""
    X = np.asarray(X, dtype=np.float64)
    n, k = X.shape
    selected = []
    basis = []
    norms = np.sqrt(np.sum(X ** 2, axis=0))
    scale = max(float(np.max(norms)) if norms.size else 0.0, 1.0)
    for j in range(k):
        col = X[:, j].copy()
        if norms[j] <= tol * scale:
            continue
        for q in basis:
            col = col - float(np.dot(col, q)) * q
        nrm = float(np.sqrt(np.dot(col, col)))
        if nrm > tol * max(norms[j], 1.0):
            basis.append(col / nrm)
            selected.append(j)
    return selected


class ModernDIDResult(object):
    """Container shared by the modern DiD estimators."""

    def __init__(self, *, method, att, se, pvalue, ci, alpha, nobs,
                 n_units, detail=None, event_study=None, metadata=None):
        self.method = str(method)
        self.att = float(att)
        self.se = float(se)
        self.pvalue = float(pvalue)
        self.ci = tuple(float(v) for v in ci)
        self.alpha = float(alpha)
        self.nobs = int(nobs)
        self.n_units = int(n_units)
        self.detail = list(detail or [])
        self.event_study = list(event_study or [])
        self.metadata = dict(metadata or {})

    @property
    def estimate(self):
        return self.att

    def summary(self, digits=4):
        lines = [
            self.method,
            "Units: %d" % self.n_units,
            "Observations: %d" % self.nobs,
            "ATT: %s" % format_float(self.att, digits),
            "Std. Error: %s" % format_float(self.se, digits),
            "P-value: %s" % format_pvalue(self.pvalue),
            "95%% CI: [%s, %s]" % (
                format_float(self.ci[0], digits),
                format_float(self.ci[1], digits),
            ),
        ]
        if self.event_study:
            lines.append("")
            lines.append("%8s %12s %12s %10s" % ("e", "ATT", "SE", "P>|z|"))
            for row in self.event_study:
                lines.append("%8s %12s %12s %10s" % (
                    row.get("relative_time", row.get("time", "")),
                    format_float(row.get("att", float("nan")), digits),
                    format_float(row.get("se", float("nan")), digits),
                    format_pvalue(row.get("pvalue", float("nan"))),
                ))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "att": self.att,
            "se": self.se,
            "pvalue": self.pvalue,
            "ci": list(self.ci),
            "alpha": self.alpha,
            "nobs": self.nobs,
            "n_units": self.n_units,
            "detail": [dict(row) for row in self.detail],
            "event_study": [dict(row) for row in self.event_study],
            "metadata": dict(self.metadata),
        }

    def __repr__(self):
        return "ModernDIDResult(method=%r, att=%r, se=%r)" % (
            self.method, self.att, self.se
        )


def _finite_ci(att, se, alpha, use_t=False, df=None):
    if use_t and df is not None and df > 0:
        crit = float(t_ppf(1.0 - alpha / 2.0, df))
    else:
        crit = float(normal_ppf(1.0 - alpha / 2.0))
    if not np.isfinite(se):
        return (float("nan"), float("nan")), float("nan"), crit
    if se <= 0.0:
        pval = 0.0 if att != 0.0 else 1.0
    elif use_t and df is not None and df > 0:
        pval = float(t_two_sided_pvalue(att / se, df))
    else:
        pval = float(two_sided_normal_pvalue(att / se))
    return (att - crit * se, att + crit * se), pval, crit


def did_imputation(y, entity, time, cohort, *, covariates=None,
                   covariate_names=None, cluster=None, alpha=0.05,
                   horizon=None, autosample=False):
    """Borusyak-Jaravel-Spiess imputation estimator for staggered DiD.

    ``cohort`` gives the first treated period for every row and is zero or
    non-finite for never-treated units. The counterfactual outcome model is
    ``y_it = alpha_i + gamma_t + x_it' beta + eps_it`` fit on observations
    with treatment status zero. Standard errors use the exact BJS linear
    weights and cluster scores, without a small-sample correction, matching
    Stata ``did_imputation`` and R ``didimputation``.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    panel = _prepare_panel(y, entity, time, cohort)
    y_arr = panel["y"]
    u_codes = panel["unit_codes"]
    t_codes = panel["time_codes"]
    n_u = panel["n_units"]
    n_t = panel["times"].size
    n = panel["n"]
    unit_cohort = panel["unit_cohort"]
    times = panel["times"]
    time_vals = times[t_codes]
    g_vals = unit_cohort[u_codes]
    treated = (g_vals > 0.0) & (time_vals >= g_vals)
    untreated = ~treated
    if not np.any(treated):
        raise ValueError("no treated observations found")
    if not np.any(untreated):
        raise ValueError("no untreated observations found")

    Xcov, cov_names = _covariate_matrix(covariates, n, covariate_names)

    clusters_all = _cluster_codes(cluster, panel)
    cluster_rows_all = clusters_all[u_codes]

    if autosample:
        ok_u = np.bincount(u_codes[untreated], minlength=n_u) > 0
        ok_t = np.bincount(t_codes[untreated], minlength=n_t) > 0
        keep = (~treated) | (ok_u[u_codes] & ok_t[t_codes])
        if not np.all(keep):
            y_arr = y_arr[keep]
            u_codes = u_codes[keep]
            t_codes = t_codes[keep]
            g_vals = g_vals[keep]
            time_vals = time_vals[keep]
            cluster_rows_all = cluster_rows_all[keep]
            treated = treated[keep]
            untreated = ~treated
            if Xcov is not None:
                Xcov = Xcov[keep]
            u_codes = np.unique(u_codes, return_inverse=True)[1].astype(np.int64)
            t_codes = np.unique(t_codes, return_inverse=True)[1].astype(np.int64)
            n_u = int(u_codes.max()) + 1 if u_codes.size else 0
            n_t = int(t_codes.max()) + 1 if t_codes.size else 0
            n = y_arr.size
            if not np.any(treated):
                raise ValueError("no treated observations remain after autosample")

    # Feasibility checks after optional autosample filtering.
    if not autosample:
        bad_units = np.unique(u_codes[treated][np.bincount(
            u_codes[untreated], minlength=n_u)[u_codes[treated]] == 0])
        bad_times = np.unique(t_codes[treated][np.bincount(
            t_codes[untreated], minlength=n_t)[t_codes[treated]] == 0])
        if bad_units.size or bad_times.size:
            raise ValueError(
                "treated observations without an untreated row in the same "
                "unit or period cannot be imputed; pass autosample=True to "
                "drop them"
            )
    if np.any(np.bincount(u_codes[untreated], minlength=n_u)[u_codes[treated]] == 0):
        raise ValueError("treated unit has no untreated observation")
    if np.any(np.bincount(t_codes[untreated], minlength=n_t)[t_codes[treated]] == 0):
        raise ValueError("treated period has no untreated observation")

    proj = _TwoWayProjection(u_codes[untreated], t_codes[untreated], n_u, n_t)
    if Xcov is None:
        # Fit y0 = a_i + b_t on untreated rows.
        Fu = np.zeros((n_u, 1), dtype=np.float64)
        Ft = np.zeros((n_t, 1), dtype=np.float64)
        np.add.at(Fu, u_codes[untreated], y_arr[untreated, None])
        np.add.at(Ft, t_codes[untreated], y_arr[untreated, None])
        a, b = proj.coefficients(Fu, Ft)
        fitted_all = a[u_codes, 0] + b[t_codes, 0]
        design_extra = None
    else:
        # Partial out two-way fixed effects from covariates and outcome on
        # the untreated sample, then add additive covariates.
        X_unt = Xcov[untreated]
        X_dm = proj.demean(X_unt)
        y_dm = proj.demean(y_arr[untreated])
        if X_dm.ndim == 1:
            X_dm = X_dm.reshape(-1, 1)
        sel = _select_independent_columns(X_dm)
        if len(sel) != X_dm.shape[1]:
            raise ValueError("covariates are collinear with the fixed effects")
        coef_x = np.linalg.lstsq(X_dm, y_dm, rcond=None)[0]
        # Residualized outcome has zero FE fit; add FE fit from residualized y.
        y_resid = y_dm - X_dm @ coef_x
        # Estimate FE on y - X beta over untreated rows.
        Fu = np.zeros((n_u, 1), dtype=np.float64)
        Ft = np.zeros((n_t, 1), dtype=np.float64)
        y_adj = y_arr[untreated] - X_unt @ coef_x
        np.add.at(Fu, u_codes[untreated], y_adj[:, None])
        np.add.at(Ft, t_codes[untreated], y_adj[:, None])
        a, b = proj.coefficients(Fu, Ft)
        fitted_all = a[u_codes, 0] + b[t_codes, 0] + Xcov @ coef_x
        design_extra = coef_x

    tau_hat = y_arr - fitted_all
    n_treated = int(np.sum(treated))
    weights_treated = np.zeros(n, dtype=np.float64)
    weights_treated[treated] = 1.0 / float(n_treated)
    att = float(np.sum(tau_hat[treated]) / n_treated)
    adj = tau_hat
    cluster_rows = cluster_rows_all

    def _bjs_se(target_weights):
        w = np.asarray(target_weights, dtype=np.float64)
        # Group moments of the treated target weights through the Y(0)
        # fixed-effect block.
        Fu = np.zeros((n_u, 1), dtype=np.float64)
        Ft = np.zeros((n_t, 1), dtype=np.float64)
        np.add.at(Fu, u_codes[treated], w[treated, None])
        np.add.at(Ft, t_codes[treated], w[treated, None])
        a_w, b_w = proj.coefficients(Fu, Ft)
        fe_projection_all = a_w[u_codes, 0] + b_w[t_codes, 0]
        if Xcov is None:
            projection_all = fe_projection_all
        else:
            X_unt = Xcov[untreated]
            X_dm = proj.demean(X_unt)
            if X_dm.ndim == 1:
                X_dm = X_dm.reshape(-1, 1)
            # Normal equations for the covariate block after eliminating FE.
            rhs_x = Xcov.T @ w - X_unt.T @ fe_projection_all[untreated]
            gram = X_dm.T @ X_dm
            beta_w = np.linalg.lstsq(gram, rhs_x, rcond=None)[0]
            xbeta_unt = X_unt @ beta_w
            r2_u = np.zeros((n_u, 1), dtype=np.float64)
            r2_t = np.zeros((n_t, 1), dtype=np.float64)
            np.add.at(r2_u, u_codes[untreated], xbeta_unt[:, None])
            np.add.at(r2_t, t_codes[untreated], xbeta_unt[:, None])
            a2, b2 = proj.coefficients(Fu - r2_u, Ft - r2_t)
            projection_all = (
                a2[u_codes, 0] + b2[t_codes, 0] + Xcov @ beta_w
            )
        v = np.zeros(n, dtype=np.float64)
        v[treated] = w[treated]
        v[untreated] = -projection_all[untreated]
        delta = adj.copy()
        if np.any(treated):
            g_t = g_vals[treated]
            rel_t = time_vals[treated] - g_t
            v2 = v[treated] ** 2
            # Group by (cohort, relative time) and compute v^2 weighted means.
            keys = np.column_stack([g_t.astype(np.float64), rel_t.astype(np.float64)])
            _, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = inv.ravel()
            n_blocks = int(inv.max()) + 1 if inv.size else 0
            num = np.bincount(inv, weights=v2 * adj[treated], minlength=n_blocks)
            den = np.bincount(inv, weights=v2, minlength=n_blocks)
            cell_mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            delta[treated] = adj[treated] - cell_mean[inv]
        scores = v * delta
        cluster_codes, _ = _factorize(cluster_rows)
        cluster_scores = np.zeros(int(cluster_codes.max()) + 1, dtype=np.float64)
        np.add.at(cluster_scores, cluster_codes, scores)
        return float(np.sqrt(np.sum(cluster_scores ** 2)))

    se = _bjs_se(weights_treated)
    ci, pvalue, _ = _finite_ci(att, se, alpha)

    event_rows = []
    if horizon is not None:
        hs = [int(h) for h in horizon]
        rel_all = np.full(n, np.nan, dtype=np.float64)
        rel_all[treated] = np.round(time_vals[treated] - g_vals[treated])
        for h in hs:
            mask = treated & (rel_all == h)
            nh = int(np.sum(mask))
            if nh == 0:
                continue
            w_h = np.zeros(n, dtype=np.float64)
            w_h[mask] = 1.0 / float(nh)
            att_h = float(np.sum(tau_hat[mask]) / nh)
            se_h = _bjs_se(w_h)
            ci_h, p_h, _ = _finite_ci(att_h, se_h, alpha)
            event_rows.append({
                "relative_time": int(h),
                "att": att_h,
                "se": se_h,
                "pvalue": p_h,
                "ci": list(ci_h),
            })

    metadata = {
        "treated_observations": n_treated,
        "untreated_observations": int(np.sum(untreated)),
        "cohorts": sorted(float(g) for g in np.unique(g_vals) if g > 0.0),
        "times": [float(t) for t in np.unique(time_vals)],
        "covariates": list(cov_names),
        "autosample": bool(autosample),
    }
    if design_extra is not None:
        metadata["covariate_coefficients"] = {
            name: float(val) for name, val in zip(cov_names, design_extra)
        }
    return ModernDIDResult(
        method="Borusyak-Jaravel-Spiess imputation DiD",
        att=att,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        nobs=n,
        n_units=n_u,
        detail=event_rows,
        event_study=event_rows,
        metadata=metadata,
    )


def wooldridge_did(y, entity, time, cohort, *, covariates=None,
                   covariate_names=None, cluster=None, alpha=0.05):
    """Wooldridge extended TWFE estimator with cohort-by-period saturation.

    Each treated cohort has one coefficient per period except the reference
    period relative time -1, with unit and period fixed effects absorbed.
    Cohort ATT aggregates post-treatment cells by treated observation counts,
    and the overall ATT weights cohort ATTs by cohort size. At least one
    never-treated unit is required, matching the never-treated comparison
    design of ``etwfe``.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    panel = _prepare_panel(y, entity, time, cohort)
    y_arr = panel["y"]
    u_codes = panel["unit_codes"]
    t_codes = panel["time_codes"]
    unit_cohort = panel["unit_cohort"]
    n_u = panel["n_units"]
    n_t = panel["times"].size
    n = panel["n"]
    times = panel["times"]
    if not np.any(unit_cohort == 0.0):
        raise ValueError(
            "wooldridge_did requires at least one never-treated unit"
        )
    cohorts = sorted(float(g) for g in np.unique(unit_cohort) if g > 0.0)
    if not cohorts:
        raise ValueError("no treated cohorts found")
    time_vals = times[t_codes]
    g_vals = unit_cohort[u_codes]

    Xcov, cov_names = _covariate_matrix(covariates, n, covariate_names)
    proj = _TwoWayProjection(u_codes, t_codes, n_u, n_t)
    y_dm = proj.demean(y_arr)

    event_meta = []
    event_cols = []
    for g in cohorts:
        for idx_t, t_val in enumerate(times):
            rel = int(round(float(t_val - g)))
            if rel == -1:
                continue
            col = ((g_vals == g) & (t_codes == idx_t)).astype(np.float64)
            event_cols.append(col)
            event_meta.append((int(round(g)), rel))
    if not event_cols:
        raise ValueError("no cohort-period cells could be constructed")
    event_mat = np.column_stack(event_cols)
    event_mat_dm = proj.demean(event_mat)
    if event_mat_dm.ndim == 1:
        event_mat_dm = event_mat_dm.reshape(-1, 1)

    blocks = [event_mat_dm]
    if Xcov is not None:
        cov_dm = proj.demean(Xcov)
        if cov_dm.ndim == 1:
            cov_dm = cov_dm.reshape(-1, 1)
        blocks.append(cov_dm)
    X_dm = np.column_stack(blocks)
    selected = _select_independent_columns(X_dm)
    if not selected:
        raise ValueError("saturated regression design has no identified columns")
    selected_event = [j for j in selected if j < event_mat.shape[1]]
    # Drop rows with non-finite outcomes or regressors.
    finite_rows = np.isfinite(y_dm) & np.all(np.isfinite(X_dm), axis=1)
    if not np.any(finite_rows):
        raise ValueError("no usable rows remain")
    X_fit = X_dm[finite_rows][:, selected]
    y_fit = y_dm[finite_rows]

    clusters = _cluster_codes(cluster, panel)
    cluster_rows = clusters[u_codes[finite_rows]]
    k_fe = _fe_dof_not_nested({
        "unit_codes": u_codes[finite_rows],
        "n_units": n_u,
        "time_codes": t_codes[finite_rows],
        "times": times,
    }, cluster_rows)
    dof_k = len(selected) + k_fe
    beta_sel, vcov_sel, _ = _ols_cluster(
        X_fit, y_fit, cluster_rows=cluster_rows, dof_k=dof_k
    )
    n_obs = int(np.sum(finite_rows))
    df_resid = max(n_obs - dof_k, 1)

    # Map design positions to selected coefficient positions.
    pos_map = {}
    for s_idx, col_idx in enumerate(selected):
        pos_map[col_idx] = s_idx
    n_event = event_mat.shape[1]
    event_rows = []
    for j, (g_int, rel) in enumerate(event_meta):
        est = float(beta_sel[pos_map[j]]) if j in pos_map else float("nan")
        se_j = (
            float(math.sqrt(max(vcov_sel[pos_map[j], pos_map[j]], 0.0)))
            if j in pos_map else float("nan")
        )
        ci_j, p_j, _ = _finite_ci(est, se_j, alpha, use_t=True, df=df_resid)
        n_treated_obs_j = int(np.sum(
            (g_vals == float(g_int)) & (time_vals == g_int + rel)
            & (time_vals >= float(g_int))
        ))
        event_rows.append({
            "cohort": int(g_int),
            "relative_time": int(rel),
            "att": est,
            "se": se_j,
            "pvalue": p_j,
            "ci": list(ci_j),
            "n_treated_obs": n_treated_obs_j,
        })

    cohort_details = []
    cohort_att_vec = []
    cohort_c_vecs = []
    cohort_covs = []
    sizes = []
    for g in cohorts:
        g_int = int(round(g))
        cells = [row for row in event_rows
                 if row["cohort"] == g_int and row["relative_time"] >= 0
                 and j_selected(row, event_meta, pos_map)]
        if not cells:
            raise ValueError("cohort %d has no identified post-treatment cells" % g_int)
        weights_raw = np.array([row["n_treated_obs"] for row in cells], dtype=np.float64)
        if weights_raw.sum() <= 0:
            weights_raw = np.ones(len(cells), dtype=np.float64)
        weights_g = weights_raw / weights_raw.sum()
        c_vec = np.zeros(len(selected), dtype=np.float64)
        for w, row in zip(weights_g, cells):
            j = event_meta.index((g_int, row["relative_time"]))
            if j in pos_map:
                c_vec[pos_map[j]] += w
        att_g = float(c_vec @ beta_sel)
        se_g = float(math.sqrt(max(c_vec @ vcov_sel @ c_vec, 0.0)))
        ci_g, p_g, _ = _finite_ci(att_g, se_g, alpha, use_t=True, df=df_resid)
        cohort_c_vecs.append(c_vec)
        cohort_att_vec.append(att_g)
        sizes.append(float(np.sum(g_vals == g)))
        cohort_details.append({
            "cohort": g_int,
            "att": att_g,
            "se": se_g,
            "pvalue": p_g,
            "ci": list(ci_g),
            "n_obs": int(np.sum(g_vals == g)),
            "n_treated_obs": int(weights_raw.sum()) if np.isfinite(weights_raw.sum()) else 0,
        })
    sizes = np.asarray(sizes, dtype=np.float64)
    weights_cohort = sizes / sizes.sum() if sizes.sum() > 0 else np.full(len(sizes), 1.0 / len(sizes))
    att_overall = float(np.sum(weights_cohort * np.asarray(cohort_att_vec)))
    c_overall = np.zeros(len(selected), dtype=np.float64)
    for w, c_vec in zip(weights_cohort, cohort_c_vecs):
        c_overall += w * c_vec
    se_overall = float(math.sqrt(max(c_overall @ vcov_sel @ c_overall, 0.0)))
    ci, pvalue, _ = _finite_ci(att_overall, se_overall, alpha, use_t=True, df=df_resid)

    return ModernDIDResult(
        method="Wooldridge extended two-way fixed effects",
        att=att_overall,
        se=se_overall,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        nobs=n_obs,
        n_units=n_u,
        detail=cohort_details,
        event_study=event_rows,
        metadata={
            "cohorts": [int(round(g)) for g in cohorts],
            "cohort_weights": {
                int(round(g)): float(w) for g, w in zip(cohorts, weights_cohort)
            },
            "dropped_event_cells": [
                event_meta[j] for j in range(n_event) if j not in pos_map
            ],
            "covariates": list(cov_names),
            "df_resid": df_resid,
            "vcov": vcov_sel.tolist(),
            "selected_event_positions": selected_event,
        },
    )


def j_selected(row, event_meta, pos_map):
    """Whether an event row was identified in the saturated design."""
    key = (int(row["cohort"]), int(row["relative_time"]))
    try:
        j = event_meta.index(key)
    except ValueError:
        return False
    return j in pos_map


def did_multiplegt(y, treatment, entity, time, *, cluster=None,
                   n_boot=100, seed=None, alpha=0.05):
    """de Chaisemartin-D'Haultfoeuille DID_M estimator.

    The treatment may switch on and off and may be discrete. For every
    consecutive period pair, switchers are compared with stayers sharing
    their baseline treatment level; switchers are signed by the direction
    of change and cells are weighted by the absolute treatment change.
    Standard errors use a cluster bootstrap that resamples whole clusters,
    relabels units within each draw, and matches the bootstrap convention of
    Stata ``did_multiplegt_old`` and R ``DIDmultiplegt``.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    y_arr = as_float_1d(y, "y")
    treat = as_float_1d(treatment, "treatment")
    n = y_arr.size
    if treat.size != n:
        raise ValueError("y and treatment must have the same length")
    ent_raw = np.asarray(entity)
    t_arr = as_float_1d(time, "time")
    if ent_raw.ndim != 1 or ent_raw.shape[0] != n or t_arr.size != n:
        raise ValueError("entity and time must have one entry per observation")
    ok = np.isfinite(y_arr) & np.isfinite(treat) & np.isfinite(t_arr)
    if not np.all(ok):
        y_arr = y_arr[ok]
        treat = treat[ok]
        ent_raw = ent_raw[ok]
        t_arr = t_arr[ok]
        n = y_arr.size
    if n == 0:
        raise ValueError("no finite observations remain")
    u_codes, unit_index = _factorize(ent_raw)
    times = np.unique(t_arr)
    if times.size < 2:
        raise ValueError("time must contain at least two periods")
    t_codes = np.searchsorted(times, t_arr)
    key = u_codes.astype(np.int64) * int(times.size) + t_codes.astype(np.int64)
    if np.unique(key).size != key.size:
        raise ValueError("panel contains duplicate unit-time rows")

    cluster_raw = None
    if cluster is not None:
        carr = np.asarray(cluster)
        if carr.ndim != 1:
            raise ValueError("cluster must be one-dimensional")
        if carr.shape[0] == n:
            # Cluster must be constant within entity.
            cmap = {}
            vals = []
            for i in range(n):
                c = carr[i]
                u = int(u_codes[i])
                if u in cmap and cmap[u] != c:
                    raise ValueError("cluster must be constant within entity")
                cmap[u] = c
            cluster_raw = np.array([cmap[int(u_codes[i])] for i in range(n)])
        elif carr.shape[0] == unit_index.size:
            cluster_raw = carr[u_codes]
        else:
            raise ValueError("cluster must have one entry per unit or observation")
    else:
        cluster_raw = unit_index[u_codes]
    cluster_unit_codes, cluster_unit_vals = _factorize(
        np.array([cluster_raw[np.where(u_codes == u)[0][0]]
                  for u in np.unique(u_codes)])
    )
    # Units absent from the sample receive distinct unused cluster codes.
    full_unit_cluster = np.full(unit_index.size, -1, dtype=np.int64)
    present_units = np.unique(u_codes)
    for pos, u in enumerate(present_units):
        full_unit_cluster[int(u)] = int(cluster_unit_codes[pos])

    def _point(ucodes, tvals):
        # Build lookup by (unit, time).
        period_vals = np.unique(tvals)
        unit_pos = {}
        cells = []
        total_switchers = 0
        for idx in range(1, period_vals.size):
            t_prev = period_vals[idx - 1]
            t_curr = period_vals[idx]
            # rows for t_prev and t_curr
            rows_prev = np.where(tvals == t_prev)[0]
            rows_curr = np.where(tvals == t_curr)[0]
            prev_by_u = {int(ucodes[r]): r for r in rows_prev}
            curr_by_u = {int(ucodes[r]): r for r in rows_curr}
            common = sorted(set(prev_by_u) & set(curr_by_u))
            if not common:
                continue
            prev_r = np.array([prev_by_u[u] for u in common], dtype=np.int64)
            curr_r = np.array([curr_by_u[u] for u in common], dtype=np.int64)
            d_prev = treat[prev_r]
            d_curr = treat[curr_r]
            dy = y_arr[curr_r] - y_arr[prev_r]
            switched = d_curr != d_prev
            for base in np.unique(d_prev):
                in_base = d_prev == base
                sw = in_base & switched
                st = in_base & ~switched
                n_sw = int(np.sum(sw))
                if n_sw == 0 or not np.any(st):
                    continue
                dd = d_curr[sw] - base
                sgn = np.sign(dd)
                abs_change = float(np.sum(np.abs(dd)))
                if abs_change <= 0.0:
                    continue
                did_gt = float(np.sum(sgn * (dy[sw] - np.mean(dy[st]))) / abs_change)
                if np.all(sgn > 0):
                    direction = "on"
                elif np.all(sgn < 0):
                    direction = "off"
                else:
                    direction = "mixed"
                cells.append({
                    "time": float(t_curr),
                    "time_prev": float(t_prev),
                    "baseline_treatment": float(base),
                    "n_switchers": n_sw,
                    "n_stayers": int(np.sum(st)),
                    "did_gt": did_gt,
                    "direction": direction,
                    "treatment_change": abs_change,
                })
                total_switchers += n_sw
        if total_switchers == 0 or not cells:
            return float("nan"), cells, 0
        total_change = sum(c["treatment_change"] for c in cells)
        if total_change <= 0:
            return float("nan"), cells, total_switchers
        did_m = sum(c["did_gt"] * c["treatment_change"] / total_change for c in cells)
        return float(did_m), cells, total_switchers

    did_m, cells, total_switchers = _point(u_codes, t_arr)
    n_boot = int(n_boot)
    if n_boot < 0:
        raise ValueError("n_boot must be non-negative")
    boot_draws = np.full(n_boot, np.nan, dtype=np.float64)
    if n_boot > 0 and np.isfinite(did_m):
        rng = np.random.default_rng(seed)
        n_clusters = int(cluster_unit_codes.max()) + 1
        # Map rows to cluster unit codes via units.
        row_cluster = full_unit_cluster[u_codes]
        rows_by_cluster = [np.where(row_cluster == c)[0] for c in range(n_clusters)]
        for b in range(n_boot):
            sampled = rng.choice(np.arange(n_clusters), size=n_clusters, replace=True)
            boot_y = []
            boot_t = []
            boot_d = []
            boot_u = []
            relabel = 0
            for c in sampled:
                rows = rows_by_cluster[int(c)]
                if rows.size == 0:
                    continue
                boot_y.append(y_arr[rows])
                boot_t.append(t_arr[rows])
                boot_d.append(treat[rows])
                boot_u.append(u_codes[rows] * 1000003 + relabel)
                relabel += 1
            if not boot_y:
                continue
            b_y = np.concatenate(boot_y)
            b_t = np.concatenate(boot_t)
            b_d = np.concatenate(boot_d)
            b_u = np.concatenate(boot_u)
            # Use a closure over the bootstrap sample instead of mutating
            # module-level arrays.
            saved_y, saved_treat = y_arr, treat
            try:
                y_arr = b_y
                treat = b_d
                est_b, _, _ = _point(b_u, b_t)
                boot_draws[b] = est_b
            finally:
                y_arr, treat = saved_y, saved_treat
        se = float(np.nanstd(boot_draws, ddof=1)) if n_boot > 1 else float("nan")
    else:
        se = float("nan")
    ci, pvalue, _ = _finite_ci(did_m, se, alpha)
    return ModernDIDResult(
        method="de Chaisemartin-D'Haultfoeuille DID_M",
        att=did_m,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        nobs=n,
        n_units=unit_index.size,
        detail=cells,
        metadata={
            "n_switching_cells": len(cells),
            "n_switchers": int(total_switchers),
            "n_boot": n_boot,
            "seed": seed,
            "cluster": "unit" if cluster is None else "supplied",
            "bootstrap_draws": boot_draws.tolist(),
        },
    )


def did_m(y, treatment, entity, time, **kwargs):
    """Short alias for :func:`did_multiplegt`."""
    return did_multiplegt(y, treatment, entity, time, **kwargs)


def stacked_did(y, entity, time, cohort, *, window=(-5, 5),
                covariates=None, covariate_names=None, cluster=None,
                never_treated_only=True, spec="event_study",
                aggregation="event_time", alpha=0.05):
    """Stacked difference-in-differences estimator of Cengiz et al. (2019).

    One sub-experiment is built for each treated cohort over the requested
    event window, using never-treated units as controls by default or
    units whose first treatment lies after the window when
    ``never_treated_only`` is false. Unit-by-stack and period-by-stack fixed
    effects are absorbed, event time -1 is the reference, and standard errors
    cluster on the original unit by default.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    spec_key = str(spec).strip().lower()
    if spec_key not in ("event_study", "pooled"):
        raise ValueError("spec must be 'event_study' or 'pooled'")
    agg_key = str(aggregation).strip().lower()
    if agg_key not in ("event_time", "treated_obs"):
        raise ValueError("aggregation must be 'event_time' or 'treated_obs'")
    if spec_key == "pooled" and agg_key != "event_time":
        raise ValueError("aggregation only applies to spec='event_study'")
    lo, hi = [int(round(float(v))) for v in window]
    if lo >= 0 or hi < 0:
        raise ValueError("window must include negative and non-negative relative times")
    panel = _prepare_panel(y, entity, time, cohort)
    y_arr = panel["y"]
    u_codes = panel["unit_codes"]
    t_codes = panel["time_codes"]
    unit_cohort = panel["unit_cohort"]
    times = panel["times"]
    n_u = panel["n_units"]
    n = panel["n"]
    time_vals = times[t_codes]
    g_vals = unit_cohort[u_codes]
    if not np.any(unit_cohort == 0.0) and never_treated_only:
        raise ValueError(
            "stacked_did with never_treated_only=True requires never-treated units"
        )
    cohorts = sorted(float(g) for g in np.unique(unit_cohort) if g > 0.0)
    if not cohorts:
        raise ValueError("no treated cohorts found")
    Xcov, cov_names = _covariate_matrix(covariates, n, covariate_names)
    clusters_unit = _cluster_codes(cluster, panel)

    stack_units = []
    stack_times = []
    stack_ranges = []
    for g in cohorts:
        g_int = int(round(g))
        # Relative time -1 must be an observed period to serve as reference.
        if (g_int - 1) not in set(int(round(t)) for t in times):
            continue
        t_mask = (time_vals >= g + lo) & (time_vals <= g + hi)
        treated_units = unit_cohort == g
        if never_treated_only:
            control_units = unit_cohort == 0.0
        else:
            control_units = (unit_cohort == 0.0) | (unit_cohort > g + hi)
        unit_mask = treated_units | control_units
        rows = np.where(t_mask & unit_mask[u_codes])[0]
        if rows.size == 0:
            continue
        if not np.any(treated_units[u_codes[rows]]):
            continue
        if not np.any(control_units[u_codes[rows]]):
            continue
        stack_ranges.append((int(len(stack_units)), int(len(stack_units) + rows.size), g_int, rows))
        stack_units.append(u_codes[rows])
        stack_times.append(t_codes[rows])
    if not stack_units:
        raise ValueError("no valid sub-experiments could be constructed")

    orig_rows = np.concatenate([entry[3] for entry in stack_ranges])
    stack_id = np.concatenate([
        np.full(entry[3].size, idx, dtype=np.int64)
        for idx, entry in enumerate(stack_ranges)
    ])
    su_codes = np.concatenate(stack_units)
    st_codes = np.concatenate(stack_times)
    # Build compact codes for stack x unit and stack x time.
    su_key = stack_id * n_u + su_codes
    st_key = stack_id * times.size + st_codes
    su_compact, su_index = _factorize(su_key)
    st_compact, st_index = _factorize(st_key)
    n_su = su_index.size
    n_st = st_index.size
    stack_g = np.array([entry[2] for entry in stack_ranges], dtype=np.float64)
    rel = time_vals[orig_rows] - stack_g[stack_id]
    treated_unit = (unit_cohort[u_codes[orig_rows]] == stack_g[stack_id]).astype(np.float64)
    cluster_rows = clusters_unit[u_codes[orig_rows]]
    y_stack = y_arr[orig_rows]

    rel_times = sorted(int(round(v)) for v in np.unique(rel))
    if spec_key == "pooled":
        D_mat = ((treated_unit == 1.0) & (rel >= 0)).astype(np.float64)[:, None]
        col_labels = ["treat_post"]
        rel_est = []
    else:
        rel_est = [k for k in rel_times if k != -1]
        if not rel_est:
            raise ValueError("not enough relative time periods for estimation")
        D_cols = []
        for k in rel_est:
            D_cols.append(((treated_unit == 1.0) & (rel == k)).astype(np.float64))
        D_mat = np.column_stack(D_cols)
        col_labels = ["rel_%d" % k for k in rel_est]

    proj = _TwoWayProjection(su_compact, st_compact, n_su, n_st)
    y_dm = proj.demean(y_stack)
    D_dm = proj.demean(D_mat)
    if D_dm.ndim == 1:
        D_dm = D_dm.reshape(-1, 1)
    blocks = [D_dm]
    if Xcov is not None:
        X_dm = proj.demean(Xcov[orig_rows])
        if X_dm.ndim == 1:
            X_dm = X_dm.reshape(-1, 1)
        blocks.append(X_dm)
    X_dm = np.column_stack(blocks)
    finite_rows = np.isfinite(y_dm) & np.all(np.isfinite(X_dm), axis=1)
    selected = _select_independent_columns(X_dm[finite_rows])
    if not selected:
        raise ValueError("stacked regression has no identified columns")
    X_fit = X_dm[finite_rows][:, selected]
    y_fit = y_dm[finite_rows]
    cluster_fit = cluster_rows[finite_rows]

    # Count absorbed FE not nested in the cluster variable.
    sel_df = {
        "unit_codes": su_compact[finite_rows],
        "n_units": n_su,
        "time_codes": st_compact[finite_rows],
        "times": np.arange(n_st),
    }
    k_fe = _fe_dof_not_nested(sel_df, cluster_fit)
    dof_k = len(selected) + k_fe
    beta_sel, vcov_sel, _ = _ols_cluster(
        X_fit, y_fit, cluster_rows=cluster_fit, dof_k=dof_k
    )
    n_stack = int(np.sum(finite_rows))
    pos_map = {col_idx: s_idx for s_idx, col_idx in enumerate(selected)}
    n_events = D_mat.shape[1]
    dropped_terms = []
    if spec_key == "event_study":
        dropped_terms = [
            int(rel_est[j]) for j in range(n_events) if j not in pos_map
        ]
    event_rows = []
    if spec_key == "event_study":
        event_rows.append({
            "relative_time": -1, "att": 0.0, "se": 0.0,
            "ci_lower": 0.0, "ci_upper": 0.0, "pvalue": float("nan"),
        })
    for j in range(n_events):
        if spec_key == "pooled":
            label = 0
        else:
            label = int(rel_est[j])
        if j not in pos_map:
            est = float("nan")
            se_j = float("nan")
            ci_j = (float("nan"), float("nan"))
            p_j = float("nan")
        else:
            est = float(beta_sel[pos_map[j]])
            se_j = float(math.sqrt(max(vcov_sel[pos_map[j], pos_map[j]], 0.0)))
            ci_j, p_j, _ = _finite_ci(est, se_j, alpha)
        event_rows.append({
            "relative_time": label,
            "att": est,
            "se": se_j,
            "ci_lower": ci_j[0],
            "ci_upper": ci_j[1],
            "pvalue": p_j,
        })

    if spec_key == "pooled":
        if 0 not in pos_map:
            raise ValueError("pooled treatment-post coefficient is not identified")
        att = float(beta_sel[pos_map[0]])
        se = float(math.sqrt(max(vcov_sel[pos_map[0], pos_map[0]], 0.0)))
        ci, pvalue, _ = _finite_ci(att, se, alpha)
    else:
        post_ks = [k for k in rel_est if k >= 0 and rel_est.index(k) in pos_map]
        if not post_ks:
            raise ValueError("window contains no identified post-treatment event time")
        c_vec = np.zeros(len(selected), dtype=np.float64)
        if agg_key == "treated_obs":
            masses = []
            for k in post_ks:
                masses.append(float(np.sum(
                    (rel[finite_rows] == k) & (treated_unit[finite_rows] == 1.0)
                )))
            mass_sum = sum(masses)
            if mass_sum <= 0:
                raise ValueError("no treated observations at identified post horizons")
            weights_post = np.array(masses, dtype=np.float64) / mass_sum
        else:
            weights_post = np.full(len(post_ks), 1.0 / len(post_ks), dtype=np.float64)
        for w, k in zip(weights_post, post_ks):
            j = rel_est.index(k)
            if j in pos_map:
                c_vec[pos_map[j]] += w
        att = float(c_vec @ beta_sel)
        se = float(math.sqrt(max(c_vec @ vcov_sel @ c_vec, 0.0)))
        ci, pvalue, _ = _finite_ci(att, se, alpha)

    return ModernDIDResult(
        method="Stacked difference-in-differences",
        att=att,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        nobs=n_stack,
        n_units=n_u,
        detail=event_rows if spec_key == "event_study" else [], 
        event_study=event_rows if spec_key == "event_study" else [],
        metadata={
            "spec": spec_key,
            "aggregation": agg_key if spec_key == "event_study" else None,
            "window": [lo, hi],
            "never_treated_only": bool(never_treated_only),
            "cohorts": [entry[2] for entry in stack_ranges],
            "dropped_terms": dropped_terms,
            "covariates": list(cov_names),
            "n_stacked_rows": len(orig_rows),
            "n_estimation_rows": n_stack,
            "vcov": vcov_sel.tolist(),
        },
    )


def _logit_fit(d, X, w):
    """Weighted logit maximum likelihood by damped Newton iterations."""
    n, k = X.shape
    beta = np.zeros(k, dtype=np.float64)
    # Start from a constant term when an intercept column is present.
    for _ in range(100):
        lin = np.clip(X @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        grad = X.T @ (w * (d - p))
        hess = (X.T * (w * p * (1.0 - p))) @ X
        try:
            step = np.linalg.solve(hess + 1e-12 * np.eye(k), grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hess) @ grad
        beta_new = beta + step
        if np.max(np.abs(step)) <= 1e-10 * (1.0 + np.max(np.abs(beta))):
            beta = beta_new
            break
        beta = beta_new
    lin = np.clip(X @ beta, -35.0, 35.0)
    return beta, 1.0 / (1.0 + np.exp(-lin))


def _ipt_fit(d, X, w):
    """Inverse probability tilting propensity score for the ATT."""
    coef, _ = _logit_fit(d, X, w)

    def objective(g):
        lin = X @ g
        return float(np.sum(w * (d * lin - (1.0 - d) * np.exp(np.clip(lin, -35.0, 35.0)))))

    for _ in range(200):
        lin = X @ coef
        odds = np.exp(np.clip(lin, -35.0, 35.0))
        grad = X.T @ (w * (d - (1.0 - d) * odds))
        hess = (X.T * (w * (1.0 - d) * odds)) @ X
        try:
            step = np.linalg.solve(hess + 1e-12 * np.eye(X.shape[1]), grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hess) @ grad
        base = objective(coef)
        t = 1.0
        while t > 1e-10 and not (objective(coef + t * step) >= base):
            t *= 0.5
        coef = coef + t * step
        if np.max(np.abs(t * step)) <= 1e-11 * (1.0 + np.max(np.abs(coef))):
            break
    lin = X @ coef
    p = 1.0 / (1.0 + np.exp(-np.clip(lin, -35.0, 35.0)))
    return coef, p


def _wls_beta(X, y, w, mask):
    Xw = X[mask] * np.sqrt(w[mask])[:, None]
    yw = y[mask] * np.sqrt(w[mask])
    try:
        return np.linalg.lstsq(Xw, yw, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.linalg.pinv(Xw) @ yw


def drdid(y, treat, time, entity=None, covariates=None, *,
          covariate_names=None, method="imp", alpha=0.05, weights=None,
          cluster=None, pscore_trim=0.995):
    """Sant'Anna-Zhao doubly robust difference-in-differences for a 2x2 panel.

    ``treat`` is the binary group indicator, constant within ``entity``, and
    ``time`` takes exactly two values. Covariates are taken from the
    baseline period. ``method='imp'`` uses inverse probability tilting and
    odds-weighted outcome regression, whose influence function has no
    nuisance-estimation term; ``method='trad'`` uses a weighted logit and
    unweighted control regression. Analytic influence-function standard
    errors match the panel estimators of R ``DRDID``.
    """
    if entity is None:
        return UnsupportedOperation(
            "drdid",
            "repeated cross-section DRDID is not implemented",
            alternatives=["provide entity and use panel DRDID"],
            supported_options=["panel 2x2 design", "method='imp' or 'trad'"],
        )
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    method_key = str(method).strip().lower()
    if method_key not in ("imp", "trad"):
        raise ValueError("method must be 'imp' or 'trad'")
    if not 0.0 < float(pscore_trim) <= 1.0:
        raise ValueError("pscore_trim must lie in (0, 1]")
    y_arr = as_float_1d(y, "y")
    treat_arr = as_float_1d(treat, "treat")
    time_arr = as_float_1d(time, "time")
    n = y_arr.size
    ent_raw = np.asarray(entity)
    if ent_raw.ndim != 1 or ent_raw.shape[0] != n or treat_arr.size != n or time_arr.size != n:
        raise ValueError("y, treat, time and entity must have the same length")
    times = np.unique(time_arr[np.isfinite(time_arr)])
    if times.size != 2:
        raise ValueError("time must take exactly two values")
    t0, t1 = float(times[0]), float(times[1])
    u_codes, unit_index = _factorize(ent_raw)
    pre = {}
    post = {}
    for i in range(n):
        if not (np.isfinite(y_arr[i]) and np.isfinite(treat_arr[i]) and np.isfinite(time_arr[i])):
            continue
        u = int(u_codes[i])
        if time_arr[i] == t0:
            if u in pre:
                raise ValueError("duplicate unit-period rows")
            pre[u] = i
        elif time_arr[i] == t1:
            if u in post:
                raise ValueError("duplicate unit-period rows")
            post[u] = i
    common = sorted(set(pre) & set(post))
    if not common:
        raise ValueError("no complete pre/post unit pairs")
    n_units = len(common)
    pre_idx = np.array([pre[u] for u in common], dtype=np.int64)
    post_idx = np.array([post[u] for u in common], dtype=np.int64)
    d_pre = treat_arr[pre_idx]
    d_post = treat_arr[post_idx]
    if not np.all(d_pre == d_post):
        raise ValueError("treat must be constant within entity over the two periods")
    if not np.all((d_pre == 0.0) | (d_pre == 1.0)):
        raise ValueError("treat must be binary 0/1")
    D = d_pre.astype(np.float64)
    dy = y_arr[post_idx] - y_arr[pre_idx]
    X_extra, cov_names = _covariate_matrix(covariates, n, covariate_names)
    if X_extra is None:
        X = np.ones((n_units, 1), dtype=np.float64)
    else:
        X_extra_unit = X_extra[pre_idx]
        X = np.column_stack([np.ones(n_units), X_extra_unit])
    if weights is None:
        w_unit = np.ones(n_units, dtype=np.float64)
    else:
        warr = as_float_1d(weights, "weights")
        if warr.size == n:
            w_unit = warr[pre_idx]
        elif warr.size == n_units:
            w_unit = warr
        else:
            raise ValueError("weights must have one entry per row or per unit")
        if np.any(w_unit < 0.0) or not np.any(w_unit > 0.0):
            raise ValueError("weights must be non-negative with positive mass")
    w_unit = w_unit / np.mean(w_unit)
    if not np.any(D == 1.0) or not np.any(D == 0.0):
        raise ValueError("both treated and comparison units are required")

    if method_key == "imp":
        coef_ps, p_raw = _ipt_fit(D, X, w_unit)
        odds = np.exp(np.clip(X @ coef_ps, -35.0, 35.0))
        pscore = p_raw
        keep = ~((D == 0.0) & (pscore >= float(pscore_trim)))
        coef_y = _wls_beta(X, dy, w_unit * odds, (D == 0.0) & keep)
        resid = dy - X @ coef_y
        a1 = w_unit * D
        a0 = w_unit * (1.0 - D) * odds * keep
    else:
        coef_ps, pscore = _logit_fit(D, X, w_unit)
        pscore = np.minimum(pscore, 1.0 - 1e-6)
        keep = ~((D == 0.0) & (pscore >= float(pscore_trim)))
        coef_y = _wls_beta(X, dy, w_unit, D == 0.0)
        resid = dy - X @ coef_y
        a1 = w_unit * D
        with np.errstate(divide="ignore", invalid="ignore"):
            odds = np.where(pscore < 1.0, pscore / (1.0 - pscore), np.inf)
        a0 = w_unit * (1.0 - D) * odds * keep
    mean_a1 = float(np.mean(a1))
    mean_a0 = float(np.mean(a0))
    if mean_a1 <= 0.0 or not np.isfinite(mean_a0) or mean_a0 <= 0.0:
        raise ValueError("propensity-score overlap is insufficient for DRDID")
    theta1 = float(np.sum(a1 * resid) / np.sum(a1))
    theta0 = float(np.sum(a0 * resid) / np.sum(a0))
    att = theta1 - theta0
    if method_key == "imp":
        psi1 = (a1 / mean_a1) * (resid - theta1)
        psi0 = (a0 / mean_a0) * (resid - theta0)
        influence = psi1 - psi0
    else:
        # Traditional panel DRDID keeps the nuisance-estimation terms of the
        # weighted logit and control outcome regression in its influence
        # function, matching the analytic standard error of DRDID::drdid_panel.
        w_treat = w_unit * D
        w_cont = w_unit * (1.0 - D) * odds * keep
        eta_treat = float(np.sum(w_treat * resid) / np.sum(w_treat))
        eta_cont = float(np.sum(w_cont * resid) / np.sum(w_cont))
        weights_ols = w_unit * (1.0 - D)
        xpx = (X * weights_ols[:, None]).T @ X / n_units
        asy_wols = ((weights_ols * resid)[:, None] * X) @ np.linalg.inv(xpx)
        score_ps = (w_unit * (D - pscore))[:, None] * X
        w_ps = w_unit * pscore * (1.0 - pscore)
        hessian_ps = np.linalg.inv((X * w_ps[:, None]).T @ X) * n_units
        asy_ps = score_ps @ hessian_ps
        inf_treat_1 = w_treat * (resid - eta_treat)
        m1 = np.mean(w_treat[:, None] * X, axis=0)
        inf_treat = (inf_treat_1 - asy_wols @ m1) / np.mean(w_treat)
        inf_cont_1 = w_cont * (resid - eta_cont)
        m2 = np.mean(w_cont[:, None] * (resid - eta_cont)[:, None] * X, axis=0)
        m3 = np.mean(w_cont[:, None] * X, axis=0)
        inf_cont = (inf_cont_1 + asy_ps @ m2 - asy_wols @ m3) / np.mean(w_cont)
        influence = inf_treat - inf_cont
    if cluster is not None:
        carr = np.asarray(cluster)
        if carr.ndim != 1:
            raise ValueError("cluster must be one-dimensional")
        if carr.size == n:
            units_cluster = np.array([carr[pre[u]] for u in common])
        elif carr.size == n_units:
            units_cluster = carr
        else:
            raise ValueError("cluster must have one entry per row or per unit")
        codes, vals = _factorize(units_cluster)
        sums = np.zeros(vals.size, dtype=np.float64)
        np.add.at(sums, codes, influence)
        se = float(np.sqrt(np.sum((sums - np.mean(sums)) ** 2)) / n_units)
    else:
        centered = influence - np.mean(influence)
        se = float(np.sqrt(np.sum(centered ** 2)) / n_units)
    ci, pvalue, _ = _finite_ci(att, se, alpha)
    return ModernDIDResult(
        method="Sant'Anna-Zhao doubly robust DiD",
        att=att,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        nobs=2 * n_units,
        n_units=n_units,
        metadata={
            "method": method_key,
            "estimator": "drdid_panel_imp" if method_key == "imp" else "drdid_panel",
            "pscore_trim": float(pscore_trim),
            "covariates": list(cov_names),
            "propensity_coefficients": {
                "intercept": float(coef_ps[0]),
                **{name: float(val) for name, val in zip(cov_names, coef_ps[1:])},
            },
            "outcome_coefficients": {
                "intercept": float(coef_y[0]),
                **{name: float(val) for name, val in zip(cov_names, coef_y[1:])},
            },
            "trimmed_controls": int(np.sum((D == 0.0) & (~keep))),
        },
    )


def drdid_panel(y, treat, time, entity=None, covariates=None, **kwargs):
    """Alias for :func:`drdid`."""
    return drdid(y, treat, time, entity=entity, covariates=covariates, **kwargs)


# Re-exported so the capability entry for did resolves every listed entry point
# from one module; did.py does not import this module, so there is no cycle.
from .did import event_study, pretrend_test, twfe_did  # noqa: E402

__all__ = [
    "ModernDIDResult",
    "twfe_did",
    "event_study",
    "pretrend_test",
    "did_imputation",
    "wooldridge_did",
    "did_multiplegt",
    "did_m",
    "stacked_did",
    "drdid",
    "drdid_panel",
]