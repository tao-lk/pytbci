"""Reproducible speed comparison for the pure NumPy empirical subpackage.

Each benchmark case runs three implementations on the same deterministic data
when an upstream library and a hand written reference exist:

* tbci.empirical, standard library plus NumPy at runtime
* upstream, an installed third party implementation when available
* manual, a direct NumPy transcription of the defining formulas that is not
  intended as a production estimator

The script records wall time per call as the median over repeated calls. A
scalar estimate is stored beside every timing so readers can confirm that the
implementations solve the same problem. Different implementations may use
different nuisance learners or optimizers, so exact numeric equality is only
claimed where the reported estimate difference is small.

Run with:

    python benchmarks/bench_empirical.py --repeat 3 --json benchmarks/results.json \
        --markdown benchmarks/RESULTS.md
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import sys
import time
from statistics import median

import numpy as np

try:
    import tbci.empirical as tbe
except ImportError as exc:  # pragma: no cover - direct execution path
    raise SystemExit("tbci is not importable; set PYTHONPATH to the repository python directory: %s" % exc)


def _try_import(name):
    try:
        return __import__(name, fromlist=["*"])
    except Exception:
        return None


def _fold_indices(n, k, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    folds[order] = np.arange(n) % k
    return [(np.where(folds != fold)[0], np.where(folds == fold)[0]) for fold in range(k)]


def _ols_coef(x, y):
    design = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return beta, design


def _ols_coef_plain(design, y):
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return beta, design


def _sigmoid(eta):
    eta = np.clip(eta, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-eta))


def _logistic_irls(x, y, max_iter=60, tol=1e-12, l2=1.0):
    design = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
    beta = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.full(design.shape[1], l2, dtype=np.float64)
    penalty[0] = 0.0
    for _ in range(max_iter):
        p = _sigmoid(design @ beta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = design.T @ (p - y) + penalty * beta
        hess = design.T @ (w[:, None] * design) + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta = beta - step
        if float(np.max(np.abs(step))) < tol:
            break
    return beta, design


def _manual_logistic_predict(beta, x):
    design = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
    return _sigmoid(design @ beta)


def _manual_causal_forest(y, t, x, n_trees=5, min_leaf=8, seed=3):
    """Naive scalar honest forest with explicit Python threshold loops."""
    yc = y - y.mean()
    tc = t - t.mean()
    n, p = x.shape
    rng = np.random.default_rng(seed)
    trees = []

    def leaf_value(idx):
        h = float(np.sum(tc[idx] ** 2))
        return 0.0 if h <= 1e-12 else float(np.sum(tc[idx] * yc[idx]) / h)

    def build(idx, est_idx, depth):
        if idx.size < max(2, 2 * min_leaf):
            return leaf_value(est_idx if est_idx.size else idx)
        beta = leaf_value(idx)
        g = tc[idx] * yc[idx] - (tc[idx] ** 2) * beta
        best_score = 0.0
        best = None
        for j in range(p):
            vals = x[idx, j]
            order = np.argsort(vals, kind="mergesort")
            sx = vals[order]
            if sx[0] == sx[-1]:
                continue
            for pos in range(min_leaf - 1, idx.size - min_leaf):
                if sx[pos + 1] <= sx[pos]:
                    continue
                left = order[: pos + 1]
                right = order[pos + 1:]
                g_l = float(np.sum(g[left]))
                h_l = float(np.sum(tc[idx[left]] ** 2))
                g_r = float(np.sum(g[right]))
                h_r = float(np.sum(tc[idx[right]] ** 2))
                score = g_l * g_l / max(h_l, 1e-12) + g_r * g_r / max(h_r, 1e-12)
                score -= float(np.sum(g)) ** 2 / max(float(np.sum(tc[idx] ** 2)), 1e-12)
                if score > best_score + 1e-12:
                    best_score = score
                    best = (j, float((sx[pos] + sx[pos + 1]) * 0.5))
        if best is None:
            return leaf_value(est_idx if est_idx.size else idx)
        j, threshold = best
        left_mask = x[idx, j] <= threshold
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        if left_idx.size < min_leaf or right_idx.size < min_leaf:
            return leaf_value(est_idx if est_idx.size else idx)
        if est_idx.size:
            est_left = est_idx[x[est_idx, j] <= threshold]
            est_right = est_idx[x[est_idx, j] > threshold]
        else:
            est_left = np.empty(0, dtype=np.int64)
            est_right = np.empty(0, dtype=np.int64)
        return (j, threshold, build(left_idx, est_left, depth + 1), build(right_idx, est_right, depth + 1))

    for _ in range(n_trees):
        sub = rng.choice(n, size=max(4 * min_leaf, int(round(n * 0.5))), replace=False)
        perm = rng.permutation(sub.size)
        split_idx = np.sort(sub[perm[: sub.size // 2]])
        est_idx = np.sort(sub[perm[sub.size // 2:]])
        trees.append(build(split_idx, est_idx, 0))

    def predict_one(tree, row):
        node = tree
        while isinstance(node, tuple):
            j, threshold, left, right = node
            node = left if row[j] <= threshold else right
        return float(node)

    return lambda data: np.array([
        float(np.mean([predict_one(tree, row) for tree in trees]))
        for row in data
    ])


def _manual_simplex_scm(y, units, times, treated=0, treatment_time=12.0):
    """Active set KKT solution of the simplex constrained SCM least squares."""
    treated_mask = units == treated
    donor_ids = [u for u in np.unique(units) if u != treated]
    pre_treated = times[treated_mask] < treatment_time
    post_treated = ~pre_treated
    y_pre = y[treated_mask][pre_treated]
    y_post = y[treated_mask][post_treated]
    donor_pre = np.column_stack([
        y[units == u][times[units == u] < treatment_time] for u in donor_ids
    ])
    donor_post = np.column_stack([
        y[units == u][times[units == u] >= treatment_time] for u in donor_ids
    ])
    k = donor_pre.shape[1]
    gram = donor_pre.T @ donor_pre
    rhs = donor_pre.T @ y_pre
    support = np.ones(k, dtype=bool)
    weights = np.full(k, 1.0 / k, dtype=np.float64)
    for _ in range(4 * k):
        idx = np.where(support)[0]
        m = idx.size
        kkt = np.zeros((m + 1, m + 1), dtype=np.float64)
        kkt[:m, :m] = gram[np.ix_(idx, idx)]
        kkt[:m, m] = 1.0
        kkt[m, :m] = 1.0
        target = np.concatenate([rhs[idx], [1.0]])
        try:
            solution = np.linalg.solve(kkt, target)
        except np.linalg.LinAlgError:
            solution = np.linalg.pinv(kkt) @ target
        w_s = solution[:m]
        lam = float(solution[m])
        negative = w_s < -1e-10
        if np.any(negative):
            drop = idx[int(np.argmin(w_s))]
            support[drop] = False
            continue
        weights = np.zeros(k, dtype=np.float64)
        weights[idx] = np.maximum(w_s, 0.0)
        weights /= weights.sum()
        gradient = gram @ weights - rhs + lam
        inactive = np.where(~support)[0]
        if inactive.size:
            violator = inactive[int(np.argmin(gradient[inactive]))]
            if gradient[violator] < -1e-9:
                support[violator] = True
                continue
        break
    return float(np.mean(y_post - donor_post @ weights))


def _measure(fn, repeat, warmup=1):
    for _ in range(max(0, warmup)):
        fn()
    gc.collect()
    samples = []
    out = None
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        samples.append(time.perf_counter() - start)
    return median(samples), min(samples), out


def _scalar(value):
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return float(value)
        return None
    try:
        arr = np.asarray(value, dtype=np.float64).ravel()
    except Exception:
        return None
    if arr.size and np.all(np.isfinite(arr)):
        return float(arr.flat[0])
    return None


def _case_ols(repeat, results, notes):
    rng = np.random.default_rng(100)
    n, p = 4000, 12
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p))])
    y = x @ rng.normal(size=p + 1) + rng.normal(scale=1.5, size=n)

    def tbci_call():
        return float(tbe.OLS(y, x, add_constant=False).fit(cov_type="HC1").params[1])

    def manual_call():
        beta = np.linalg.solve(x.T @ x, x.T @ y)
        resid = y - x @ beta
        xtx_inv = np.linalg.inv(x.T @ x)
        meat = x.T @ ((resid ** 2)[:, None] * x)
        cov = xtx_inv @ meat @ xtx_inv * (n / float(n - x.shape[1]))
        return float(beta[1] + 0.0 * cov[1, 1])

    _record("ols_hc1", "tbci", "tbci.OLS HC1", tbci_call, repeat, results)
    sm = _try_import("statsmodels.api")
    if sm is not None:
        def upstream_call():
            return float(sm.OLS(y, x).fit(cov_type="HC1").params[1])
        _record("ols_hc1", "upstream", "statsmodels.api.OLS HC1", upstream_call, repeat, results)
    else:
        notes.append("ols_hc1: statsmodels not installed, upstream skipped")
    _record("ols_hc1", "manual", "NumPy normal equations and HC1 sandwich", manual_call, repeat, results)


def _case_iv(repeat, results, notes):
    rng = np.random.default_rng(101)
    n, p = 2500, 5
    exog = np.column_stack([np.ones(n), rng.normal(size=(n, p))])
    instr = rng.normal(size=(n, 2))
    endog = 0.8 * instr[:, 0] + 0.3 * instr[:, 1] + 0.6 * rng.normal(size=n)
    y = 1.0 + exog[:, 1] * 0.5 + 1.5 * endog + rng.normal(scale=1.2, size=n)

    def tbci_call():
        return float(tbe.IV2SLS(y, exog, endog, instr).fit(cov_type="robust").params[-1])

    def manual_call():
        x_aug = np.column_stack([exog, endog])
        z = np.column_stack([exog, instr])
        zz_inv = np.linalg.inv(z.T @ z)
        projected_x = z @ (zz_inv @ (z.T @ x_aug))
        projected_y = z @ (zz_inv @ (z.T @ y))
        beta = np.linalg.solve(projected_x.T @ x_aug, projected_x.T @ projected_y)
        return float(beta[-1])

    _record("iv_2sls_robust", "tbci", "tbci.IV2SLS robust", tbci_call, repeat, results)
    lm = _try_import("linearmodels.iv")
    if lm is not None:
        def upstream_call():
            fit = lm.IV2SLS(y, exog, endog, instr).fit(cov_type="robust")
            return float(fit.params.iloc[-1])
        _record("iv_2sls_robust", "upstream", "linearmodels.iv.IV2SLS robust", upstream_call, repeat, results)
    else:
        notes.append("iv_2sls_robust: linearmodels not installed, upstream skipped")
    _record("iv_2sls_robust", "manual", "NumPy projected normal equations", manual_call, repeat, results)


def _case_dml(repeat, results, notes):
    rng = np.random.default_rng(102)
    n, p, k = 2000, 10, 5
    x = rng.normal(size=(n, p))
    propensity = _sigmoid(x[:, 0] - 0.5 * x[:, 1])
    d = rng.binomial(1, propensity).astype(np.float64)
    y = 1.0 + 2.0 * d + x @ rng.normal(scale=0.7, size=p) + rng.normal(scale=1.0, size=n)
    folds = _fold_indices(n, k, seed=11)

    def tbci_call():
        model = tbe.DoubleMLPLR(
            y, d, x, ml_l="linear", ml_m="linear", dml_procedure="dml2",
            smpls=folds,
        ).fit()
        return float(model.coef)

    def manual_call():
        u = np.empty(n, dtype=np.float64)
        v = np.empty(n, dtype=np.float64)
        for train, test in folds:
            beta_y, train_design = _ols_coef(x[train], y[train])
            beta_d, _ = _ols_coef(x[train], d[train])
            test_design = np.column_stack([np.ones(test.size, dtype=np.float64), x[test]])
            u[test] = y[test] - test_design @ beta_y
            v[test] = d[test] - test_design @ beta_d
        return float(np.sum(v * u) / np.sum(v * v))

    _record("dml_plr_linear", "tbci", "tbci.DoubleMLPLR linear nuisance DML2", tbci_call, repeat, results)
    sp = _try_import("statspai")
    pd = _try_import("pandas")
    if sp is not None and pd is not None:
        try:
            frame = pd.DataFrame(x, columns=["x%d" % i for i in range(p)])
            frame["y"] = y
            frame["d"] = d
            columns = ["x%d" % i for i in range(p)]

            def upstream_call():
                fit = sp.dml(frame, "y", "d", X=columns, model="plr")
                return float(fit.estimate)
            _record("dml_plr_linear", "upstream", "statspai.dml PLR defaults", upstream_call, repeat, results)
            notes.append("dml_plr_linear: statspai uses its own nuisance defaults and folds, so upstream estimate is not numerically identical")
        except Exception as exc:
            notes.append("dml_plr_linear: statspai.dml skipped after %s" % type(exc).__name__)
    else:
        notes.append("dml_plr_linear: statspai or pandas unavailable, upstream skipped")
    _record("dml_plr_linear", "manual", "NumPy fold loop and partialling out score", manual_call, repeat, results)


def _case_dr_learner(repeat, results, notes):
    rng = np.random.default_rng(103)
    n, p, k = 1200, 8, 4
    x = rng.normal(size=(n, p))
    propensity = _sigmoid(0.4 + 0.8 * x[:, 0] - 0.4 * x[:, 1])
    t = rng.binomial(1, propensity).astype(np.float64)
    mu0 = 0.5 + x @ rng.normal(scale=0.4, size=p)
    mu1 = mu0 + 1.5 + 0.5 * x[:, 0]
    y = np.where(t > 0.5, mu1, mu0) + rng.normal(scale=1.0, size=n)
    folds = _fold_indices(n, k, seed=12)
    x_test = x[:25].copy()

    def tbci_call():
        model = tbe.DRLearner(
            model_propensity="logistic", model_regression="linear",
            model_final="linear", smpls=folds, min_propensity=1e-6,
        ).fit(y, t, x)
        return float(np.mean(model.effect(x_test)))

    def manual_call():
        p_hat = np.empty(n, dtype=np.float64)
        mu0_hat = np.empty(n, dtype=np.float64)
        mu1_hat = np.empty(n, dtype=np.float64)
        for train, test in folds:
            beta_p, _ = _logistic_irls(x[train], t[train])
            p_hat[test] = _manual_logistic_predict(beta_p, x[test])
            design_train = np.column_stack([np.ones(train.size), x[train], t[train]])
            beta_m, _ = _ols_coef_plain(design_train, y[train])
            design0 = np.column_stack([np.ones(test.size), x[test], np.zeros(test.size)])
            design1 = np.column_stack([np.ones(test.size), x[test], np.ones(test.size)])
            mu0_hat[test] = design0 @ beta_m
            mu1_hat[test] = design1 @ beta_m
        p_clip = np.clip(p_hat, 1e-6, 1.0 - 1e-6)
        pseudo = (
            mu1_hat - mu0_hat
            + t * (y - mu1_hat) / p_clip
            - (1.0 - t) * (y - mu0_hat) / (1.0 - p_clip)
        )
        beta_final, _ = _ols_coef(x, pseudo)
        design_test = np.column_stack([np.ones(x_test.shape[0], dtype=np.float64), x_test])
        return float(np.mean(design_test @ beta_final))

    _record("dr_learner_linear", "tbci", "tbci.DRLearner logistic propensity", tbci_call, repeat, results)
    _record("dr_learner_linear", "manual", "NumPy folds, IRLS logistic, OLS pseudo outcome", manual_call, repeat, results)
    notes.append("dr_learner_linear: no upstream DoubleML or EconML installed, only tbci and manual compared")


def _case_callaway_santanna(repeat, results, notes):
    rng = np.random.default_rng(104)
    cohorts_list = [0.0] * 60 + [3.0] * 20 + [5.0] * 20 + [7.0] * 20
    cohort_unit = np.array(cohorts_list, dtype=np.float64)
    n_units = cohort_unit.size
    periods = np.arange(1, 9, dtype=np.float64)
    entity = np.repeat(np.arange(n_units), periods.size)
    time_col = np.tile(periods, n_units)
    unit_fx = rng.normal(scale=0.8, size=n_units)
    time_fx = 0.2 * periods
    effect = np.where(
        (cohort_unit[entity] > 0) & (time_col >= cohort_unit[entity]),
        1.0 + 0.15 * (time_col - cohort_unit[entity]),
        0.0,
    )
    y = unit_fx[entity] + time_fx[(time_col - 1.0).astype(np.int64)] + effect + rng.normal(scale=0.5, size=entity.size)

    def tbci_call():
        return float(tbe.callaway_santanna(
            y, entity, time_col, cohort_unit[entity],
            control_group="nevertreated", base_period="universal",
        ).att_simple)

    def manual_call():
        mat = y.reshape(n_units, periods.size)
        never = np.where(cohort_unit == 0.0)[0]
        rows = []
        post_start = {}
        for g in (3.0, 5.0, 7.0):
            treated_units = np.where(cohort_unit == g)[0]
            base = int(g) - 1
            for t in range(int(g), periods.size + 1):
                delta_t = mat[:, t - 1] - mat[:, base - 1]
                att = float(delta_t[treated_units].mean() - delta_t[never].mean())
                rows.append((treated_units.size, att))
        total_w = float(sum(weight for weight, _ in rows))
        return float(sum(weight * att for weight, att in rows) / total_w)

    _record("callaway_santanna", "tbci", "tbci.callaway_santanna nevertreated universal", tbci_call, repeat, results)
    sp = _try_import("statspai")
    pd = _try_import("pandas")
    if sp is not None and pd is not None:
        try:
            frame = pd.DataFrame({
                "y": y, "g": cohort_unit[entity], "t": time_col, "i": entity,
            })

            def upstream_call():
                fit = sp.callaway_santanna(
                    frame, "y", "g", "t", "i", control_group="nevertreated",
                    base_period="universal", estimator="dr", bstrap=False,
                )
                return float(fit.estimate)
            _record("callaway_santanna", "upstream", "statspai.callaway_santanna DR", upstream_call, repeat, results)
            notes.append("callaway_santanna: statspai default DR estimator includes its own nuisance fitting")
        except Exception as exc:
            notes.append("callaway_santanna: statspai skipped after %s" % type(exc).__name__)
    else:
        notes.append("callaway_santanna: statspai or pandas unavailable, upstream skipped")
    _record("callaway_santanna", "manual", "NumPy cohort by period cell means", manual_call, repeat, results)


def _case_synth(repeat, results, notes):
    rng = np.random.default_rng(105)
    n_donors, n_periods, t0 = 18, 14, 10.0
    times = np.arange(1, n_periods + 1, dtype=np.float64)
    trend_a = 1.0 + 0.4 * times + 0.05 * times ** 2
    trend_b = 4.0 + 0.2 * times
    donor_series = []
    for j in range(n_donors):
        weight = (j + 1.0) / n_donors
        series = weight * trend_a + (1.0 - weight) * trend_b + rng.normal(scale=0.4, size=n_periods)
        donor_series.append(series)
    treated = 0.6 * trend_a + 0.4 * trend_b + np.where(times >= t0, 2.0, 0.0) + rng.normal(scale=0.4, size=n_periods)
    units = np.concatenate([np.zeros(n_periods), np.repeat(np.arange(1, n_donors + 1), n_periods)])
    time_col = np.tile(times, n_donors + 1)
    y = np.concatenate([treated] + donor_series)

    def tbci_call():
        fit = tbe.synthetic_control(
            y, units, time_col, treated_unit=0, treatment_time=t0,
            v_method="equal", placebo=False,
        )
        return float(fit.estimate)

    def manual_call():
        return _manual_simplex_scm(y, units, time_col, treated=0, treatment_time=t0)

    _record("synthetic_control", "tbci", "tbci.synthetic_control equal V", tbci_call, repeat, results)
    sp = _try_import("statspai")
    pd = _try_import("pandas")
    if sp is not None and pd is not None:
        try:
            frame = pd.DataFrame({"y": y, "u": units, "t": time_col})

            def upstream_call():
                fit = sp.synth(frame, "y", "u", "t", 0, t0, placebo=False)
                return float(fit.estimate)
            _record("synthetic_control", "upstream", "statspai.synth classic", upstream_call, repeat, results)
            notes.append("synthetic_control: statspai classic optimizer may use a different inner solver; manual solves the same equal-V simplex QP by active set KKT")
        except Exception as exc:
            notes.append("synthetic_control: statspai skipped after %s" % type(exc).__name__)
    else:
        notes.append("synthetic_control: statspai or pandas unavailable, upstream skipped")
    _record("synthetic_control", "manual", "NumPy active set KKT simplex QP", manual_call, repeat, results)


def _case_pc_discovery(repeat, results, notes):
    rng = np.random.default_rng(106)
    n, p = 3000, 8
    data = np.empty((n, p), dtype=np.float64)
    data[:, 0] = rng.normal(size=n)
    for j in range(1, p):
        data[:, j] = 0.8 * data[:, j - 1] + rng.normal(scale=0.7, size=n)

    def tbci_call():
        return float(tbe.pc_algorithm(data).n_edges)

    _record("pc_discovery", "tbci", "tbci.pc_algorithm fisherz", tbci_call, repeat, results)
    sp = _try_import("statspai")
    pd = _try_import("pandas")
    if sp is not None and pd is not None:
        try:
            frame = pd.DataFrame(data, columns=["v%d" % j for j in range(p)])

            def upstream_call():
                out = sp.pc_algorithm(frame)
                return float(out["n_edges"])
            _record("pc_discovery", "upstream", "statspai.pc_algorithm fisherz", upstream_call, repeat, results)
        except Exception as exc:
            notes.append("pc_discovery: statspai skipped after %s" % type(exc).__name__)
    else:
        notes.append("pc_discovery: statspai or pandas unavailable, upstream skipped")
    notes.append("pc_discovery: no manual reference; a hand written PC search repeats the same skeleton loops")


def _case_causal_forest(repeat, results, notes):
    rng = np.random.default_rng(107)
    n, p = 160, 3
    x = rng.normal(size=(n, p))
    t = rng.binomial(1, _sigmoid(0.5 * x[:, 0])).astype(np.float64)
    tau = 1.0 + 0.8 * x[:, 0] - 0.4 * x[:, 1]
    y = 0.4 * x[:, 0] + tau * t + rng.normal(scale=0.6, size=n)
    x_test = rng.normal(size=(25, p))

    def tbci_call():
        model = tbe.CausalForest(
            n_estimators=5, min_samples_leaf=8, orthogonalize=False,
            random_state=3,
        ).fit(y, t, x)
        return float(np.mean(model.effect(x_test)))

    def manual_call():
        predict = _manual_causal_forest(y, t, x, n_trees=5, min_leaf=8, seed=3)
        return float(np.mean(predict(x_test)))

    _record("causal_forest_naive", "tbci", "tbci.CausalForest five honest trees", tbci_call, repeat, results)
    _record("causal_forest_naive", "manual", "Python loop scalar honest forest", manual_call, repeat, results)
    notes.append("causal_forest_naive: no EconML or grf boost library installed; manual is a slow direct transcription of the same splitting criterion")


def _record(case, implementation, label, fn, repeat, results):
    elapsed, fastest, value = _measure(fn, repeat)
    results.append({
        "case": case,
        "implementation": implementation,
        "label": label,
        "median_ms": elapsed * 1000.0,
        "min_ms": fastest * 1000.0,
        "estimate": _scalar(value),
    })
    print("%-24s %-10s %10.3f ms  %s" % (case, implementation, elapsed * 1000.0, label))


def _write_markdown(path, results, notes, meta):
    cases = []
    for row in results:
        if row["case"] not in cases:
            cases.append(row["case"])
    lines = [
        "# 实证子包对照测速",
        "",
        "本报告由 `benchmarks/bench_empirical.py` 生成。时间口径为单次调用墙钟时间的中位数，包含拟合与必要的预测，数据由固定随机种子生成。`tbci` 为纯标准库加 NumPy 实现，`upstream` 为已安装的第三方库，`manual` 为直接按公式或循环手写的参考实现。",
        "",
        "## 运行环境",
        "",
        "- Python：%s" % meta["python"],
        "- 平台：%s" % meta["platform"],
        "- NumPy：%s" % meta["numpy"],
        "- tbci：%s" % meta["tbci_version"],
        "- 重复次数：%d" % meta["repeat"],
        "",
        "## 汇总",
        "",
        "| 场景 | 实现 | 口径 | 中位数毫秒 | 最小毫秒 | 相对 tbci | 标量结果 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    base = {}
    for row in results:
        if row["implementation"] == "tbci":
            base[row["case"]] = row["median_ms"]
    for row in results:
        ratio = row["median_ms"] / base[row["case"]] if base.get(row["case"]) else float("nan")
        est = "" if row["estimate"] is None else "%.8g" % row["estimate"]
        lines.append("| %s | %s | %s | %.3f | %.3f | %.2fx | %s |" % (
            row["case"], row["implementation"], row["label"],
            row["median_ms"], row["min_ms"], ratio, est,
        ))
    lines.extend([
        "",
        "## 口径说明",
        "",
        "相对 tbci 大于 1 表示耗时更高，小于 1 表示耗时更低。不同实现可能使用不同默认学习器或优化器，标量结果用于检查问题规模与方向，不应当作逐值等价证据；逐值等价以 `parity/run_empirical.py` 报告为准。",
        "",
    ])
    for note in notes:
        lines.append("- %s" % note)
    lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark tbci.empirical against upstream libraries and manual references")
    parser.add_argument("--repeat", type=int, default=3, help="timed repetitions per implementation")
    parser.add_argument("--json", default="", help="optional JSON output path")
    parser.add_argument("--markdown", default="", help="optional Markdown report path")
    parser.add_argument("--cases", default="", help="comma separated subset of case names")
    args = parser.parse_args(argv)
    repeat = max(1, int(args.repeat))
    selected = set(part.strip() for part in args.cases.split(",") if part.strip())
    dispatch = [
        ("ols_hc1", _case_ols),
        ("iv_2sls_robust", _case_iv),
        ("dml_plr_linear", _case_dml),
        ("dr_learner_linear", _case_dr_learner),
        ("callaway_santanna", _case_callaway_santanna),
        ("synthetic_control", _case_synth),
        ("pc_discovery", _case_pc_discovery),
        ("causal_forest_naive", _case_causal_forest),
    ]
    results = []
    notes = []
    for name, runner in dispatch:
        if selected and name not in selected:
            continue
        runner(repeat, results, notes)
        print("")
    try:
        import tbci as _tbci_root
        tbci_version = getattr(_tbci_root, "__version__", "unknown")
    except Exception:
        tbci_version = "unknown"
    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "tbci_version": tbci_version,
        "repeat": repeat,
    }
    if args.json:
        payload = {"meta": meta, "results": results, "notes": notes}
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    if args.markdown:
        _write_markdown(args.markdown, results, notes, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())