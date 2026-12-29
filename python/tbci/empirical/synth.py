"""Pure NumPy synthetic control estimation.

Implements the Abadie-Diamond-Hainmueller predictor-weight and donor-weight
optimization with a simplex active-set least-squares solver, predictor range
standardization, in-space placebo inference and leave-one-donor-out refits.
The solver reproduces the StatsPAI 1.43.1 synth core for the supported
branches: equal V, regression V and nested Nelder-Mead over V with
Dirichlet restarts. No SciPy code is imported at runtime.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d, format_float, format_pvalue
from ._distributions import normal_ppf
from ._unsupported import UnsupportedOperation


def _eq_bounded_lsq(C, t, lb, ub):
    """Solve min ||Cw - t||^2 subject to sum(w)=1 and lb <= w <= ub."""
    C = np.asarray(C, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n, J = C.shape
    if np.linalg.matrix_rank(C) < J:
        delta = 1e-10 * float(np.mean(np.sum(C ** 2, axis=0)))
        C = np.vstack([C, np.sqrt(delta) * np.eye(J)])
        t = np.concatenate([t, np.zeros(J)])
    scale = max(1.0, float(np.abs(C.T @ t).max()), float(np.sum(C ** 2, axis=0).max()))
    tol = 1e-12 * scale
    feas = 1e-13
    w = np.full(J, 1.0 / J)
    at_lb = np.zeros(J, dtype=bool)
    at_ub = np.zeros(J, dtype=bool)
    last_released = -1
    for _ in range(50 * J + 50):
        free = ~(at_lb | at_ub)
        F = np.flatnonzero(free)
        fixed = np.flatnonzero(~free)
        fixed_val = np.where(at_lb, lb, ub)[fixed]
        nF = F.size
        r = t - C[:, fixed] @ fixed_val
        s_F = 1.0 - float(fixed_val.sum())
        base = np.full(nF, s_F / nF)
        if nF > 1:
            Q = np.linalg.qr(np.column_stack([np.ones(nF), np.eye(nF)[:, : nF - 1]]))[0]
            Z = Q[:, 1:]
            CF = C[:, F]
            v = np.linalg.lstsq(CF @ Z, r - CF @ base, rcond=None)[0]
            wF = base + Z @ v
        else:
            wF = base
        cur = w[F]
        lo_v = wF < lb - feas
        hi_v = wF > ub + feas
        if lo_v.any() or hi_v.any():
            step_dir = wF - cur
            ratios = np.full(nF, np.inf)
            ratios[lo_v] = (lb - cur[lo_v]) / step_dir[lo_v]
            ratios[hi_v] = (ub - cur[hi_v]) / step_dir[hi_v]
            k = int(np.argmin(ratios))
            if F[k] == last_released and ratios[k] <= 0.0:
                return np.clip(w, lb, ub)
            w[F] = cur + max(float(ratios[k]), 0.0) * step_dir
            if lo_v[k]:
                w[F[k]] = lb
                at_lb[F[k]] = True
            else:
                w[F[k]] = ub
                at_ub[F[k]] = True
            last_released = -1
            continue
        w[F] = np.clip(wF, lb, ub)
        grad = C.T @ (C @ w - t)
        mu = -float(np.mean(grad[F]))
        red = grad + mu
        bad = np.flatnonzero((at_lb & (red < -tol)) | (at_ub & (red > tol)))
        if bad.size == 0:
            return w
        k = int(bad[np.argmax(np.abs(red[bad]))])
        at_lb[k] = False
        at_ub[k] = False
        last_released = k
    raise RuntimeError("bounded least squares active set did not converge")


def _simplex_lsq_optimum(y, X):
    """Return a minimiser of ||y - Xw||^2 on the simplex and uniqueness flag."""
    y = np.asarray(y, dtype=np.float64).ravel()
    X = np.asarray(X, dtype=np.float64)
    n, J = X.shape
    scale = max(1.0, 2.0 * float(np.abs(X.T @ y).max()))
    tol = 1e-10 * scale
    support = [int(np.argmin(((X - y[:, None]) ** 2).sum(axis=0)))]
    w = np.zeros(J, dtype=np.float64)
    w[support[0]] = 1.0

    def solve_on(cols):
        k = len(cols)
        if k == 1:
            return np.array([1.0])
        Xp = X[:, cols]
        kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
        kkt[:k, :k] = 2.0 * Xp.T @ Xp
        kkt[:k, k] = 1.0
        kkt[k, :k] = 1.0
        try:
            sol = np.linalg.solve(kkt, np.append(2.0 * Xp.T @ y, 1.0))
        except np.linalg.LinAlgError:
            return None
        return np.asarray(sol[:k])

    for _ in range(20 * (n + 2)):
        grad = -2.0 * X.T @ (y - X @ w)
        reduced = grad - float(grad[support] @ w[support])
        reduced[support] = 0.0
        entering = int(np.argmin(reduced))
        if reduced[entering] >= -tol:
            break
        support.append(entering)
        while True:
            if len(support) > n + 1:
                return None
            target = solve_on(support)
            if target is None:
                return None
            if (target > 1e-14).all():
                w[:] = 0.0
                w[support] = target
                break
            current = w[support]
            leaving = target <= 1e-14
            step = float(np.min(current[leaving] / (current[leaving] - target[leaving])))
            moved = current + step * (target - current)
            keep = moved > 1e-13
            w[:] = 0.0
            support = [c for c, k in zip(support, keep) if k]
            if not support:
                return None
            w[support] = moved[keep]
    else:
        return None
    w = np.clip(w, 0.0, None)
    w = w / w.sum()
    grad = -2.0 * X.T @ (y - X @ w)
    reduced = grad - float(grad[support] @ w[support])
    if (reduced < -1e-9 * scale).any():
        return None
    tight = np.flatnonzero(reduced <= 1e-7 * scale)
    unique = tight.size <= n + 1
    if unique:
        face = np.vstack([X[:, tight], np.ones((1, tight.size))])
        unique = bool(np.linalg.matrix_rank(face) == tight.size)
    return w, unique


def _least_norm_weights(A, b, w0):
    """Minimise ||w||^2 subject to Aw=b, w>=0 from a feasible w0."""
    J = A.shape[1]
    w = np.clip(np.asarray(w0, dtype=np.float64), 0.0, None).copy()
    free = w > 1e-14
    if not free.any():
        return None
    b_scale = max(1.0, float(np.abs(b).max()))
    a_scale = max(1.0, float(np.abs(A).max()))
    last_released = -1
    visited = set()
    for _ in range(20 * J + 50):
        F = np.flatnonzero(free)
        pattern = free.tobytes()
        if pattern in visited:
            return w
        visited.add(pattern)
        AF = A[:, F]
        target = np.linalg.lstsq(AF, b, rcond=None)[0]
        if np.abs(AF @ target - b).max() > 1e-8 * b_scale:
            return None
        current = w[F]
        negative = target < -1e-14
        if negative.any():
            ratios = current[negative] / (current[negative] - target[negative])
            k = int(np.flatnonzero(negative)[int(np.argmin(ratios))])
            step = float(ratios.min())
            if F[k] == last_released and step <= 0.0:
                return w
            w[F] = current + step * (target - current)
            w[F[k]] = 0.0
            free[F[k]] = False
            last_released = -1
            continue
        w[:] = 0.0
        w[F] = np.clip(target, 0.0, None)
        multipliers = np.linalg.lstsq(AF.T, w[F], rcond=None)[0]
        cost = A.T @ multipliers
        cost[free] = -np.inf
        release = int(np.argmax(cost))
        if cost[release] <= 1e-11 * a_scale:
            return w
        free[release] = True
        last_released = release
    return None


def _exact_simplex_lsq(y, X):
    found = _simplex_lsq_optimum(y, X)
    if found is None:
        return None
    w_opt, unique = found
    if unique:
        return w_opt
    J = X.shape[1]
    A = np.vstack([X, np.ones((1, J))])
    b = np.append(X @ w_opt, 1.0)
    w = _least_norm_weights(A, b, w_opt)
    if w is None:
        return None
    total = float(w.sum())
    if total <= 0.0:
        return None
    w = w / total
    resid_opt = y - X @ w_opt
    resid = y - X @ w
    tolerance = 1e-12 * max(1.0, float(y @ y))
    if float(resid @ resid) > float(resid_opt @ resid_opt) + tolerance:
        return None
    return np.asarray(w)


def _projected_simplex_ls(y, X, w0=None, max_iter=5000, tol=1e-12):
    """Projected gradient fallback for simplex least squares."""
    y = np.asarray(y, dtype=np.float64).ravel()
    X = np.asarray(X, dtype=np.float64)
    J = X.shape[1]
    w = np.full(J, 1.0 / J) if w0 is None else np.asarray(w0, dtype=np.float64).copy()
    w = np.clip(w, 0.0, None)
    w = w / w.sum()
    XtX = X.T @ X
    Xty = X.T @ y
    L = float(np.linalg.norm(XtX, ord=2))
    if L <= 1e-15:
        return w
    step = 1.0 / L
    for _ in range(max_iter):
        grad = 2.0 * (XtX @ w - Xty)
        w_new = w - step * grad
        # Euclidean projection onto the probability simplex.
        u = np.sort(w_new)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, J + 1)
        cond = u - cssv / ind > 0
        rho = int(np.nonzero(cond)[0][-1])
        theta = cssv[rho] / float(rho + 1)
        w_new = np.maximum(w_new - theta, 0.0)
        if np.max(np.abs(w_new - w)) <= tol:
            return w_new
        w = w_new
    return w


def solve_simplex_weights(y, X, penalization=0.0, w0=None):
    """Solve min ||y - Xw||^2 + pen ||w||^2 over the probability simplex."""
    y = np.asarray(y, dtype=np.float64).ravel()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    J = X.shape[1]
    if J == 0:
        raise ValueError("at least one donor is required")
    if J == 1:
        return np.array([1.0])
    if penalization < 0.0:
        raise ValueError("penalization must be non-negative")
    if penalization > 0.0:
        X_aug = np.vstack([X, np.sqrt(penalization) * np.eye(J)])
        y_aug = np.concatenate([y, np.zeros(J)])
    else:
        X_aug, y_aug = X, y
    if np.all(np.isfinite(X_aug)) and np.all(np.isfinite(y_aug)):
        if np.linalg.matrix_rank(X_aug) == J:
            try:
                return _eq_bounded_lsq(X_aug, y_aug, 0.0, 1.0)
            except RuntimeError:
                pass
        elif penalization == 0.0:
            w_exact = _exact_simplex_lsq(y, X)
            if w_exact is not None:
                return w_exact
    return _projected_simplex_ls(y, X, w0=w0)


def polish_simplex_weights(y, X, w):
    """Refine an approximate simplex solution when optimality can be certified."""
    w = np.asarray(w, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    X = np.asarray(X, dtype=np.float64)
    support = np.flatnonzero(w > 1e-8)
    if support.size < 2 or support.size > X.shape[0]:
        return w
    Xs = X[:, support]
    if np.linalg.matrix_rank(Xs) < support.size:
        return w
    try:
        ws = _eq_bounded_lsq(Xs, y, 0.0, 1.0)
    except RuntimeError:
        return w
    out = np.zeros_like(w)
    out[support] = ws
    grad = -2.0 * X.T @ (y - X @ out)
    inside = support[ws > 1e-12]
    if inside.size == 0:
        return w
    lam = float(np.mean(grad[inside]))
    scale = max(1.0, float(np.abs(grad).max()))
    if np.any(grad - lam < -1e-8 * scale):
        return w
    return out


def _standardize_range(X1, X0):
    X1 = np.asarray(X1, dtype=np.float64).ravel()
    X0 = np.asarray(X0, dtype=np.float64)
    if X0.shape[0] != X1.shape[0]:
        raise ValueError("X1 and X0 must have the same number of predictor rows")
    combined = np.column_stack([X1[:, None], X0])
    lo = combined.min(axis=1)
    hi = combined.max(axis=1)
    rng = hi - lo
    scale = np.where(rng > 1e-12, rng, 1.0)
    return X1 / scale, X0 / scale[:, None], scale


def _inner_w_given_v(V_diag, X1, X0, penalization=0.0, w0=None):
    sqrtV = np.sqrt(np.maximum(V_diag, 0.0))
    y = sqrtV * X1
    X = sqrtV[:, None] * X0
    return solve_simplex_weights(y, X, penalization=penalization, w0=w0)


def _v_from_params(v_params, K):
    vp = v_params - np.max(v_params)
    ev = np.exp(vp)
    s = float(ev.sum())
    if not np.isfinite(s) or s <= 0.0:
        return np.ones(K)
    return K * ev / s


def _regression_v_init(X1, X0, Z1, Z0):
    K = X0.shape[0]
    X_stack = np.column_stack([X1[:, None], X0]).T
    y_stack = np.concatenate([[float(np.mean(Z1))], np.mean(Z0, axis=0)])
    try:
        beta = np.linalg.lstsq(X_stack, y_stack, rcond=None)[0]
        v = beta ** 2
        if v.sum() <= 1e-12 or not np.all(np.isfinite(v)):
            return np.ones(K)
        return K * v / v.sum()
    except np.linalg.LinAlgError:
        return np.ones(K)


def _swept_columns(A, tol=1e-10):
    A = np.array(A, dtype=np.float64)
    original = np.diag(A).copy()
    rest = list(range(A.shape[0]))
    kept = []
    while rest:
        k = max(rest, key=lambda i: A[i, i])
        if A[k, k] <= tol * original[k]:
            break
        rest.remove(k)
        pivot = A[k, k]
        column, row = A[:, k].copy(), A[k, :].copy()
        A -= np.outer(column, row) / pivot
        A[k, :] = row / pivot
        A[:, k] = -column / pivot
        A[k, k] = 1.0 / pivot
        kept.append(k)
    return sorted(kept)


def _regression_based_v(X1, X0, Z1, Z0):
    K, J = X0.shape
    X_all = np.column_stack([X1[:, None], X0])
    scale = X_all.std(axis=1, ddof=1)
    scale = np.where(scale > 0.0, scale, 1.0)
    design = np.column_stack([np.ones(J + 1), (X_all / scale[:, None]).T])
    outcomes = np.column_stack([Z1[:, None], Z0]).T
    if J + 1 > K + 1:
        coef = np.linalg.lstsq(design, outcomes, rcond=None)[0][1:]
    else:
        ordered = np.column_stack([design[:, 1:], design[:, 0]])
        keep = _swept_columns(ordered.T @ ordered)
        full = np.zeros((K + 1, outcomes.shape[1]), dtype=np.float64)
        full[keep] = np.linalg.lstsq(ordered[:, keep], outcomes, rcond=None)[0]
        coef = full[:K]
    v = np.einsum("kt,kt->k", coef, coef)
    if not np.all(np.isfinite(v)) or v.sum() <= 0.0:
        return None, scale
    return K * v / v.sum(), scale


def _nelder_mead_scipy(func, x0, maxiter=500, xatol=1e-10, fatol=1e-10):
    """Nelder-Mead with SciPy's simplex initialization and stopping rules."""
    x0 = np.atleast_1d(x0).astype(np.float64).flatten()
    N = x0.size
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    nonzdelt, zdelt = 0.05, 0.00025
    sim = np.empty((N + 1, N), dtype=np.float64)
    sim[0] = x0
    for k in range(N):
        y = x0.copy()
        if y[k] != 0.0:
            y[k] = (1.0 + nonzdelt) * y[k]
        else:
            y[k] = zdelt
        sim[k + 1] = y
    fsim = np.full(N + 1, np.inf, dtype=np.float64)
    for k in range(N + 1):
        fsim[k] = float(func(sim[k]))
    ind = np.argsort(fsim)
    sim = sim[ind]
    fsim = fsim[ind]
    iterations = 1
    while iterations < maxiter:
        if (np.max(np.abs(sim[1:] - sim[0])) <= xatol and
                np.max(np.abs(fsim[0] - fsim[1:])) <= fatol):
            break
        xbar = np.sum(sim[:-1], axis=0) / float(N)
        xr = (1.0 + rho) * xbar - rho * sim[-1]
        fxr = float(func(xr))
        doshrink = False
        if fxr < fsim[0]:
            xe = (1.0 + rho * chi) * xbar - rho * chi * sim[-1]
            fxe = float(func(xe))
            if fxe < fxr:
                sim[-1] = xe
                fsim[-1] = fxe
            else:
                sim[-1] = xr
                fsim[-1] = fxr
        else:
            if fxr < fsim[-2]:
                sim[-1] = xr
                fsim[-1] = fxr
            else:
                if fxr < fsim[-1]:
                    xc = (1.0 + psi * rho) * xbar - psi * rho * sim[-1]
                    fxc = float(func(xc))
                    if fxc <= fxr:
                        sim[-1] = xc
                        fsim[-1] = fxc
                    else:
                        doshrink = True
                else:
                    xcc = (1.0 - psi) * xbar + psi * sim[-1]
                    fxcc = float(func(xcc))
                    if fxcc < fsim[-1]:
                        sim[-1] = xcc
                        fsim[-1] = fxcc
                    else:
                        doshrink = True
                if doshrink:
                    for j in range(1, N + 1):
                        sim[j] = sim[0] + sigma * (sim[j] - sim[0])
                        fsim[j] = float(func(sim[j]))
        iterations += 1
        ind = np.argsort(fsim)
        sim = sim[ind]
        fsim = fsim[ind]
    return {
        "x": sim[0],
        "fun": float(np.min(fsim)),
        "nit": int(iterations),
        "success": bool(iterations < maxiter),
    }


def solve_synth_weights_adh(X1, X0, Z1, Z0, *, standardize=True,
                            n_random_starts=4, penalization=0.0,
                            random_state=42, max_iter=500, ftol=1e-10):
    """ADH nested V-W optimization with pure NumPy Nelder-Mead."""
    X1 = np.asarray(X1, dtype=np.float64).ravel()
    X0 = np.asarray(X0, dtype=np.float64)
    Z1 = np.asarray(Z1, dtype=np.float64).ravel()
    Z0 = np.asarray(Z0, dtype=np.float64)
    K, J = X0.shape
    if Z0.shape[1] != J or Z0.shape[0] != Z1.shape[0]:
        raise ValueError("predictor and outcome matrices are misaligned")
    if standardize:
        X1_s, X0_s, scale = _standardize_range(X1, X0)
    else:
        X1_s, X0_s = X1, X0
        scale = np.ones(K, dtype=np.float64)

    def outer_loss(v_params):
        V = _v_from_params(v_params, K)
        w = _inner_w_given_v(V, X1_s, X0_s, penalization=penalization)
        r = Z1 - Z0 @ w
        return float(r @ r)

    starts = [("equal", np.zeros(K, dtype=np.float64))]
    v_reg = _regression_v_init(X1_s, X0_s, Z1, Z0)
    starts.append(("regression", np.log(np.maximum(v_reg, 1e-8))))
    if int(n_random_starts) > 0:
        rng = np.random.default_rng(random_state)
        for idx in range(int(n_random_starts)):
            dirichlet = rng.dirichlet(np.ones(K))
            starts.append(("dirichlet_%d" % (idx + 1), np.log(np.maximum(dirichlet * K, 1e-8))))
    best = None
    diagnostics = []
    for name, v0 in starts:
        res = _nelder_mead_scipy(outer_loss, v0, maxiter=max_iter, xatol=ftol, fatol=ftol)
        V_start = _v_from_params(res["x"], K)
        w_start = _inner_w_given_v(V_start, X1_s, X0_s, penalization=penalization)
        inner_r = X1_s - X0_s @ w_start
        loss = float((Z1 - Z0 @ w_start) @ (Z1 - Z0 @ w_start))
        diagnostics.append({
            "start": name,
            "success": bool(res["success"]),
            "loss": loss,
            "inner_loss": float(np.sum(V_start * inner_r ** 2)),
            "weights": w_start,
            "v": V_start,
        })
        if best is None or loss < best["loss"]:
            best = {
                "w": w_start,
                "v": V_start,
                "loss": loss,
                "inner_loss": float(np.sum(V_start * inner_r ** 2)),
                "scale": scale,
                "n_starts": len(starts),
                "converged": bool(res["success"]),
                "best_start": name,
                "start_diagnostics": diagnostics,
            }
    return best


def _placebo_rank_pvalue(treated_stat, placebo_stats):
    arr = np.asarray(placebo_stats, dtype=np.float64).ravel()
    arr = arr[~np.isnan(arr)]
    if arr.size == 0 or np.isnan(treated_stat):
        return float("nan")
    return float((1 + int(np.sum(arr >= treated_stat))) / (arr.size + 1))


def _placebo_inversion_ci(gap_treated, placebo_gaps, weight_on_treated,
                          pre_mask, post_mask, alpha=0.05):
    g1 = np.asarray(gap_treated, dtype=np.float64)
    G = np.asarray(placebo_gaps, dtype=np.float64)
    if G.ndim == 1:
        G = G.reshape(-1, 1)
    w = np.asarray(weight_on_treated, dtype=np.float64).ravel()
    pre1 = float(np.mean(g1[pre_mask] ** 2))
    pre_j = np.mean(G[pre_mask] ** 2, axis=0)
    usable = np.isfinite(pre_j) & (pre_j > 1e-10) & np.isfinite(G).all(axis=0)
    if not np.isfinite(pre1) or pre1 <= 1e-10 or not usable.any():
        return (float("nan"), float("nan"))
    G, w, pre_j = G[:, usable], w[usable], pre_j[usable]
    n_units = G.shape[1] + 1
    need = int(math.ceil(alpha * n_units - 1e-9)) - 1
    if need <= 0:
        return (-np.inf, np.inf)
    g1_post = g1[post_mask]
    G_post = G[post_mask]
    a = w ** 2 / pre_j - 1.0 / pre1
    b = 2.0 * (w * G_post.mean(axis=0) / pre_j + g1_post.mean() / pre1)
    c = (G_post ** 2).mean(axis=0) / pre_j - float(np.mean(g1_post ** 2)) / pre1

    def count(val):
        return int(np.sum(a * val * val + b * val + c >= 0.0))

    roots = []
    for aj, bj, cj in zip(a, b, c):
        if abs(aj) > 1e-14:
            disc = bj * bj - 4.0 * aj * cj
            if disc >= 0.0:
                sq = float(math.sqrt(disc))
                roots.append((-bj - sq) / (2.0 * aj))
                roots.append((-bj + sq) / (2.0 * aj))
        elif abs(bj) > 1e-14:
            roots.append(-cj / bj)
    if not roots:
        return (-np.inf, np.inf) if count(0.0) >= need else (float("nan"), float("nan"))
    pts = np.unique(np.asarray(roots, dtype=np.float64))
    span = max(1.0, float(pts[-1] - pts[0]))
    lo = float("nan")
    hi = float("nan")
    if count(float(pts[0]) - span) >= need:
        lo = -np.inf
    if count(float(pts[-1]) + span) >= need:
        hi = np.inf
    mids = 0.5 * (pts[:-1] + pts[1:])
    ok_mid = np.array([count(float(m)) >= need for m in mids], dtype=bool)
    ok_pt = np.array([count(float(v)) >= need for v in pts], dtype=bool)
    accepted_lo = np.r_[pts[:-1][ok_mid], pts[ok_pt]]
    accepted_hi = np.r_[pts[1:][ok_mid], pts[ok_pt]]
    if np.isnan(lo):
        if not np.isinf(hi) and accepted_lo.size == 0:
            return (float("nan"), float("nan"))
        lo = float(accepted_lo.min()) if accepted_lo.size else float(pts[-1])
    if np.isnan(hi):
        hi = float(accepted_hi.max()) if accepted_hi.size else float(pts[0])
    return (lo, hi)


class SyntheticControlResult(object):
    """Synthetic control fit with gap path, weights and inference."""

    def __init__(self, *, att, se, pvalue, ci, ci_normal, ci_method, alpha,
                 times, pre_mask, treated, synthetic, gap, weights, donors,
                 v_weights, predictor_names, predictor_balance, pre_mspe,
                 post_mspe, rmspe_ratio, solver, placebo, leave_one_out,
                 dropped_donors, n_obs, treated_unit, treatment_time,
                 covariates_used, v_method):
        self.att = float(att)
        self.se = float(se)
        self.pvalue = float(pvalue)
        self.ci = tuple(float(v) for v in ci)
        self.ci_normal = tuple(float(v) for v in ci_normal)
        self.ci_method = ci_method
        self.alpha = float(alpha)
        self.times = np.asarray(times)
        self.pre_mask = np.asarray(pre_mask, dtype=bool)
        self.post_mask = ~self.pre_mask
        self.treated = np.asarray(treated, dtype=np.float64)
        self.synthetic = np.asarray(synthetic, dtype=np.float64)
        self.gap = np.asarray(gap, dtype=np.float64)
        self.weights = dict(weights)
        self.donor_units = list(donors)
        self.v_weights = list(v_weights)
        self.predictor_names = list(predictor_names)
        self.predictor_balance = list(predictor_balance)
        self.pre_mspe = float(pre_mspe)
        self.post_mspe = float(post_mspe)
        self.pre_rmspe = float(math.sqrt(max(pre_mspe, 0.0)))
        self.post_rmspe = float(math.sqrt(max(post_mspe, 0.0)))
        self.rmspe_ratio = float(rmspe_ratio)
        self.solver = dict(solver)
        self.placebo = dict(placebo)
        self.leave_one_out = dict(leave_one_out)
        self.dropped_donors = list(dropped_donors)
        self.n_obs = int(n_obs)
        self.treated_unit = treated_unit
        self.treatment_time = treatment_time
        self.covariates_used = bool(covariates_used)
        self.v_method = v_method
        self.method = "synthetic_control"

    @property
    def estimate(self):
        return self.att

    def summary(self, digits=4):
        lines = [
            "Synthetic control",
            "Treated unit: %s" % self.treated_unit,
            "Treatment time: %s" % self.treatment_time,
            "Donors: %d" % len(self.donor_units),
            "V method: %s" % self.v_method,
            "ATT: %s" % format_float(self.att, digits),
            "Std. Error: %s" % format_float(self.se, digits),
            "P-value: %s" % format_pvalue(self.pvalue),
            "95%% CI: [%s, %s]" % (
                format_float(self.ci[0], digits),
                format_float(self.ci[1], digits),
            ),
            "Pre-treatment MSPE: %s" % format_float(self.pre_mspe, digits),
            "Post-treatment MSPE: %s" % format_float(self.post_mspe, digits),
            "RMSPE ratio: %s" % format_float(self.rmspe_ratio, digits),
            "",
            "Donor weights",
        ]
        for unit, weight in self.weights.items():
            if weight > 1e-6:
                lines.append("%20s %12s" % (unit, format_float(weight, digits)))
        lines.append("")
        lines.append("Predictor weights")
        for name, weight in zip(self.predictor_names, self.v_weights):
            lines.append("%28s %12s" % (name, format_float(weight, digits)))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "treated_unit": self.treated_unit,
            "treatment_time": self.treatment_time,
            "att": self.att,
            "se": self.se,
            "pvalue": self.pvalue,
            "ci": list(self.ci),
            "ci_normal": list(self.ci_normal),
            "ci_method": self.ci_method,
            "times": [float(v) for v in self.times],
            "treated": [float(v) for v in self.treated],
            "synthetic": [float(v) for v in self.synthetic],
            "gap": [float(v) for v in self.gap],
            "weights": dict(self.weights),
            "donor_units": list(self.donor_units),
            "v_weights": list(self.v_weights),
            "predictor_names": list(self.predictor_names),
            "predictor_balance": [dict(row) for row in self.predictor_balance],
            "pre_mspe": self.pre_mspe,
            "post_mspe": self.post_mspe,
            "pre_rmspe": self.pre_rmspe,
            "post_rmspe": self.post_rmspe,
            "rmspe_ratio": self.rmspe_ratio,
            "v_method": self.v_method,
            "dropped_donors": list(self.dropped_donors),
            "n_obs": self.n_obs,
            "solver": {
                "loss": self.solver.get("loss"),
                "inner_loss": self.solver.get("inner_loss"),
                "n_starts": self.solver.get("n_starts"),
                "converged": self.solver.get("converged"),
                "best_start": self.solver.get("best_start"),
            },
            "placebo": {
                "units": list(self.placebo.get("units", [])),
                "atts": [float(v) for v in self.placebo.get("atts", [])],
                "pre_mspes": [float(v) for v in self.placebo.get("pre_mspes", [])],
                "post_mspes": [float(v) for v in self.placebo.get("post_mspes", [])],
                "ratios": [float(v) for v in self.placebo.get("ratios", [])],
                "failures": [dict(row) for row in self.placebo.get("failures", [])],
            },
            "leave_one_out": [dict(row) for row in self.leave_one_out.get("fits", [])],
        }

    def __repr__(self):
        return "SyntheticControlResult(att=%r, se=%r, donors=%d)" % (
            self.att, self.se, len(self.donor_units)
        )


def _pivot_outcome(y, unit, time):
    y_arr = as_float_1d(y, "y")
    unit_arr = np.asarray(unit)
    time_arr = as_float_1d(time, "time")
    n = y_arr.shape[0]
    if unit_arr.ndim != 1 or unit_arr.shape[0] != n:
        raise ValueError("unit must have one entry per observation")
    if time_arr.shape[0] != n:
        raise ValueError("time must have one entry per observation")
    if not np.all(np.isfinite(time_arr)):
        raise ValueError("time must be finite")
    units, unit_codes = np.unique(unit_arr, return_inverse=True)
    times = np.unique(time_arr)
    n_u = units.size
    n_t = times.size
    keys = unit_codes.astype(np.int64) * n_t + np.searchsorted(times, time_arr).astype(np.int64)
    if np.unique(keys).size != keys.size:
        raise ValueError("panel contains duplicate unit-time rows")
    mat = np.full((n_u, n_t), np.nan, dtype=np.float64)
    mat[unit_codes, np.searchsorted(times, time_arr)] = y_arr
    return units, times, mat


def synthetic_control(
    y,
    unit,
    time,
    *,
    treated_unit,
    treatment_time,
    covariates=None,
    v_method="auto",
    standardize_predictors=None,
    n_random_starts=4,
    penalization=0.0,
    alpha=0.05,
    placebo=True,
    leave_one_out=False,
    random_state=42,
    perfect_fit="legacy",
    optimizer="Nelder-Mead",
    max_iter=500,
    progress=None,
):
    """Fit a synthetic control estimator with predictor and donor weights.

    The implementation follows Abadie, Diamond and Hainmueller (2010):
    predictors are rescaled by their treated-plus-donor range, donor weights
    solve a simplex-constrained least-squares problem, and the outer V
    problem uses SciPy-compatible Nelder-Mead restarts when covariates are
    supplied. Inference is available from in-space placebos, Firpo-Possebom
    placebo inversion intervals and leave-one-donor-out refits. Requests for
    unsupported solvers, perfect-fit variants or non-convex predictor
    weighting without covariates return UnsupportedOperation.
    """
    y_arr = as_float_1d(y, "y")
    n = y_arr.shape[0]
    unit_arr = np.asarray(unit)
    time_arr = as_float_1d(time, "time")
    if unit_arr.ndim != 1 or unit_arr.shape[0] != n or time_arr.shape[0] != n:
        raise ValueError("y, unit and time must have the same length")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if float(penalization) < 0.0:
        raise ValueError("penalization must be non-negative")
    if str(perfect_fit).strip().lower() != "legacy":
        return UnsupportedOperation(
            "synthetic_control",
            "perfect_fit='exact_balance' is not implemented",
            alternatives=["use perfect_fit='legacy'"],
            supported_options=["legacy"],
        )
    if str(optimizer).strip().lower() != "nelder-mead":
        return UnsupportedOperation(
            "synthetic_control",
            "only the Nelder-Mead outer solver is implemented",
            alternatives=["use optimizer='Nelder-Mead'"],
            supported_options=["Nelder-Mead"],
        )
    v_key = str(v_method).strip().lower()
    if v_key not in ("auto", "equal", "regression", "nested"):
        raise ValueError("v_method must be auto, equal, regression or nested")
    units, times, mat = _pivot_outcome(y_arr, unit_arr, time_arr)
    time_codes = np.searchsorted(times, time_arr)
    unit_codes = np.searchsorted(units, unit_arr)
    treated_matches = np.where(units == treated_unit)[0]
    if treated_matches.size == 0:
        return UnsupportedOperation(
            "synthetic_control",
            "treated_unit is not present in the supplied panel",
            alternatives=["check treated_unit and unit identifiers"],
            supported_options=["complete panel for the treated unit"],
        )
    treated_idx = int(treated_matches[0])
    try:
        pre_mask = times < treatment_time
        post_mask = times >= treatment_time
    except TypeError:
        raise TypeError("treatment_time must be comparable with time")
    if int(pre_mask.sum()) < 2:
        return UnsupportedOperation(
            "synthetic_control",
            "at least two pre-treatment periods are required",
            alternatives=["choose an earlier treatment_time or add pre-period rows"],
            supported_options=["two or more pre-treatment periods"],
        )
    if int(post_mask.sum()) < 1:
        return UnsupportedOperation(
            "synthetic_control",
            "at least one post-treatment period is required",
            alternatives=["choose a later treatment_time or add post-period rows"],
            supported_options=["one or more post-treatment periods"],
        )
    y_treated = mat[treated_idx]
    if not np.all(np.isfinite(y_treated)):
        return UnsupportedOperation(
            "synthetic_control",
            "treated unit outcome has missing periods",
            alternatives=["complete the treated unit outcome series"],
            supported_options=["complete outcome for the treated unit"],
        )
    donor_indices = [j for j in range(units.size) if j != treated_idx]
    donor_units_all = [units[j] for j in donor_indices]
    valid = np.array([np.all(np.isfinite(mat[j])) for j in donor_indices], dtype=bool)
    dropped_donors = [donor_units_all[i] for i in range(len(donor_units_all)) if not valid[i]]
    donor_indices = [donor_indices[i] for i in range(len(donor_indices)) if valid[i]]
    donor_units = [units[j] for j in donor_indices]
    if len(donor_indices) < 1:
        return UnsupportedOperation(
            "synthetic_control",
            "no valid donor unit has a fully observed outcome series",
            alternatives=["add donor units without missing outcomes"],
            supported_options=["complete donor outcome series"],
        )
    if placebo and len(donor_indices) < 2:
        return UnsupportedOperation(
            "synthetic_control",
            "in-space placebo inference requires at least two valid donor units",
            alternatives=["add donor units", "pass placebo=False for a descriptive fit"],
            supported_options=["placebo=False or at least two donors"],
        )
    if leave_one_out and len(donor_indices) < 2:
        return UnsupportedOperation(
            "synthetic_control",
            "leave-one-donor-out refits require at least two valid donor units",
            alternatives=["add donor units", "pass leave_one_out=False"],
            supported_options=["leave_one_out=False or at least two donors"],
        )
    y_donors = mat[donor_indices].T
    if y_donors.shape[1] == 1:
        pass
    from ..shared.progress import resolve_progress, report

    total_steps = 1
    if placebo and len(donor_indices) >= 2:
        total_steps += len(donor_indices)
    if leave_one_out and len(donor_indices) >= 2:
        total_steps += len(donor_indices)
    reporter = resolve_progress(progress, "synthetic_control")
    done_steps = 0
    report(reporter, done_steps, total_steps)
    # Build predictor rows averaged over pre-treatment periods.
    pre_rows = pre_mask[time_codes]
    has_predictors = False
    if covariates is not None:
        if hasattr(covariates, "columns"):
            cov_names = [str(c) for c in covariates.columns]
            cov_raw = as_float_2d(covariates, "covariates")
        else:
            cov_raw = np.asarray(covariates, dtype=np.float64)
            if cov_raw.ndim == 1:
                cov_raw = cov_raw.reshape(-1, 1)
            if cov_raw.ndim != 2:
                raise ValueError("covariates must be two-dimensional")
            cov_names = ["x%d" % (j + 1) for j in range(cov_raw.shape[1])]
        if cov_raw.shape[0] != n:
            raise ValueError("covariates must have one row per observation")
        if cov_raw.shape[1] > 0:
            has_predictors = True
            all_indices = [treated_idx] + donor_indices
            X_cols = []
            for j_col in range(cov_raw.shape[1]):
                col_vals = []
                for idx in all_indices:
                    mask = pre_rows & (unit_codes == idx)
                    vals = cov_raw[mask, j_col]
                    if vals.size == 0 or not np.all(np.isfinite(vals)):
                        col_vals.append(float("nan"))
                    else:
                        col_vals.append(float(np.mean(vals)))
                X_cols.append(col_vals)
            X_full = np.asarray(X_cols, dtype=np.float64)
            if not np.all(np.isfinite(X_full)):
                return UnsupportedOperation(
                    "synthetic_control",
                    "predictor averages contain missing values for treated or donor units",
                    alternatives=["provide complete pre-treatment covariate coverage"],
                    supported_options=["complete predictor matrix"],
                )
            X_treated = X_full[:, 0]
            X_donors = X_full[:, 1:]
            predictor_names = ["%s[mean]" % name for name in cov_names]
    if not has_predictors:
        X_treated = y_treated[pre_mask].copy()
        X_donors = y_donors[pre_mask].copy()
        pre_times = times[pre_mask]
        predictor_names = ["y[%s]" % str(t) for t in pre_times]

    if v_key == "auto":
        resolved_v = "nested" if has_predictors else "equal"
    else:
        resolved_v = v_key
    if resolved_v == "regression" and not has_predictors:
        return UnsupportedOperation(
            "synthetic_control",
            "v_method='regression' requires covariates or special predictors",
            alternatives=["use v_method='equal' or 'auto' with outcome-only predictors"],
            supported_options=["equal", "nested with covariates"],
        )
    if standardize_predictors is None:
        standardize = bool(has_predictors)
    else:
        standardize = bool(standardize_predictors)

    def fit_core(Y1, Y0, X1, X0, run_nested, v_reg_ok=True):
        Y_pre_1 = Y1[pre_mask]
        Y_pre_0 = Y0[pre_mask]
        if resolved_v == "regression":
            V, scale = _regression_based_v(X1, X0, Y_pre_1, Y_pre_0)
            if V is None:
                raise ValueError("regression-based V is undefined for these predictors")
            X1s = X1 / scale
            X0s = X0 / scale[:, None]
            w = _inner_w_given_v(V, X1s, X0s, penalization=penalization)
            if penalization == 0.0:
                sqrt_v = np.sqrt(V)
                w = polish_simplex_weights(sqrt_v * X1s, sqrt_v[:, None] * X0s, w)
            r_outer = Y_pre_1 - Y_pre_0 @ w
            r_inner = X1s - X0s @ w
            return {
                "w": w,
                "v": V,
                "loss": float(r_outer @ r_outer),
                "inner_loss": float(np.sum(V * r_inner ** 2)),
                "scale": scale,
                "n_starts": 1,
                "converged": True,
                "best_start": "regression",
                "start_diagnostics": [],
            }
        if resolved_v == "equal" or not run_nested:
            if standardize:
                X1s, X0s, scale = _standardize_range(X1, X0)
            else:
                X1s, X0s = X1, X0
                scale = np.ones(X1.shape[0], dtype=np.float64)
            V = np.ones(X1.shape[0], dtype=np.float64)
            w = _inner_w_given_v(V, X1s, X0s, penalization=penalization)
            if penalization == 0.0:
                sqrt_v = np.sqrt(V)
                w = polish_simplex_weights(sqrt_v * X1s, sqrt_v[:, None] * X0s, w)
            r_outer = Y_pre_1 - Y_pre_0 @ w
            r_inner = X1s - X0s @ w
            return {
                "w": w,
                "v": V,
                "loss": float(r_outer @ r_outer),
                "inner_loss": float(np.sum(V * r_inner ** 2)),
                "scale": scale,
                "n_starts": 1,
                "converged": True,
                "best_start": resolved_v,
                "start_diagnostics": [],
            }
        return solve_synth_weights_adh(
            X1, X0, Y_pre_1, Y_pre_0,
            standardize=standardize,
            n_random_starts=n_random_starts,
            penalization=penalization,
            random_state=random_state,
            max_iter=max_iter,
        )

    solver = fit_core(y_treated, y_donors, X_treated, X_donors,
                      run_nested=(resolved_v == "nested"))
    done_steps += 1
    report(reporter, done_steps, total_steps)
    weights = solver["w"]
    V = solver["v"]
    y_synth = y_donors @ weights
    gap = y_treated - y_synth
    att = float(np.mean(gap[post_mask]))
    pre_mspe = float(np.mean(gap[pre_mask] ** 2))
    post_mspe = float(np.mean(gap[post_mask] ** 2))
    ratio_treated = (
        math.sqrt(post_mspe) / math.sqrt(pre_mspe) if pre_mspe > 1e-10 else float("inf")
    )

    # In-space placebo refits use the same solver settings as the main fit.
    placebo_out = {}
    if placebo and len(donor_units) >= 2:
        Y_all = np.column_stack([y_treated[:, None], y_donors])
        X_all = np.column_stack([X_treated[:, None], X_donors])
        atts = []
        pre_mspes = []
        post_mspes = []
        ratios = []
        gap_cols = []
        p_units = []
        weight_on_treated = []
        failures = []
        for i in range(len(donor_units)):
            idx = i + 1
            try:
                Y_p = Y_all[:, idx]
                donors_idx = [j for j in range(Y_all.shape[1]) if j != idx]
                Y_p_donors = Y_all[:, donors_idx]
                if has_predictors:
                    X_p = X_all[:, idx]
                    X_p_donors = X_all[:, donors_idx]
                else:
                    X_p = Y_p[pre_mask]
                    X_p_donors = Y_p_donors[pre_mask]
                sol_p = fit_core(Y_p, Y_p_donors, X_p, X_p_donors,
                                 run_nested=(resolved_v == "nested"))
                w_p = sol_p["w"]
                synth_p = Y_p_donors @ w_p
                gap_p = Y_p - synth_p
                pre_p = float(np.mean(gap_p[pre_mask] ** 2))
                post_p = float(np.mean(gap_p[post_mask] ** 2))
                att_p = float(np.mean(gap_p[post_mask]))
                if pre_p > 1e-10:
                    ratio_p = math.sqrt(post_p) / math.sqrt(pre_p)
                else:
                    ratio_p = float("inf") if post_p > 0.0 else 0.0
                atts.append(att_p)
                pre_mspes.append(pre_p)
                post_mspes.append(post_p)
                ratios.append(ratio_p)
                gap_cols.append(gap_p)
                p_units.append(donor_units[i])
                weight_on_treated.append(float(w_p[0]))
            except Exception as exc:
                failures.append({
                    "unit": donor_units[i],
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                })
            done_steps += 1
            report(reporter, done_steps, total_steps)
        if ratios:
            pvalue = _placebo_rank_pvalue(ratio_treated, ratios)
            se = float(np.std(atts)) if len(atts) > 1 else 0.0
            ci_perm = _placebo_inversion_ci(
                gap, np.column_stack(gap_cols), np.asarray(weight_on_treated),
                pre_mask, post_mask, alpha=alpha,
            )
            placebo_out = {
                "units": p_units,
                "atts": atts,
                "pre_mspes": pre_mspes,
                "post_mspes": post_mspes,
                "ratios": ratios,
                "gaps": np.column_stack(gap_cols),
                "weight_on_treated": np.asarray(weight_on_treated),
                "failures": failures,
            }
        else:
            pvalue = float("nan")
            se = float(np.std(gap[post_mask]) / max(math.sqrt(int(post_mask.sum())), 1.0))
            ci_perm = (float("nan"), float("nan"))
    else:
        pvalue = float("nan")
        se = float(np.std(gap[post_mask]) / max(math.sqrt(int(post_mask.sum())), 1.0))
        ci_perm = (float("nan"), float("nan"))

    z_crit = normal_ppf(1.0 - alpha / 2.0)
    ci_normal = (att - z_crit * se, att + z_crit * se)
    if ci_perm is not None and not np.isnan(ci_perm).any():
        ci = ci_perm
        ci_method = "placebo_inversion"
    else:
        ci = ci_normal
        ci_method = "placebo_sd"

    loo_out = {}
    if leave_one_out and len(donor_units) >= 2:
        fits = []
        for omit_pos in range(len(donor_units)):
            keep = [j for j in range(len(donor_units)) if j != omit_pos]
            Y_d = y_donors[:, keep]
            X_d = X_donors[:, keep] if has_predictors else y_donors[pre_mask][:, keep]
            if resolved_v == "nested":
                X1_use = X_treated
            else:
                X1_use = X_treated
            try:
                sol_loo = fit_core(y_treated, Y_d, X1_use, X_d,
                                   run_nested=(resolved_v == "nested"))
                w_loo = sol_loo["w"]
                synth_loo = Y_d @ w_loo
                gap_loo = y_treated - synth_loo
                w_full_keep = weights[keep]
                fits.append({
                    "omitted_donor": donor_units[omit_pos],
                    "att": float(np.mean(gap_loo[post_mask])),
                    "pre_mspe": float(np.mean(gap_loo[pre_mask] ** 2)),
                    "post_mspe": float(np.mean(gap_loo[post_mask] ** 2)),
                    "weight_l1_change": float(np.sum(np.abs(w_loo - w_full_keep))),
                    "max_weight": float(np.max(w_loo)) if w_loo.size else 0.0,
                })
            except Exception as exc:
                fits.append({
                    "omitted_donor": donor_units[omit_pos],
                    "error": "%s: %s" % (type(exc).__name__, exc),
                })
            done_steps += 1
            report(reporter, done_steps, total_steps)
        loo_out = {"fits": fits}
    elif leave_one_out:
        loo_out = {"fits": []}

    predictor_balance = []
    X_synth = X_donors @ weights
    for j, name in enumerate(predictor_names):
        predictor_balance.append({
            "predictor": name,
            "treated": float(X_treated[j]),
            "synthetic": float(X_synth[j]),
            "donor_mean": float(np.mean(X_donors[j])) if X_donors.shape[1] else float("nan"),
        })

    return SyntheticControlResult(
        att=att,
        se=se,
        pvalue=pvalue,
        ci=ci,
        ci_normal=ci_normal,
        ci_method=ci_method,
        alpha=alpha,
        times=times,
        pre_mask=pre_mask,
        treated=y_treated,
        synthetic=y_synth,
        gap=gap,
        weights={str(u): float(w) for u, w in zip(donor_units, weights)},
        donors=donor_units,
        v_weights=[float(v) for v in V],
        predictor_names=predictor_names,
        predictor_balance=predictor_balance,
        pre_mspe=pre_mspe,
        post_mspe=post_mspe,
        rmspe_ratio=ratio_treated,
        solver=solver,
        placebo=placebo_out,
        leave_one_out=loo_out,
        dropped_donors=dropped_donors,
        n_obs=n,
        treated_unit=treated_unit,
        treatment_time=treatment_time,
        covariates_used=has_predictors,
        v_method=resolved_v,
    )