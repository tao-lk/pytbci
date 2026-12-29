"""Structural equation models: covariance-based and partial least squares.

The module provides two complementary SEM engines in pure NumPy:

``cbsem`` estimates a latent or observed path model by normal-theory maximum
likelihood. The model syntax follows lavaan: ``=~`` loadings, ``~``
regressions, ``~~`` residual covariances, ``~ 1`` intercepts and ``:=``
defined effects. Standard errors use the expected information matrix, with an
optional sandwich estimator robust to non-normal fourth moments. Fit indices
follow the maximum-likelihood conventions used by lavaan.

``plssem`` estimates a composite-based structural model by the PLS-SEM
algorithm of Wold and Lohmoller. Measurement blocks support reflective Mode A
with ``=~`` and formative Mode B with ``<~``. The path weighting scheme is the
default inner scheme, and standard PLS-SEM diagnostics are reported: outer
loadings, weights, AVE, composite reliability, Cronbach alpha, discriminant
validity, effect sizes, VIF and bootstrap inference.

Both engines use listwise-complete numeric data and never change row order.
"""
from __future__ import annotations

import ast
import math
import re
from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import format_float, format_pvalue
from ._distributions import chi2_pvalue, chi2_sf, normal_ppf

_NAME = r"[A-Za-z_][A-Za-z0-9_.]*"


def _finite_rows(cols: Dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    if not names:
        raise ValueError("at least one observed variable is required")
    arrays = []
    for name in names:
        if name not in cols:
            raise ValueError("variable %r is missing from data" % name)
        arr = np.asarray(cols[name], dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("variable %r has no observations" % name)
        arrays.append(arr)
    n = arrays[0].size
    for arr in arrays:
        if arr.size != n:
            raise ValueError("all variables must have the same number of rows")
    mask = np.ones(n, dtype=bool)
    for arr in arrays:
        mask &= np.isfinite(arr)
    return mask


def _collect_columns(data, variables=None) -> Tuple[Dict[str, np.ndarray], int]:
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):
        names = [str(c) for c in data.columns] if variables is None else [str(v) for v in variables]
        cols = {}
        for name in names:
            if name not in data.columns:
                raise ValueError("variable %r is missing from data" % name)
            cols[name] = np.asarray(data[name], dtype=np.float64).reshape(-1)
        return cols, int(len(data))
    if isinstance(data, dict):
        cols = {}
        for key, value in data.items():
            cols[str(key)] = np.asarray(value, dtype=np.float64).reshape(-1)
        n = len(next(iter(cols.values()))) if cols else 0
        for arr in cols.values():
            if arr.size != n:
                raise ValueError("all variables must have the same number of rows")
        return cols, n
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("data must be a mapping, a DataFrame or a 2D array")
    if variables is None:
        raise ValueError("variables is required when data is a NumPy array")
    names = [str(v) for v in variables]
    if arr.shape[1] != len(names):
        raise ValueError("variables must match the number of columns")
    return {name: arr[:, j] for j, name in enumerate(names)}, int(arr.shape[0])


def _parse_modifier(term: str) -> Tuple[str, Optional[str], Optional[float]]:
    term = term.strip()
    if "*" not in term:
        return term.replace(" ", ""), None, None
    mod, var = [t.strip() for t in term.split("*", 1)]
    var = var.replace(" ", "")
    if mod == "NA":
        return var, None, float("nan")
    try:
        return var, None, float(mod)
    except ValueError:
        if not re.fullmatch(_NAME, mod):
            raise ValueError("cannot read modifier %r in term %r" % (mod, term))
        return var, mod, None


def _parse_model(model: str) -> Dict[str, Any]:
    loadings: List[Tuple[str, str, Optional[str], Optional[float]]] = []
    regressions: List[Tuple[str, str, Optional[str], Optional[float]]] = []
    covariances: List[Tuple[str, str, Optional[str], Optional[float]]] = []
    intercepts: List[Tuple[str, Optional[str], Optional[float]]] = []
    defined: List[Tuple[str, str]] = []
    statements = []
    for raw in str(model).replace(";", "\n").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            statements.append(line)
    if not statements:
        raise ValueError("the model is empty")
    for line in statements:
        if ":=" in line:
            name, expr = [t.strip() for t in line.split(":=", 1)]
            if not re.fullmatch(_NAME, name):
                raise ValueError("invalid defined parameter name %r" % name)
            defined.append((name, expr))
        elif "<~" in line:
            raise ValueError("<~ is reserved for plssem; cbsem uses =~ loadings")
        elif "=~" in line:
            lhs, rhs = [t.strip() for t in line.split("=~", 1)]
            if not re.fullmatch(_NAME, lhs):
                raise ValueError("cannot read left-hand side of %r" % line)
            for term in rhs.split("+"):
                var, label, fixed = _parse_modifier(term)
                if not re.fullmatch(_NAME, var):
                    raise ValueError("cannot read variable %r in %r" % (var, line))
                loadings.append((lhs, var, label, fixed))
        elif "~~" in line:
            lhs, rhs = [t.strip() for t in line.split("~~", 1)]
            if not re.fullmatch(_NAME, lhs):
                raise ValueError("cannot read left-hand side of %r" % line)
            for term in rhs.split("+"):
                var, label, fixed = _parse_modifier(term)
                if not re.fullmatch(_NAME, var):
                    raise ValueError("cannot read variable %r in %r" % (var, line))
                covariances.append((lhs, var, label, fixed))
        elif "~" in line:
            lhs, rhs = [t.strip() for t in line.split("~", 1)]
            if not re.fullmatch(_NAME, lhs):
                raise ValueError("cannot read left-hand side of %r" % line)
            for term in rhs.split("+"):
                var, label, fixed = _parse_modifier(term)
                if var == "1":
                    intercepts.append((lhs, label, fixed))
                elif var == "0":
                    intercepts.append((lhs, label, 0.0))
                elif re.fullmatch(_NAME, var):
                    regressions.append((lhs, var, label, fixed))
                else:
                    raise ValueError("cannot read variable %r in %r" % (var, line))
        else:
            raise ValueError("cannot read model line %r" % line)
    if not regressions and not loadings:
        raise ValueError("the model has neither a regression nor a latent variable")
    return {
        "loadings": loadings,
        "regressions": regressions,
        "covariances": covariances,
        "intercepts": intercepts,
        "defined": defined,
    }


def _safe_eval(expr: str, values: Dict[str, float]) -> float:
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError("label %r is not defined" % node.id)
            return float(values[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
        raise ValueError("cannot evaluate definition %r" % expr)

    tree = ast.parse(expr.strip().replace("^", "**"), mode="eval")
    return walk(tree)


def _ncx2_sf(x: float, df: int, ncp: float) -> float:
    if ncp <= 0.0:
        return float(chi2_sf(x, df))
    if x <= 0.0:
        return 1.0
    term = math.exp(-0.5 * ncp)
    total = 0.0
    for j in range(10000):
        total += term * chi2_sf(x, df + 2 * j)
        if j > 0 and term < 1e-15 * max(total, 1e-300):
            break
        term *= 0.5 * ncp / (j + 1.0)
    return min(1.0, max(0.0, total))


def _ncp(chisq: float, df: int, target: float) -> float:
    if df <= 0:
        return 0.0
    if chi2_sf(chisq, df) >= target:
        return 0.0
    hi = max(chisq, 1.0)
    while _ncx2_sf(chisq, df, hi) < target:
        hi *= 2.0
        if hi > 1e7:
            break
    lo = 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _ncx2_sf(chisq, df, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bfgs_minimize(fun, x0: np.ndarray, *, max_iter: int, tol: float,
                   callback=None) -> Tuple[np.ndarray, float, np.ndarray, int]:
    n = x0.size
    x = x0.copy()
    f, g = fun(x)
    if not np.isfinite(f):
        raise ValueError("objective is not finite at the starting values")
    if n == 0:
        return x, f, g, 0
    H = np.eye(n)
    nit = 0
    for it in range(1, int(max_iter) + 1):
        nit = it
        if callback is not None:
            callback(it, int(max_iter), {"stage": "bfgs"})
        if np.max(np.abs(g)) <= tol:
            break
        direction = -(H @ g)
        if float(direction @ g) >= 0.0:
            H = np.eye(n)
            direction = -g
        step = 1.0
        accepted = False
        while step > 1e-14:
            cand = x + step * direction
            fc, gc = fun(cand)
            if np.isfinite(fc) and fc <= f + 1e-4 * step * float(g @ direction):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        s = cand - x
        y = gc - g
        sy = float(s @ y)
        if sy > 1e-12 * max(1.0, float(np.linalg.norm(s) * np.linalg.norm(y))):
            rho = 1.0 / sy
            eye = np.eye(n)
            V = eye - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)
        x, f, g = cand, fc, gc
        if np.max(np.abs(g)) <= tol or np.linalg.norm(s) <= tol * (1.0 + np.linalg.norm(x)):
            break
    return x, f, g, nit


class SEMResult(object):
    """Fitted covariance-based structural equation model."""

    def __init__(self, *, params, fit, implied_cov, sample_cov, vcov, r2,
                 latent_cov, factor_scores, implied_mean, n_obs, n_dropped,
                 model, se, standardized_names):
        self.params = list(params)
        self.fit = dict(fit)
        self.implied_cov = np.asarray(implied_cov, dtype=np.float64)
        self.sample_cov = np.asarray(sample_cov, dtype=np.float64)
        self.vcov = np.asarray(vcov, dtype=np.float64)
        self.r2 = dict(r2)
        self.latent_cov = np.asarray(latent_cov, dtype=np.float64)
        self.factor_scores = dict(factor_scores or {})
        self.implied_mean = None if implied_mean is None else np.asarray(implied_mean, dtype=np.float64)
        self.n_obs = int(n_obs)
        self.n_dropped = int(n_dropped)
        self.model = str(model)
        self.se = str(se)
        self.standardized_names = list(standardized_names)
        self.method = "cbsem"

    @property
    def estimates(self):
        return {(row["lhs"], row["op"], row["rhs"]): row["est"] for row in self.params}

    def parameter_table(self):
        return [dict(row) for row in self.params]

    def to_dict(self):
        return {
            "method": self.method,
            "model": self.model,
            "se": self.se,
            "n_obs": self.n_obs,
            "n_dropped": self.n_dropped,
            "params": [dict(row) for row in self.params],
            "fit": dict(self.fit),
            "r2": dict(self.r2),
            "latent_cov": self.latent_cov.tolist(),
            "implied_cov": self.implied_cov.tolist(),
            "sample_cov": self.sample_cov.tolist(),
            "implied_mean": None if self.implied_mean is None else self.implied_mean.tolist(),
            "factor_scores": {k: np.asarray(v).tolist() for k, v in self.factor_scores.items()},
        }

    def summary(self, digits=4):
        lines = [
            "Covariance-based SEM",
            "Observations: %d" % self.n_obs,
            "Estimator: maximum likelihood with %s standard errors" % self.se,
            "Chi-square: %s on %d df, p=%s" % (
                format_float(self.fit.get("chisq"), digits),
                int(self.fit.get("df", 0)),
                format_pvalue(self.fit.get("pvalue")),
            ),
            "CFI: %s  TLI: %s  RMSEA: %s  SRMR: %s" % (
                format_float(self.fit.get("cfi"), digits),
                format_float(self.fit.get("tli"), digits),
                format_float(self.fit.get("rmsea"), digits),
                format_float(self.fit.get("srmr"), digits),
            ),
            "",
            "%-18s %-4s %-16s %10s %10s %8s %8s" % (
                "lhs", "op", "rhs", "est", "se", "z", "p",
            ),
        ]
        for row in self.params:
            lines.append("%-18s %-4s %-16s %10s %10s %8s %8s" % (
                row["lhs"], row["op"], row["rhs"],
                format_float(row["est"], digits),
                format_float(row["se"], digits),
                format_float(row["z"], digits),
                format_pvalue(row["pvalue"]),
            ))
        return "\n".join(lines)

    def __repr__(self):
        return "SEMResult(n_obs=%d, chisq=%r, df=%r)" % (
            self.n_obs, self.fit.get("chisq"), self.fit.get("df")
        )


def cbsem(model, data, *, variables=None, se="standard", alpha=0.05,
          meanstructure=False, std_lv=False, auto_cov_y=False,
          max_iter=2000, tol=1e-10, progress=None):
    """Fit a covariance-based structural equation model by ML.

    Parameters mirror ``lavaan::sem`` for single-group complete data. The
    return object carries the parameter table, standard errors, robust
    sandwich option, fit indices, standardized estimates, latent covariance,
    factor scores and R-squared values.
    """
    if se not in ("standard", "robust"):
        raise ValueError("se must be 'standard' or 'robust'")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be positive")
    if float(tol) <= 0.0:
        raise ValueError("tol must be positive")
    spec = _parse_model(model)
    loadings = spec["loadings"]
    regressions = spec["regressions"]
    latents = []
    for lat, _, _, _ in loadings:
        if lat not in latents:
            latents.append(lat)
    cols, n_all = _collect_columns(data, variables)
    for lat in latents:
        if lat in cols:
            raise ValueError("latent variable %r has the name of an observed column" % lat)
    lat_set = set(latents)
    indicators = {ind for _, ind, _, _ in loadings}
    lhs_reg = {lhs for lhs, _, _, _ in regressions}
    rhs_reg = {var for _, var, _, _ in regressions}
    seen = []
    for _, ind, _, _ in loadings:
        seen.append(ind)
    for lhs, _, _, _ in regressions:
        seen.append(lhs)
    for _, var, _, _ in regressions:
        seen.append(var)
    for a, b, _, _ in spec["covariances"]:
        seen.extend([a, b])
    for var, _, _ in spec["intercepts"]:
        seen.append(var)
    observed = []
    for v in seen:
        if v not in lat_set and v not in observed:
            observed.append(v)
    ov_x = [v for v in observed if v in rhs_reg and v not in lhs_reg and v not in indicators]
    ov_y = [v for v in observed if v not in ov_x]
    names = ov_y + ov_x + latents
    q, k, n_lat = len(ov_y), len(ov_x), len(latents)
    p = q + k
    m = p + n_lat
    idx = {v: i for i, v in enumerate(names)}
    is_x = np.zeros(m, dtype=bool)
    is_x[q:p] = True
    is_lat = np.zeros(m, dtype=bool)
    is_lat[p:] = True
    obs_names = ov_y + ov_x
    mask = _finite_rows(cols, obs_names)
    n_dropped = int(mask.size - int(mask.sum()))
    n = int(mask.sum())
    if n <= p + 1:
        raise ValueError("insufficient complete rows: %d for %d variables" % (n, p))
    Z = np.column_stack([np.asarray(cols[v], dtype=np.float64)[mask] for v in obs_names])
    zbar = Z.mean(axis=0)
    Zc = Z - zbar
    S = Zc.T @ Zc / n
    S = 0.5 * (S + S.T)
    if np.linalg.matrix_rank(S) < p:
        raise ValueError("sample covariance matrix is singular; remove dependent columns")
    Sxx = S[q:, q:] if k else np.zeros((0, 0))
    mean_on = bool(meanstructure or spec["intercepts"])

    entries = []
    label_to_free: Dict[str, int] = {}
    n_free = 0

    def add(kind, i, j, label, fixed):
        nonlocal n_free
        entry = {"kind": kind, "i": int(i), "j": int(j), "label": label or "", "fixed": fixed}
        if fixed is not None:
            entry["free"] = None
        elif label and label in label_to_free:
            entry["free"] = label_to_free[label]
        else:
            entry["free"] = n_free
            if label:
                label_to_free[label] = n_free
            n_free += 1
        entries.append(entry)

    def free_or(fixed, default):
        if fixed is None:
            return default
        return None if math.isnan(fixed) else fixed

    paths = set()
    first_of = set()
    merged = {}
    for lat, ind, label, fixed in loadings:
        key = (lat, ind)
        if key in merged:
            slot = merged[key]
            slot[0] = label or slot[0]
            slot[1] = fixed if fixed is not None else slot[1]
        else:
            merged[key] = [label, fixed]
    for (lat, ind), (label, fixed) in merged.items():
        if lat == ind:
            raise ValueError("%r is its own indicator" % lat)
        if ind not in idx:
            raise ValueError("indicator %r is not in the model" % ind)
        default = None
        if lat not in first_of:
            first_of.add(lat)
            if not std_lv:
                default = 1.0
        paths.add((idx[ind], idx[lat]))
        add("load", idx[ind], idx[lat], label, free_or(fixed, default))
    for lhs, var, label, fixed in regressions:
        if lhs == var:
            raise ValueError("%r is regressed on itself" % lhs)
        if lhs not in idx or var not in idx:
            raise ValueError("unknown variable in %s ~ %s" % (lhs, var))
        if (idx[lhs], idx[var]) in paths:
            raise ValueError("path %s ~ %s appears twice" % (lhs, var))
        paths.add((idx[lhs], idx[var]))
        add("reg", idx[lhs], idx[var], label, free_or(fixed, None))

    explicit_var = {}
    cov_pairs = set()
    for a, b, label, fixed in spec["covariances"]:
        if a not in idx or b not in idx:
            raise ValueError("unknown variable in %s ~~ %s" % (a, b))
        ia, ib = idx[a], idx[b]
        if is_x[ia] and is_x[ib]:
            continue
        if is_x[ia] or is_x[ib]:
            raise ValueError("%s ~~ %s relates a disturbance to an exogenous variable" % (a, b))
        if ia == ib:
            explicit_var[ia] = (label, fixed)
            continue
        pair = (max(ia, ib), min(ia, ib))
        if pair in cov_pairs:
            continue
        cov_pairs.add(pair)
        add("psi", ia, ib, label, free_or(fixed, None))

    dependent = {idx[v] for v in lhs_reg} | {idx[v] for v in indicators}
    lv_exo = [idx[v] for v in latents if idx[v] not in dependent]
    auto_groups = [lv_exo]
    if auto_cov_y:
        auto_groups.append([
            idx[v] for v in ov_y + latents
            if v in lhs_reg and v not in rhs_reg and v not in indicators
        ])
    for group in auto_groups:
        for a_pos, ia in enumerate(group):
            for ib in group[a_pos + 1:]:
                pair = (max(ia, ib), min(ia, ib))
                if pair not in cov_pairs:
                    cov_pairs.add(pair)
                    add("psi", ia, ib, None, None)
    for i in list(range(q)) + list(range(p, m)):
        label, fixed = explicit_var.get(i, (None, None))
        default = 1.0 if (std_lv and is_lat[i]) else None
        add("psi", i, i, label, free_or(fixed, default))

    if mean_on:
        explicit_int = {idx[v]: (lab, fx) for v, lab, fx in spec["intercepts"] if v in idx}
        for v, _, _ in spec["intercepts"]:
            if v not in idx:
                raise ValueError("%r in intercept statement is not in the model" % v)
            if is_x[idx[v]]:
                raise ValueError("exogenous variable %r has a fixed sample mean" % v)
        for i in list(range(q)) + list(range(p, m)):
            label, fixed = explicit_int.get(i, (None, None))
            default = 0.0 if is_lat[i] else None
            if i in explicit_int and fixed is None:
                default = None
            add("int", i, i, label, free_or(fixed, default))

    n_moments = p * (p + 1) // 2 - k * (k + 1) // 2 + (q if mean_on else 0)
    df_model = n_moments - n_free
    if df_model < 0:
        raise ValueError("model is not identified: %d free parameters for %d moments" % (n_free, n_moments))

    def matrices(theta):
        B = np.zeros((m, m))
        Psi = np.zeros((m, m))
        a0 = np.zeros(m)
        if k:
            Psi[q:p, q:p] = Sxx
            a0[q:p] = zbar[q:]
        for e in entries:
            val = e["fixed"] if e["free"] is None else float(theta[e["free"]])
            if e["kind"] in ("load", "reg"):
                B[e["i"], e["j"]] = val
            elif e["kind"] == "psi":
                Psi[e["i"], e["j"]] = val
                Psi[e["j"], e["i"]] = val
            else:
                a0[e["i"]] = val
        return B, Psi, a0

    def implied(theta):
        B, Psi, a0 = matrices(theta)
        A = np.linalg.inv(np.eye(m) - B)
        full = A @ Psi @ A.T
        eta = A @ a0
        return {
            "A": A, "Psi": Psi, "full": full, "eta": eta,
            "Sigma": full[:p, :p], "mu": eta[:p],
        }

    def jacobian(mom):
        A, full, eta = mom["A"], mom["full"], mom["eta"]
        dS = np.zeros((n_free, p, p))
        dM = np.zeros((n_free, p))
        for e in entries:
            f = e["free"]
            if f is None:
                continue
            i, j = e["i"], e["j"]
            if e["kind"] in ("load", "reg"):
                half = np.outer(A[:p, i], full[j, :p])
                dS[f] += half + half.T
                dM[f] += A[:p, i] * eta[j]
            elif e["kind"] == "psi":
                d = np.outer(A[:p, i], A[:p, j])
                dS[f] += d if i == j else d + d.T
            else:
                dM[f] += A[:p, i]
        return dS, dM

    logdet_S = float(np.linalg.slogdet(S)[1])
    bad = (1e10, np.zeros(n_free))

    def objective(theta):
        try:
            mom = implied(theta)
            Sigma = mom["Sigma"]
            sgn, logdet = np.linalg.slogdet(Sigma)
            if sgn <= 0 or not np.isfinite(logdet):
                return bad
            Sinv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            return bad
        dS, dM = jacobian(mom)
        F = logdet + float(np.trace(S @ Sinv)) - logdet_S - p
        G = Sinv @ (Sigma - S) @ Sinv
        if mean_on:
            d = zbar - mom["mu"]
            w = Sinv @ d
            F += float(d @ w)
            G = G - np.outer(w, w)
            grad = np.einsum("ij,kij->k", G, dS) - 2.0 * dM @ w
        else:
            grad = np.einsum("ij,kij->k", G, dS)
        return float(F), grad

    def information(mom):
        dS, dM = jacobian(mom)
        Sinv = np.linalg.inv(mom["Sigma"])
        info = 0.5 * np.einsum("aij,jk,bkl,li->ab", dS, Sinv, dS, Sinv)
        if mean_on:
            info = info + dM @ Sinv @ dM.T
        return np.asarray(info, dtype=np.float64)

    theta0 = np.zeros(n_free)
    for e in entries:
        f = e["free"]
        if f is None:
            continue
        i, j = e["i"], e["j"]
        if e["kind"] == "load":
            theta0[f] = 1.0
        elif e["kind"] == "psi" and i == j:
            theta0[f] = 1.0 if is_lat[i] else 0.5 * max(S[i, i], 1e-6)
        elif e["kind"] == "int" and not is_lat[i]:
            theta0[f] = zbar[i]
    # Free variances are optimized on a log scale: SEM likelihood is unbounded
    # when a residual variance crosses zero while Sigma stays positive definite,
    # and unconstrained BFGS can drift into that non-interpretable region.
    variance_free = [
        e["free"] for e in entries
        if e["free"] is not None and e["kind"] == "psi" and e["i"] == e["j"]
    ]

    def naturalize(phi):
        theta = np.array(phi, dtype=np.float64, copy=True)
        for f in variance_free:
            theta[f] = float(np.exp(np.clip(theta[f], -30.0, 30.0)))
        return theta

    def objective_phi(phi):
        theta = naturalize(phi)
        F, grad = objective(theta)
        for f in variance_free:
            grad[f] *= theta[f]
        return F, grad

    def information_phi(mom, phi):
        info = information(mom)
        theta = naturalize(phi)
        scale = np.ones(n_free)
        for f in variance_free:
            scale[f] = theta[f]
        return (scale[:, None] * info) * scale[None, :]

    reporter = None
    try:
        from ..shared.progress import resolve_progress, report
        reporter = resolve_progress(progress, "cbsem")
    except Exception:
        reporter = None

    if n_free:
        def cb(iteration, total, info):
            if reporter is not None:
                report(reporter, iteration, total, info)

        phi0 = theta0.copy()
        for f in variance_free:
            phi0[f] = np.log(max(theta0[f], 1e-6))
        phi, F_min, grad_phi, nit = _bfgs_minimize(
            objective_phi, phi0, max_iter=max_iter, tol=min(tol, 1e-9), callback=cb
        )
        for _ in range(100):
            F_cur, grad_phi = objective_phi(phi)
            if F_cur >= 1e10:
                break
            try:
                mom_cur = implied(naturalize(phi))
                step = np.linalg.solve(2.0 * information_phi(mom_cur, phi), grad_phi)
            except np.linalg.LinAlgError:
                break
            scale = 1.0
            moved = False
            while scale > 1e-7:
                cand = phi - scale * step
                F_new, _ = objective_phi(cand)
                if np.isfinite(F_new) and F_new <= F_cur + 1e-13:
                    phi, moved = cand, True
                    break
                scale *= 0.5
            if not moved or np.max(np.abs(scale * step)) < 1e-12:
                break
        theta = naturalize(phi)
        F_min, grad = objective(theta)
        if F_min >= 1e10 or np.max(np.abs(grad)) > 1e-5:
            raise ValueError(
                "SEM likelihood did not converge; largest gradient %.3e" % float(np.max(np.abs(grad)))
            )
    else:
        theta = theta0
        F_min, grad = objective(theta)
        nit = 0
    F_min = max(float(F_min), 0.0)
    mom = implied(theta)
    Sigma = mom["Sigma"]
    Psi = mom["Psi"]
    full = mom["full"]
    Sinv = np.linalg.inv(Sigma)

    dS, dM = jacobian(mom) if n_free else (np.zeros((0, p, p)), np.zeros((0, p)))
    info = information(mom) if n_free else np.zeros((0, 0))
    if n_free:
        try:
            info_inv = np.linalg.inv(info)
        except np.linalg.LinAlgError as exc:
            raise ValueError("information matrix is singular; model is not identified") from exc
        if np.linalg.cond(info) > 1e13:
            raise ValueError("information matrix is singular to working precision")
    else:
        info_inv = np.zeros((0, 0))

    rows_i, cols_i = np.tril_indices(p)
    robust = se == "robust"
    Gamma = None
    robust_extra = None
    if robust:
        D = np.einsum("ni,nj->nij", Zc, Zc)[:, rows_i, cols_i]
        first = Z.copy()
        if k:
            beta_yx = np.linalg.solve(Sxx, S[q:, :q])
            R = Zc.copy()
            R[:, :q] = Zc[:, :q] - Zc[:, q:] @ beta_yx
            T = np.eye(p)
            T[:q, q:] = beta_yx.T
            Dr = np.einsum("ni,nj->nij", R, R)
            Dr[:, q:, q:] = Sxx
            D = np.einsum("ai,nij,bj->nab", T, Dr, T)[:, rows_i, cols_i]
            first[:, :q] = zbar[:q] + R[:, :q]
            first[:, q:] = zbar[q:]
        mult = np.where(rows_i == cols_i, 1.0, 2.0)
        Wv = 0.25 * np.outer(mult, mult) * (
            Sinv[np.ix_(rows_i, rows_i)] * Sinv[np.ix_(cols_i, cols_i)]
            + Sinv[np.ix_(rows_i, cols_i)] * Sinv[np.ix_(cols_i, rows_i)]
        )
        Jv = dS[:, rows_i, cols_i]
        if mean_on:
            stat = np.hstack([first, D])
            W = np.zeros((p + len(rows_i), p + len(rows_i)))
            W[:p, :p] = Sinv
            W[p:, p:] = Wv
            Delta = np.hstack([dM, Jv])
        else:
            stat, W, Delta = D, Wv, Jv
        sc = stat - stat.mean(axis=0)
        Gamma = sc.T @ sc / n
        if n_free:
            vcov = info_inv @ (Delta @ W @ Gamma @ W @ Delta.T) @ info_inv / n
            robust_extra = (W, Delta, Gamma)
        else:
            vcov = np.zeros((0, 0))
            robust_extra = (W, Delta, Gamma)
    else:
        vcov = info_inv / n

    sd_full = np.sqrt(np.clip(np.diag(full), 1e-300, None))
    z_crit = float(normal_ppf(1.0 - alpha / 2.0))
    records = []
    std_by_label = {}

    def label_values(th):
        out = {lab: float(th[i]) for lab, i in label_to_free.items()}
        for e in entries:
            if e["label"] and e["free"] is None:
                out[e["label"]] = float(e["fixed"])
        return out

    def record(lhs, op, rhs, label, est, se_val, std_all):
        if not np.isfinite(se_val) or se_val <= 0:
            zval = pval = float("nan")
            se_out = 0.0 if se_val == 0 else float("nan")
            lo = hi = est if se_val == 0 else float("nan")
        else:
            se_out = float(se_val)
            zval = est / se_out
            pval = float(math.erfc(abs(zval) / math.sqrt(2.0)))
            lo, hi = est - z_crit * se_out, est + z_crit * se_out
        records.append({
            "lhs": lhs, "op": op, "rhs": rhs, "label": label,
            "est": float(est), "se": se_out, "z": zval, "pvalue": pval,
            "ci_lower": lo, "ci_upper": hi, "std_all": float(std_all),
        })

    def se_of(e):
        if e["free"] is None:
            return 0.0
        return float(math.sqrt(max(vcov[e["free"], e["free"]], 0.0)))

    def emit(e):
        est = e["fixed"] if e["free"] is None else float(theta[e["free"]])
        i, j = e["i"], e["j"]
        if e["kind"] == "load":
            std = est * sd_full[j] / sd_full[i]
            record(names[j], "=~", names[i], e["label"], est, se_of(e), std)
        elif e["kind"] == "reg":
            std = est * sd_full[j] / sd_full[i]
            record(names[i], "~", names[j], e["label"], est, se_of(e), std)
        elif e["kind"] == "psi":
            if i == j:
                std = est / (sd_full[i] * sd_full[i])
            else:
                std = est / math.sqrt(abs(Psi[i, i] * Psi[j, j]))
            record(names[i], "~~", names[j], e["label"], est, se_of(e), std)
        else:
            std = est / sd_full[i]
            record(names[i], "~1", "", e["label"], est, se_of(e), std)
        if e["label"]:
            std_by_label.setdefault(e["label"], float(std))

    for kind in ("load", "reg", "psi"):
        for e in entries:
            if e["kind"] == kind:
                emit(e)
    for a_pos in range(k):
        for b_pos in range(a_pos, k):
            i, j = q + a_pos, q + b_pos
            record(names[i], "~~", names[j], "", S[i, j], 0.0,
                   S[i, j] / math.sqrt(S[i, i] * S[j, j]))
    if mean_on:
        for e in entries:
            if e["kind"] == "int":
                emit(e)
        for i in range(q, p):
            record(names[i], "~1", "", "", zbar[i], 0.0, zbar[i] / sd_full[i])
    for name, expr in spec["defined"]:
        est = _safe_eval(expr, label_values(theta))
        grad_def = np.zeros(n_free)
        for fi in label_to_free.values():
            h = 1e-6 * max(1.0, abs(float(theta[fi])))
            up, dn = theta.copy(), theta.copy()
            up[fi] += h
            dn[fi] -= h
            grad_def[fi] = (
                _safe_eval(expr, label_values(up)) - _safe_eval(expr, label_values(dn))
            ) / (2.0 * h)
        var = float(grad_def @ vcov @ grad_def) if n_free else 0.0
        std = _safe_eval(expr, {**label_values(theta), **std_by_label})
        record(name, ":=", expr.replace(" ", ""), name, est, math.sqrt(max(var, 0.0)), std)

    chisq = n * F_min
    dev = zbar - mom["mu"] if mean_on else np.zeros(p)
    logdet_Sigma = float(np.linalg.slogdet(Sigma)[1])
    logdet_xx = float(np.linalg.slogdet(Sxx)[1]) if k else 0.0
    base_df = p * (p + 1) // 2 - k * (k + 1) // 2 - q
    base_chisq = n * (float(np.sum(np.log(np.diag(S)[:q]))) + logdet_xx - logdet_S) if q else 0.0
    logl_joint = -0.5 * n * (
        p * math.log(2.0 * math.pi) + logdet_Sigma
        + float(np.trace(S @ Sinv)) + float(dev @ Sinv @ dev)
    )
    logl_x = -0.5 * n * (k * math.log(2.0 * math.pi) + logdet_xx + k) if k else 0.0
    logl = logl_joint - logl_x
    d_m = max(chisq - df_model, 0.0)
    d_b = max(base_chisq - base_df, 0.0)
    cfi = 1.0 - d_m / max(d_m, d_b) if max(d_m, d_b) > 0 else 1.0
    if df_model > 0 and base_df > 0 and base_chisq / base_df != 1.0:
        tli = (base_chisq / base_df - chisq / df_model) / (base_chisq / base_df - 1.0)
    else:
        tli = 1.0
    if df_model > 0:
        rmsea = math.sqrt(max((chisq - df_model) / (df_model * n), 0.0))
        rm_lo = math.sqrt(_ncp(chisq, df_model, 0.05) / (df_model * n))
        rm_hi = math.sqrt(_ncp(chisq, df_model, 0.95) / (df_model * n))
    else:
        rmsea = rm_lo = rm_hi = 0.0
    s_sd = np.sqrt(np.diag(S))
    resid = ((S - Sigma) / np.outer(s_sd, s_sd))[rows_i, cols_i]
    if mean_on:
        resid = np.concatenate([resid, dev / s_sd])
    srmr = math.sqrt(float(np.mean(resid ** 2)))
    fit = {
        "chisq": float(chisq),
        "df": int(df_model),
        "pvalue": float(chi2_pvalue(chisq, df_model)) if df_model > 0 else float("nan"),
        "baseline_chisq": float(base_chisq),
        "baseline_df": int(base_df),
        "cfi": float(cfi),
        "tli": float(tli),
        "rmsea": float(rmsea),
        "rmsea_ci_lower": float(rm_lo),
        "rmsea_ci_upper": float(rm_hi),
        "srmr": float(srmr),
        "logl": float(logl),
        "aic": float(-2.0 * logl + 2.0 * n_free),
        "bic": float(-2.0 * logl + math.log(n) * n_free),
        "npar": int(n_free),
        "iterations": int(nit),
    }
    if robust and robust_extra is not None and df_model > 0:
        W, Delta, Gamma = robust_extra
        U = W - W @ Delta.T @ info_inv @ Delta @ W
        scale = float(np.trace(U @ Gamma)) / df_model
        if np.isfinite(scale) and scale > 0:
            fit["scaling_factor"] = scale
            fit["chisq_scaled"] = float(chisq / scale)
            fit["pvalue_scaled"] = float(chi2_pvalue(chisq / scale, df_model))

    explained = sorted({i for i, _ in paths})
    r2 = {names[i]: float(1.0 - Psi[i, i] / full[i, i]) for i in explained}
    scores = {}
    if n_lat:
        centre = mom["mu"] if mean_on else zbar
        lat_mean = mom["eta"][p:]
        values = (Z - centre) @ (full[p:, :p] @ Sinv).T + lat_mean
        for j, name in enumerate(latents):
            scores[name] = values[:, j]
    free_names = [""] * n_free
    for e in entries:
        if e["free"] is not None and not free_names[e["free"]]:
            if e["kind"] == "load":
                shown = "%s=~%s" % (names[e["j"]], names[e["i"]])
            elif e["kind"] == "int":
                shown = "%s~1" % names[e["i"]]
            else:
                op = "~~" if e["kind"] == "psi" else "~"
                shown = "%s%s%s" % (names[e["i"]], op, names[e["j"]])
            free_names[e["free"]] = e["label"] or shown
    return SEMResult(
        params=records,
        fit=fit,
        implied_cov=Sigma,
        sample_cov=S,
        vcov=vcov,
        r2=r2,
        latent_cov=full[p:, p:] if n_lat else np.zeros((0, 0)),
        factor_scores=scores,
        implied_mean=mom["mu"] if mean_on else None,
        n_obs=n,
        n_dropped=n_dropped,
        model=model,
        se=se,
        standardized_names=free_names,
    )


def _parse_pls_model(model: str) -> Dict[str, Any]:
    blocks: List[Dict[str, Any]] = []
    structural: List[Tuple[str, List[str]]] = []
    defined: List[Tuple[str, str]] = []
    statements = []
    for raw in str(model).replace(";", "\n").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            statements.append(line)
    if not statements:
        raise ValueError("the model is empty")
    for line in statements:
        if ":=" in line:
            name, expr = [t.strip() for t in line.split(":=", 1)]
            defined.append((name, expr))
            continue
        if "<~" in line:
            lhs, rhs = [t.strip() for t in line.split("<~", 1)]
            mode = "B"
        elif "=~" in line:
            lhs, rhs = [t.strip() for t in line.split("=~", 1)]
            mode = "A"
        elif "~" in line:
            lhs, rhs = [t.strip() for t in line.split("~", 1)]
            rhs_names = []
            for term in rhs.split("+"):
                var, label, fixed = _parse_modifier(term)
                if var in ("1", "0"):
                    continue
                if label is not None or fixed is not None:
                    raise ValueError("PLS-SEM structural syntax does not support labels or fixed values")
                rhs_names.append(var)
            structural.append((lhs, rhs_names))
            continue
        else:
            raise ValueError("cannot read model line %r" % line)
        if not re.fullmatch(_NAME, lhs):
            raise ValueError("invalid construct name %r" % lhs)
        if any(b["name"] == lhs for b in blocks):
            raise ValueError("construct %r is defined twice" % lhs)
        inds = []
        for term in rhs.split("+"):
            var, label, fixed = _parse_modifier(term)
            if label is not None or fixed is not None:
                raise ValueError("PLS-SEM measurement blocks do not support labels or fixed values")
            inds.append(var)
        if len(inds) < 1:
            raise ValueError("construct %r has no indicators" % lhs)
        blocks.append({"name": lhs, "indicators": inds, "mode": mode})
    if not blocks and not structural:
        raise ValueError("the model has no measurement blocks or structural equations")
    construct_names = [b["name"] for b in blocks]
    seen_inds = set()
    for block in blocks:
        for ind in block["indicators"]:
            if ind in seen_inds:
                raise ValueError("indicator %r appears in more than one block" % ind)
            if ind in construct_names and ind != block["name"]:
                raise ValueError("indicator %r shares a name with another construct" % ind)
            seen_inds.add(ind)
    for name, _ in defined:
        if name in construct_names:
            raise ValueError("defined parameter %r collides with a construct" % name)
    if defined:
        raise ValueError(
            "defined parameters (:=) are not yet supported in plssem; "
            "use cbsem for defined effects"
        )
    return {"blocks": blocks, "structural": structural, "defined": defined}


class PLSSEMResult(object):
    """Fitted partial least squares structural equation model."""

    def __init__(self, *, blocks, structural, path_records, outer_records,
                 latent_scores, r2, reliability, validity, f2, vif, gof,
                 weights_by_block, n_obs, iterations, converged, alpha,
                 bootstrap, scaled):
        self.blocks = list(blocks)
        self.structural = [(lhs, list(rhs)) for lhs, rhs in structural]
        self.paths = list(path_records)
        self.outer_model = list(outer_records)
        self.latent_scores = dict(latent_scores)
        self.r2 = dict(r2)
        self.reliability = dict(reliability)
        self.validity = dict(validity)
        self.f2 = dict(f2)
        self.vif = dict(vif)
        self.gof = float(gof)
        self.weights = dict(weights_by_block)
        self.n_obs = int(n_obs)
        self.iterations = int(iterations)
        self.converged = bool(converged)
        self.alpha = float(alpha)
        self.bootstrap = bootstrap
        self.scaled = bool(scaled)
        self.method = "plssem"

    @property
    def path_coefficients(self):
        return {(row["lhs"], row["rhs"]): row["est"] for row in self.paths}

    @property
    def estimates(self):
        return self.path_coefficients

    def summary(self, digits=4):
        lines = [
            "PLS-SEM",
            "Observations: %d" % self.n_obs,
            "Iterations: %d  Converged: %s" % (self.iterations, self.converged),
            "GoF: %s" % format_float(self.gof, digits),
            "",
            "Structural paths",
            "%-16s %-16s %10s %10s %8s" % ("lhs", "rhs", "est", "se", "p"),
        ]
        for row in self.paths:
            lines.append("%-16s %-16s %10s %10s %8s" % (
                row["lhs"], row["rhs"],
                format_float(row["est"], digits),
                format_float(row.get("se"), digits),
                format_pvalue(row.get("pvalue")),
            ))
        lines.append("")
        lines.append("Outer model")
        lines.append("%-14s %-14s %8s %10s %10s" % (
            "construct", "indicator", "mode", "weight", "loading",
        ))
        for row in self.outer_model:
            lines.append("%-14s %-14s %8s %10s %10s" % (
                row["construct"], row["indicator"], row["mode"],
                format_float(row["weight"], digits),
                format_float(row["loading"], digits),
            ))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "n_obs": self.n_obs,
            "iterations": self.iterations,
            "converged": self.converged,
            "alpha": self.alpha,
            "gof": self.gof,
            "paths": [dict(row) for row in self.paths],
            "outer_model": [dict(row) for row in self.outer_model],
            "r2": dict(self.r2),
            "reliability": dict(self.reliability),
            "validity": dict(self.validity),
            "f2": dict(self.f2),
            "vif": dict(self.vif),
            "latent_scores": {k: np.asarray(v).tolist() for k, v in self.latent_scores.items()},
            "bootstrap": self.bootstrap,
        }

    def __repr__(self):
        return "PLSSEMResult(n_obs=%d, converged=%s, paths=%d)" % (
            self.n_obs, self.converged, len(self.paths)
        )


def _pls_inner_weights(Y, successors, predecessors, scheme):
    n_lat = Y.shape[1]
    weights = np.zeros((n_lat, n_lat))
    for j in range(n_lat):
        neighbors = sorted({i for i in range(n_lat) if i in predecessors[j] or i in successors[j]})
        if not neighbors:
            continue
        if scheme == "centroid":
            for i in neighbors:
                sign = 1.0 if float(Y[:, i] @ Y[:, j]) >= 0.0 else -1.0
                weights[j, i] = sign
        elif scheme == "factorial":
            for i in neighbors:
                weights[j, i] = float(Y[:, i] @ Y[:, j]) / Y.shape[0]
        else:
            preds = [i for i in neighbors if i in predecessors[j]]
            succs = [i for i in neighbors if i in successors[j]]
            if preds:
                Xp = Y[:, preds]
                try:
                    coef = np.linalg.lstsq(Xp, Y[:, j], rcond=None)[0]
                except np.linalg.LinAlgError:
                    coef = Xp.T @ Y[:, j] / max(float(np.sum(Xp * Xp)), 1e-12)
                for pos, i in enumerate(preds):
                    weights[j, i] = float(coef[pos])
            for i in succs:
                weights[j, i] = float(Y[:, i] @ Y[:, j]) / Y.shape[0]
            if not preds and not succs:
                for i in neighbors:
                    weights[j, i] = float(Y[:, i] @ Y[:, j]) / Y.shape[0]
    return weights


def _fit_pls_core(blocks, structural, Z, *, scheme="path", tol=1e-8,
                  max_iter=300, scaled=True, w_init=None, progress_cb=None):
    n, _ = Z.shape
    construct_names = [b["name"] for b in blocks]
    name_to_idx = {name: i for i, name in enumerate(construct_names)}
    n_lat = len(blocks)
    X_blocks = []
    offset = 0
    for block in blocks:
        ind_cols = []
        for ind in block["indicators"]:
            ind_cols.append(offset)
            offset += 1
        X_blocks.append(Z[:, ind_cols])
    weights = []
    for j, block in enumerate(blocks):
        if w_init is None:
            w = np.ones(X_blocks[j].shape[1], dtype=np.float64)
        else:
            w = np.asarray(w_init[j], dtype=np.float64).copy()
        norm = np.linalg.norm(w)
        w = w / norm if norm > 0 else np.ones(X_blocks[j].shape[1]) / math.sqrt(X_blocks[j].shape[1])
        weights.append(w)
    successors = [set() for _ in range(n_lat)]
    predecessors = [set() for _ in range(n_lat)]
    for lhs, rhs_names in structural:
        l_idx = name_to_idx[lhs]
        for rhs_name in rhs_names:
            r_idx = name_to_idx[rhs_name]
            if r_idx == l_idx:
                raise ValueError("structural self-loop on %r" % lhs)
            successors[r_idx].add(l_idx)
            predecessors[l_idx].add(r_idx)
    converged = False
    iterations = 0
    for it in range(int(max_iter)):
        iterations = it + 1
        Y = np.zeros((n, n_lat))
        for j in range(n_lat):
            score = X_blocks[j] @ weights[j]
            score = score - score.mean()
            sd = float(np.std(score, ddof=1))
            if sd <= 1e-15:
                raise ValueError("latent score for %r has zero variance" % construct_names[j])
            Y[:, j] = score / sd
        inner = _pls_inner_weights(Y, successors, predecessors, scheme)
        Z_inner = Y @ inner.T
        new_weights = []
        for j, block in enumerate(blocks):
            target = Z_inner[:, j]
            if block["mode"] == "B":
                try:
                    w = np.linalg.lstsq(X_blocks[j], target, rcond=None)[0]
                except np.linalg.LinAlgError:
                    w = X_blocks[j].T @ target / n
            else:
                w = X_blocks[j].T @ target / n
            norm = np.linalg.norm(w)
            if not np.isfinite(norm) or norm <= 1e-15:
                w = weights[j].copy()
            else:
                w = w / norm
            new_weights.append(w)
        delta = max(float(np.max(np.abs(new_weights[j] - weights[j]))) for j in range(n_lat))
        weights = new_weights
        if progress_cb is not None:
            progress_cb(iterations, int(max_iter), {"stage": "pls", "delta": delta})
        if delta < tol:
            converged = True
            break
    Y = np.zeros((n, n_lat))
    for j in range(n_lat):
        score = X_blocks[j] @ weights[j]
        score = score - score.mean()
        sd = float(np.std(score, ddof=1))
        Y[:, j] = score / sd
    # Align each block so its first indicator has a non-negative loading.
    for j, block in enumerate(blocks):
        first = X_blocks[j][:, 0]
        if float(first @ Y[:, j]) < 0.0:
            weights[j] = -weights[j]
            Y[:, j] = -Y[:, j]
    path_records = []
    for lhs, rhs_names in structural:
        l_idx = name_to_idx[lhs]
        r_indices = [name_to_idx[rhs] for rhs in rhs_names]
        if r_indices:
            coef = np.linalg.lstsq(Y[:, r_indices], Y[:, l_idx], rcond=None)[0]
        else:
            coef = np.zeros(0)
        for pos, rhs in enumerate(rhs_names):
            path_records.append({"lhs": lhs, "rhs": rhs, "est": float(coef[pos])})
    return {
        "weights": weights,
        "scores": Y,
        "paths": path_records,
        "iterations": iterations,
        "converged": converged,
        "X_blocks": X_blocks,
        "name_to_idx": name_to_idx,
        "construct_names": construct_names,
    }


def plssem(model, data, *, variables=None, scheme="path", scaling=True,
           tol=1e-8, max_iter=300, alpha=0.05, n_boot=0, seed=0,
           progress=None):
    """Fit a partial least squares structural equation model.

    Reflective blocks use ``=~`` and Mode A weights; formative blocks use
    ``<~`` and Mode B weights. Structural paths use ``y ~ x1 + x2``. With
    ``n_boot > 0`` the outer loadings and structural paths receive
    bootstrap standard errors, percentile confidence intervals and two-sided
    bootstrap p-values.
    """
    if scheme not in ("path", "centroid", "factorial"):
        raise ValueError("scheme must be 'path', 'centroid' or 'factorial'")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be positive")
    if float(tol) <= 0.0:
        raise ValueError("tol must be positive")
    if int(n_boot) < 0:
        raise ValueError("n_boot must be non-negative")
    spec = _parse_pls_model(model)
    blocks = list(spec["blocks"])
    structural = spec["structural"]
    cols, _ = _collect_columns(data, variables)
    construct_names = {b["name"] for b in blocks}
    for lhs, rhs_names in structural:
        for name in [lhs] + list(rhs_names):
            if name not in construct_names:
                if name not in cols:
                    raise ValueError("structural variable %r is neither a construct nor an observed column" % name)
                if any(name in block["indicators"] for block in blocks):
                    raise ValueError("structural variable %r is already an indicator" % name)
                blocks.append({"name": name, "indicators": [name], "mode": "A"})
                construct_names.add(name)
    ind_names = []
    for block in blocks:
        ind_names.extend(block["indicators"])
    for name in ind_names:
        if name not in cols:
            raise ValueError("indicator %r is missing from data" % name)
    mask = _finite_rows(cols, ind_names)
    n = int(mask.sum())
    if n <= len(blocks) + 1:
        raise ValueError("insufficient complete rows for the SEM model")
    raw = np.column_stack([np.asarray(cols[name], dtype=np.float64)[mask] for name in ind_names])
    if scaling:
        mean = raw.mean(axis=0)
        sd = raw.std(axis=0, ddof=1)
        if np.any(sd <= 1e-15):
            raise ValueError("an indicator has zero variance")
        Z = (raw - mean) / sd
    else:
        Z = raw.copy()
    reporter = None
    try:
        from ..shared.progress import resolve_progress, report
        reporter = resolve_progress(progress, "plssem")
    except Exception:
        reporter = None

    def cb(iteration, total, info):
        if reporter is not None:
            report(reporter, iteration, total, info)

    fit = _fit_pls_core(
        blocks, structural, Z, scheme=scheme, tol=tol, max_iter=max_iter,
        scaled=scaling, progress_cb=cb,
    )
    construct_names = fit["construct_names"]
    name_to_idx = fit["name_to_idx"]
    Y = fit["scores"]
    weights = fit["weights"]
    X_blocks = fit["X_blocks"]
    n_lat = len(blocks)
    outer_records = []
    reliability = {}
    for j, block in enumerate(blocks):
        inds = block["indicators"]
        loadings = []
        for pos, ind in enumerate(inds):
            loading = float(np.corrcoef(X_blocks[j][:, pos], Y[:, j])[0, 1])
            loadings.append(loading)
            outer_records.append({
                "construct": block["name"],
                "indicator": ind,
                "mode": block["mode"],
                "weight": float(weights[j][pos]),
                "loading": loading,
                "communality": loading * loading,
            })
        loadings_arr = np.asarray(loadings)
        if block["mode"] == "A":
            ave = float(np.mean(loadings_arr ** 2))
            # Composite reliability follows the plspm DG.rho convention:
            # correlations with the first principal component of the block.
            m_ind = len(inds)
            if m_ind > 1:
                R = np.corrcoef(X_blocks[j].T)
                if m_ind <= X_blocks[j].shape[0]:
                    eigvals, eigvecs = np.linalg.eigh(R)
                    lam1 = max(float(eigvals[-1]), 0.0)
                    v1 = eigvecs[:, -1]
                    pca_loadings = math.sqrt(lam1) * v1
                    sum_pca = float(np.sum(pca_loadings))
                    denom_pca = sum_pca ** 2 + float(np.sum(1.0 - pca_loadings ** 2))
                    composite = float(sum_pca ** 2 / denom_pca) if denom_pca > 0 else float("nan")
                else:
                    sum_load = float(np.sum(loadings_arr))
                    denom = sum_load ** 2 + float(np.sum(1.0 - loadings_arr ** 2))
                    composite = float(sum_load ** 2 / denom) if denom > 0 else float("nan")
                total_var = float(np.ones(m_ind) @ R @ np.ones(m_ind))
                cronbach = (m_ind / (m_ind - 1.0)) * (1.0 - m_ind / total_var) if total_var > 0 else float("nan")
            else:
                composite = 1.0
                cronbach = 1.0
            reliability[block["name"]] = {
                "mode": "A", "ave": ave, "composite_reliability": composite,
                "cronbach_alpha": float(cronbach),
                "min_loading": float(np.min(loadings_arr)),
                "max_loading": float(np.max(loadings_arr)),
            }
        else:
            reliability[block["name"]] = {
                "mode": "B", "ave": 0.0,
                "composite_reliability": 0.0,
                "cronbach_alpha": 0.0,
                "min_loading": float(np.min(loadings_arr)),
                "max_loading": float(np.max(loadings_arr)),
            }
    scores_dict = {name: Y[:, j] for j, name in enumerate(construct_names)}
    structural = spec["structural"]
    path_records = []
    r2 = {}
    f2 = {}
    vif = {}
    for lhs, rhs_names in structural:
        l_idx = name_to_idx[lhs]
        r_indices = [name_to_idx[rhs] for rhs in rhs_names]
        y = Y[:, l_idx]
        if r_indices:
            X = Y[:, r_indices]
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            fitted = X @ coef
        else:
            coef = np.zeros(0)
            fitted = np.zeros_like(y)
        sse = float(np.sum((y - fitted) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2_lhs = 1.0 - sse / sst if sst > 0 else float("nan")
        r2[lhs] = float(r2_lhs)
        for pos, rhs in enumerate(rhs_names):
            rec = {"lhs": lhs, "rhs": rhs, "est": float(coef[pos])}
            if len(r_indices) == 1:
                rec["se"] = float("nan")
                rec["pvalue"] = float("nan")
            path_records.append(rec)
            reduced = [k for k in r_indices if k != r_indices[pos]]
            if reduced:
                fit_red = np.linalg.lstsq(Y[:, reduced], y, rcond=None)[0]
                sse_red = float(np.sum((y - Y[:, reduced] @ fit_red) ** 2))
            else:
                sse_red = sst
            r2_red = 1.0 - sse_red / sst if sst > 0 else float("nan")
            f2["%s~%s" % (lhs, rhs)] = float((r2_lhs - r2_red) / (1.0 - r2_lhs)) if r2_lhs < 1.0 else float("nan")
        if len(r_indices) > 1:
            R_pred = np.corrcoef(Y[:, r_indices].T)
            for pos, rhs in enumerate(rhs_names):
                others = [k for k in range(len(r_indices)) if k != pos]
                try:
                    R_other = R_pred[np.ix_(others, others)]
                    r_vec = R_pred[others, pos]
                    beta = np.linalg.solve(R_other, r_vec)
                    r_sq = float(r_vec @ beta)
                    vif_val = 1.0 / max(1.0 - r_sq, 1e-12)
                except np.linalg.LinAlgError:
                    vif_val = float("inf")
                vif["%s~%s" % (lhs, rhs)] = float(vif_val)
        else:
            for rhs in rhs_names:
                vif["%s~%s" % (lhs, rhs)] = 1.0

    for row in outer_records:
        row["redundancy"] = float(
            row["communality"] * r2.get(row["construct"], 0.0)
        )

    # Discriminant validity diagnostics.
    reflective = [b for b in blocks if b["mode"] == "A"]
    htmt = {}
    for a_pos, block_a in enumerate(reflective):
        for block_b in reflective[a_pos + 1:]:
            ia = [ind_names.index(x) for x in block_a["indicators"]]
            ib = [ind_names.index(x) for x in block_b["indicators"]]
            R_all = np.corrcoef(Z.T)
            het = np.abs(R_all[np.ix_(ia, ib)])
            mono_a = np.abs(R_all[np.ix_(ia, ia)])
            mono_b = np.abs(R_all[np.ix_(ib, ib)])
            upper_a = mono_a[np.triu_indices(len(ia), 1)]
            upper_b = mono_b[np.triu_indices(len(ib), 1)]
            if upper_a.size == 0 or upper_b.size == 0:
                htmt_val = float("nan")
            else:
                denom = math.sqrt(float(np.mean(upper_a)) * float(np.mean(upper_b)))
                htmt_val = float(np.mean(het) / denom) if denom > 0 else float("nan")
            htmt["%s/%s" % (block_a["name"], block_b["name"])] = htmt_val
    latent_corr = np.corrcoef(Y.T)
    fornell = {
        construct_names[i]: {
            construct_names[j]: float(latent_corr[i, j]) for j in range(n_lat)
        } for i in range(n_lat)
    }
    loadings_by_ind = {}
    for row in outer_records:
        loadings_by_ind[row["indicator"]] = row["loading"]
    cross = {}
    for j, block in enumerate(blocks):
        cross[block["name"]] = {
            ind: float(np.corrcoef(Z[:, ind_names.index(ind)], Y[:, j])[0, 1])
            for ind in ind_names
        }
    # GoF follows plspm get_gof: weighted mean communality over
    # multi-indicator blocks times mean R2 over endogenous constructs.
    comm_sum = 0.0
    comm_count = 0
    for block in blocks:
        m_ind = len(block["indicators"])
        if m_ind > 1:
            rows_b = [row["communality"] for row in outer_records
                      if row["construct"] == block["name"]]
            comm_sum += float(np.sum(rows_b))
            comm_count += m_ind
    endogenous_names = {lhs for lhs, _ in structural}
    r2_vals = [float(r2.get(name, float("nan"))) for name in endogenous_names]
    r2_vals = [v for v in r2_vals if np.isfinite(v)]
    if r2_vals and comm_count > 0:
        mean_comm = comm_sum / float(comm_count)
        gof = math.sqrt(max(mean_comm, 0.0) * max(float(np.mean(r2_vals)), 0.0))
    else:
        gof = float("nan")
    validity = {
        "htmt": htmt,
        "fornell_larcker": fornell,
        "cross_loadings": cross,
    }
    bootstrap = None
    if int(n_boot) > 0:
        rng = np.random.default_rng(int(seed))
        b_path = {key: np.empty(int(n_boot)) for key in ["%s~%s" % (r["lhs"], r["rhs"]) for r in path_records]}
        b_load = {row["construct"] + "/" + row["indicator"]: np.empty(int(n_boot)) for row in outer_records}
        b_weights = {row["construct"] + "/" + row["indicator"]: np.empty(int(n_boot)) for row in outer_records}
        try:
            from ..shared.progress import resolve_progress, report
            boot_reporter = resolve_progress(progress, "plssem bootstrap")
        except Exception:
            boot_reporter = None
        if boot_reporter is not None:
            report(boot_reporter, 0, int(n_boot), {"stage": "bootstrap"})
        for b in range(int(n_boot)):
            idx = rng.integers(0, n, size=n)
            Zb = Z[idx]
            if scaling:
                Zb = (Zb - Zb.mean(axis=0)) / np.where(Zb.std(axis=0, ddof=1) > 1e-15, Zb.std(axis=0, ddof=1), 1.0)
            try:
                fit_b = _fit_pls_core(
                    blocks, structural, Zb, scheme=scheme, tol=max(tol, 1e-6),
                    max_iter=max_iter, scaled=scaling, w_init=weights,
                )
            except Exception:
                for key in b_path:
                    b_path[key][b] = np.nan
                for key in b_load:
                    b_load[key][b] = np.nan
                    b_weights[key][b] = np.nan
            else:
                for row in fit_b["paths"]:
                    key = "%s~%s" % (row["lhs"], row["rhs"])
                    b_path[key][b] = row["est"]
                for j, block in enumerate(blocks):
                    wb = fit_b["weights"][j]
                    for pos, ind in enumerate(block["indicators"]):
                        loading = float(np.corrcoef(fit_b["X_blocks"][j][:, pos], fit_b["scores"][:, j])[0, 1])
                        key = block["name"] + "/" + ind
                        b_load[key][b] = loading
                        b_weights[key][b] = float(wb[pos])
            if boot_reporter is not None:
                report(boot_reporter, b + 1, int(n_boot), {"stage": "bootstrap"})
        lo_q = 100.0 * (alpha / 2.0)
        hi_q = 100.0 * (1.0 - alpha / 2.0)
        boot_summary = {"n_boot": int(n_boot), "seed": int(seed), "paths": {}, "loadings": {}, "weights": {}}
        for rec in path_records:
            key = "%s~%s" % (rec["lhs"], rec["rhs"])
            values = b_path[key]
            finite = values[np.isfinite(values)]
            if finite.size:
                se = float(np.std(finite, ddof=1))
                rec["se"] = se
                rec["ci_lower"] = float(np.percentile(finite, lo_q))
                rec["ci_upper"] = float(np.percentile(finite, hi_q))
                rec["pvalue"] = float(min(1.0, 2.0 * min(np.mean(finite <= 0.0), np.mean(finite >= 0.0))))
                rec["bootstrap_se"] = se
            boot_summary["paths"][key] = {
                "se": rec.get("se"), "ci_lower": rec.get("ci_lower"),
                "ci_upper": rec.get("ci_upper"), "pvalue": rec.get("pvalue"),
                "values": [float(v) for v in values if np.isfinite(v)],
            }
        for row in outer_records:
            key = row["construct"] + "/" + row["indicator"]
            for field, store in (("loading", b_load), ("weight", b_weights)):
                values = store[key]
                finite = values[np.isfinite(values)]
                if finite.size:
                    se = float(np.std(finite, ddof=1))
                    row[field + "_se"] = se
                    row[field + "_ci_lower"] = float(np.percentile(finite, lo_q))
                    row[field + "_ci_upper"] = float(np.percentile(finite, hi_q))
                boot_summary[field + "s"][key] = {
                    "se": row.get(field + "_se"),
                    "ci_lower": row.get(field + "_ci_lower"),
                    "ci_upper": row.get(field + "_ci_upper"),
                }
        bootstrap = boot_summary
    return PLSSEMResult(
        blocks=blocks,
        structural=structural,
        path_records=path_records,
        outer_records=outer_records,
        latent_scores=scores_dict,
        r2=r2,
        reliability=reliability,
        validity=validity,
        f2=f2,
        vif=vif,
        gof=gof,
        weights_by_block={block["name"]: weights[j] for j, block in enumerate(blocks)},
        n_obs=n,
        iterations=fit["iterations"],
        converged=fit["converged"],
        alpha=alpha,
        bootstrap=bootstrap,
        scaled=scaling,
    )


# Public synonyms keep the two SEM traditions discoverable under expected names.
sem_cb = cbsem
sem_pls = plssem
path_analysis = cbsem


__all__ = [
    "SEMResult", "PLSSEMResult", "cbsem", "plssem",
    "sem_cb", "sem_pls", "path_analysis",
]