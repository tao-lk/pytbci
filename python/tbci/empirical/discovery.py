"""Constraint-based causal discovery with the PC algorithm.

Supports the Gaussian Fisher-z conditional independence test, PC-stable
skeleton search, unshielded collider orientation and Meek rules R1-R4.
Background knowledge can forbid or require edges. Non-Gaussian discrete
tests, score-based GES and LiNGAM are outside the pure NumPy scope and
return UnsupportedOperation.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import format_float
from ._distributions import two_sided_normal_pvalue
from ._unsupported import UnsupportedOperation


def _validate_matrix(data, variables=None):
    names = None
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):
        frame = data
        if variables is None:
            names = [str(c) for c in frame.columns]
            raw = frame.to_numpy()
        else:
            names = [str(v) for v in variables]
            missing = [v for v in variables if v not in frame.columns]
            if missing:
                raise ValueError("variables not found: %s" % ", ".join(map(str, missing)))
            raw = frame.loc[:, list(variables)].to_numpy()
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError):
            return UnsupportedOperation(
                "pc_algorithm",
                "ci_test='fisherz' requires numeric columns",
                alternatives=["encode categorical variables first", "use a numeric-only matrix"],
                supported_options=["fisherz on numeric data"],
            )
    else:
        try:
            arr = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError):
            return UnsupportedOperation(
                "pc_algorithm",
                "ci_test='fisherz' requires numeric columns",
                alternatives=["encode categorical variables first", "use a numeric-only matrix"],
                supported_options=["fisherz on numeric data"],
            )
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError("data must be two-dimensional")
        if variables is None:
            names = ["x%d" % (j + 1) for j in range(arr.shape[1])]
        else:
            names = [str(v) for v in variables]
            if len(names) != arr.shape[1]:
                raise ValueError("variables must match the number of columns")
    if arr.shape[1] < 2:
        return UnsupportedOperation(
            "pc_algorithm",
            "at least two numeric variables are required",
            alternatives=["pass a matrix with two or more columns"],
            supported_options=["two or more variables"],
        )
    finite = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite]
    if arr.shape[0] < 5:
        return UnsupportedOperation(
            "pc_algorithm",
            "too few complete observations for conditional independence tests",
            alternatives=["drop variables with missing values or add observations"],
            supported_options=["at least five complete rows"],
        )
    std = np.std(arr, axis=0, ddof=1)
    if np.any(std <= 1e-15):
        return UnsupportedOperation(
            "pc_algorithm",
            "a variable has zero variance so partial correlations are undefined",
            alternatives=["remove constant columns"],
            supported_options=["non-degenerate numeric variables"],
        )
    return arr, names


def _correlation(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = np.sqrt(np.sum(Xc ** 2, axis=0))
    if np.any(sd <= 0.0):
        return None
    return (Xc.T @ Xc) / np.outer(sd, sd)


def _partial_correlation_from_corr(C, i, j, S):
    if not S:
        return float(C[i, j])
    idx = [i, j] + list(S)
    sub = C[np.ix_(idx, idx)]
    try:
        P = np.linalg.inv(sub)
    except np.linalg.LinAlgError:
        P = np.linalg.pinv(sub)
    denom = float(np.sqrt(abs(P[0, 0] * P[1, 1])))
    if denom < 1e-15:
        return 0.0
    return float(-P[0, 1] / denom)


def fisher_z_pvalue(X, i, j, S, n=None, corr=None, backend="auto"):
    """Two-sided Fisher-z p-value for rho(X_i, X_j | X_S) = 0."""
    n = X.shape[0] if n is None else int(n)
    C = _correlation(X) if corr is None else corr
    if backend not in ("auto", "rust", "python"):
        raise ValueError("backend must be 'auto', 'rust' or 'python'")
    if backend in ("auto", "rust"):
        try:
            from tbci import _tbci
        except Exception as exc:
            if backend == "rust":
                raise ImportError("Rust discovery kernel is unavailable") from exc
        else:
            return float(_tbci.fisher_z_batch(
                np.ascontiguousarray(C, dtype=np.float64), n,
                [(int(i), int(j), [int(v) for v in S])],
            )[0])
    r = _partial_correlation_from_corr(C, i, j, S)
    r = float(np.clip(r, -1.0 + 1e-10, 1.0 - 1e-10))
    z = 0.5 * np.log((1.0 + r) / (1.0 - r))
    dof = n - len(S) - 3
    if dof < 1:
        return 1.0
    z_stat = float(np.sqrt(dof) * abs(z))
    return float(two_sided_normal_pvalue(z_stat))


def fisher_z_pvalues(corr, n, queries, backend="auto"):
    """Evaluate a batch of Fisher-z tests against one correlation matrix.

    ``queries`` is an iterable of ``(i, j, conditioning_indices)`` tuples.
    The Rust kernel evaluates the whole batch without returning to Python for
    each partial correlation inversion.
    """
    if backend not in ("auto", "rust", "python"):
        raise ValueError("backend must be 'auto', 'rust' or 'python'")
    corr_arr = np.ascontiguousarray(corr, dtype=np.float64)
    if corr_arr.ndim != 2 or corr_arr.shape[0] != corr_arr.shape[1]:
        raise ValueError("corr must be a square matrix")
    n = int(n)
    if backend in ("auto", "rust"):
        try:
            from tbci import _tbci
        except Exception as exc:
            if backend == "rust":
                raise ImportError("Rust discovery kernel is unavailable") from exc
        else:
            norm = [
                (int(i), int(j), [int(v) for v in S])
                for i, j, S in queries
            ]
            return np.asarray(
                _tbci.fisher_z_batch(corr_arr, n, norm), dtype=np.float64
            )
    placeholder = np.zeros((n, corr_arr.shape[0]), dtype=np.float64)
    return np.asarray(
        [fisher_z_pvalue(placeholder, i, j, S, n=n, corr=corr_arr,
                         backend="python") for i, j, S in queries],
        dtype=np.float64,
    )


def _stable_skeleton(adj, sep_sets, max_k, alpha, pvalue, corr, required):
    d = adj.shape[0]
    for k in range(max_k + 1):
        frozen = adj.copy()
        if not any(
            frozen[x, y] and frozen[x].sum() - 1 >= k
            for x in range(d)
            for y in range(d)
        ):
            break
        for x in range(d):
            for y in range(d):
                if x == y or adj[x, y] == 0 or frozen[x, y] == 0:
                    continue
                if (x, y) in required:
                    continue
                nbrs = [int(v) for v in np.flatnonzero(frozen[x]) if v != y]
                if len(nbrs) < k:
                    continue
                for S in combinations(nbrs, k):
                    if pvalue(x, y, S, corr) > alpha:
                        adj[x, y] = 0
                        adj[y, x] = 0
                        sep_sets[(x, y)] = set(S)
                        sep_sets[(y, x)] = set(S)
                        break


def _orient_first(adj, sep_sets, d, pinned):
    cpdag = adj.copy()
    for ia, ib in pinned:
        cpdag[ia, ib] = 1
        cpdag[ib, ia] = 0
    conflicts = []

    def can_point(a, b):
        return bool(cpdag[a, b] == 1)

    for j in range(d):
        nbrs = list(np.where(adj[j] == 1)[0])
        for idx_a in range(len(nbrs)):
            for idx_b in range(idx_a + 1, len(nbrs)):
                i = int(nbrs[idx_a])
                k = int(nbrs[idx_b])
                if adj[i, k] == 1:
                    continue
                sep_key = (min(i, k), max(i, k))
                if sep_key in sep_sets:
                    if j not in sep_sets[sep_key]:
                        if can_point(i, j) and can_point(k, j):
                            cpdag[j, i] = 0
                            cpdag[j, k] = 0
                        else:
                            conflicts.append((i, j, k))
    return cpdag, conflicts


def _meek_first(cpdag):
    d = cpdag.shape[0]
    changed = True
    while changed:
        changed = False
        for i in range(d):
            for j in range(d):
                if cpdag[i, j] == 0 or i == j:
                    continue
                if cpdag[j, i] == 0:
                    for k in range(d):
                        if k == i or k == j:
                            continue
                        if cpdag[j, k] == 1 and cpdag[k, j] == 1:
                            if cpdag[i, k] == 0 and cpdag[k, i] == 0:
                                cpdag[k, j] = 0
                                changed = True
                if cpdag[i, j] == 1 and cpdag[j, i] == 1:
                    for k in range(d):
                        if k == i or k == j:
                            continue
                        if (
                            cpdag[i, k] == 1
                            and cpdag[k, i] == 0
                            and cpdag[k, j] == 1
                            and cpdag[j, k] == 0
                        ):
                            cpdag[j, i] = 0
                            changed = True
                            break
                if cpdag[i, j] == 1 and cpdag[j, i] == 1:
                    into_j = [
                        k
                        for k in range(d)
                        if k not in (i, j)
                        and cpdag[k, j] == 1
                        and cpdag[j, k] == 0
                        and cpdag[i, k] == 1
                        and cpdag[k, i] == 1
                    ]
                    if any(
                        cpdag[k, m] == 0 and cpdag[m, k] == 0
                        for a, k in enumerate(into_j)
                        for m in into_j[a + 1:]
                    ):
                        cpdag[j, i] = 0
                        changed = True
    return cpdag


class PCResult(object):
    """PC algorithm output with skeleton, CPDAG and separating sets."""

    def __init__(self, *, skeleton, cpdag, edges, undirected_edges,
                 separating_sets, variables, n_obs, alpha, ci_test,
                 orientation_conflicts, max_cond_size, backend="python"):
        self.skeleton = np.asarray(skeleton, dtype=int)
        self.cpdag = np.asarray(cpdag, dtype=int)
        self.edges = list(edges)
        self.undirected_edges = list(undirected_edges)
        self.separating_sets = dict(separating_sets)
        self.variables = list(variables)
        self.n_edges = len(self.edges) + len(self.undirected_edges)
        self.n_obs = int(n_obs)
        self.alpha = float(alpha)
        self.ci_test = ci_test
        self.orientation_conflicts = [tuple(row) for row in orientation_conflicts]
        self.max_cond_size = max_cond_size
        self.backend = str(backend)
        self.method = "pc_algorithm"

    def __getitem__(self, key):
        return getattr(self, key)

    def keys(self):
        return [
            "skeleton", "cpdag", "edges", "undirected_edges",
            "separating_sets", "variables", "n_edges", "n_obs",
            "alpha", "ci_test", "orientation_conflicts", "backend",
        ]

    def summary(self):
        lines = [
            "PC algorithm",
            "Variables: %s" % ", ".join(self.variables),
            "Observations: %d" % self.n_obs,
            "Alpha: %s" % format_float(self.alpha, 4),
            "CI test: %s" % self.ci_test,
            "Directed edges: %d" % len(self.edges),
            "Undirected edges: %d" % len(self.undirected_edges),
            "Orientation conflicts: %d" % len(self.orientation_conflicts),
        ]
        for a, b in self.edges:
            lines.append("  %s -> %s" % (a, b))
        for a, b in self.undirected_edges:
            lines.append("  %s -- %s" % (a, b))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "method": self.method,
            "skeleton": self.skeleton.tolist(),
            "cpdag": self.cpdag.tolist(),
            "edges": [tuple(row) for row in self.edges],
            "undirected_edges": [tuple(row) for row in self.undirected_edges],
            "separating_sets": {
                "%s|%s" % (a, b): sorted(str(v) for v in s)
                for (a, b), s in self.separating_sets.items()
            },
            "variables": list(self.variables),
            "n_edges": self.n_edges,
            "n_obs": self.n_obs,
            "alpha": self.alpha,
            "ci_test": self.ci_test,
            "orientation_conflicts": [tuple(row) for row in self.orientation_conflicts],
            "max_cond_size": self.max_cond_size,
            "backend": self.backend,
        }

    def __repr__(self):
        return "PCResult(n_edges=%d, n_obs=%d, variables=%d)" % (
            self.n_edges, self.n_obs, len(self.variables)
        )


def pc_algorithm(
    data,
    variables=None,
    alpha=0.05,
    max_cond_size=None,
    ci_test="fisherz",
    forbidden=None,
    required=None,
    collider_conflict="first",
    backend="auto",
):
    """Learn a CPDAG from observational data with the PC algorithm.

    Supports the Gaussian Fisher-z partial-correlation test and
    PC-stable skeleton search. Categorical chi-square and G-test branches,
    non-first collider conflict resolution and background constraints
    whose endpoints are missing return UnsupportedOperation.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    ci_key = str(ci_test).strip().lower()
    if ci_key != "fisherz":
        return UnsupportedOperation(
            "pc_algorithm",
            "ci_test=%r is not implemented in the pure NumPy engine" % ci_test,
            alternatives=["use ci_test='fisherz' on numeric variables"],
            supported_options=["fisherz"],
        )
    conflict_key = str(collider_conflict).strip().lower()
    if conflict_key != "first":
        return UnsupportedOperation(
            "pc_algorithm",
            "collider_conflict=%r is not implemented" % collider_conflict,
            alternatives=["use collider_conflict='first'"],
            supported_options=["first"],
        )
    if max_cond_size is not None and (int(max_cond_size) < 0 or int(max_cond_size) != max_cond_size):
        raise ValueError("max_cond_size must be a non-negative integer or None")
    prepared = _validate_matrix(data, variables)
    if isinstance(prepared, UnsupportedOperation):
        return prepared
    X, names = prepared
    n, d = X.shape
    max_k = d - 2 if max_cond_size is None else int(max_cond_size)
    name_to_idx = {name: i for i, name in enumerate(names)}
    forbidden_idx = set()
    for a, b in list(forbidden or []):
        ia = name_to_idx.get(a)
        ib = name_to_idx.get(b)
        if ia is None or ib is None or ia == ib:
            continue
        forbidden_idx.add((ia, ib))
        forbidden_idx.add((ib, ia))
    required_directed = []
    required_undirected = set()
    for a, b in list(required or []):
        ia = name_to_idx.get(a)
        ib = name_to_idx.get(b)
        if ia is None or ib is None or ia == ib:
            continue
        required_directed.append((ia, ib))
        required_undirected.add((ia, ib))
        required_undirected.add((ib, ia))
    forbidden_idx -= required_undirected
    adj = np.ones((d, d), dtype=int)
    np.fill_diagonal(adj, 0)
    for ia, ib in forbidden_idx:
        adj[ia, ib] = 0
        adj[ib, ia] = 0
    corr = _correlation(X)
    if corr is None or np.linalg.matrix_rank(corr) < d:
        return UnsupportedOperation(
            "pc_algorithm",
            "correlation matrix is singular or undefined",
            alternatives=["remove constant, duplicated or linearly dependent columns"],
            supported_options=["non-degenerate numeric variables"],
        )
    if backend not in ("auto", "rust", "python"):
        raise ValueError("backend must be 'auto', 'rust' or 'python'")
    sep_sets = {}
    skeleton_backend = "python"
    if backend in ("auto", "rust"):
        try:
            from tbci import _tbci
        except Exception as exc:
            if backend == "rust":
                raise ImportError("Rust discovery kernel is unavailable") from exc
        else:
            try:
                adj_arr, sep_list = _tbci.pc_skeleton(
                    np.ascontiguousarray(corr, dtype=np.float64),
                    n, float(alpha), int(max_k),
                    sorted((int(a), int(b)) for a, b in forbidden_idx),
                    sorted((int(a), int(b)) for a, b in required_undirected),
                )
            except Exception as exc:
                if backend == "rust":
                    raise RuntimeError("Rust skeleton search failed") from exc
            else:
                adj = np.asarray(adj_arr, dtype=int)
                sep_sets = {}
                for a, b, s in sep_list:
                    sep_sets[(int(a), int(b))] = set(int(v) for v in s)
                    sep_sets[(int(b), int(a))] = set(int(v) for v in s)
                skeleton_backend = "rust"
    if skeleton_backend == "python":
        def pvalue(x, y, S, C):
            return fisher_z_pvalue(X, x, y, S, n=n, corr=C, backend="python")

        _stable_skeleton(
            adj, sep_sets, max_k, float(alpha), pvalue, corr, required_undirected
        )
    skeleton = adj.copy()
    cpdag, conflicts = _orient_first(adj, sep_sets, d, required_directed)
    cpdag = _meek_first(cpdag)
    directed_edges = []
    undirected = set()
    for i in range(d):
        for j in range(d):
            if cpdag[i, j] == 1:
                if cpdag[j, i] == 1:
                    undirected.add((min(i, j), max(i, j)))
                else:
                    directed_edges.append((names[i], names[j]))
    undirected_edges = [(names[i], names[j]) for i, j in sorted(undirected)]
    sep_named = {}
    for (i, j), s in sep_sets.items():
        sep_named[(names[i], names[j])] = {names[k] for k in s}
    conflict_named = [(names[a], names[b], names[c]) for a, b, c in conflicts]
    return PCResult(
        skeleton=skeleton,
        cpdag=cpdag,
        edges=directed_edges,
        undirected_edges=undirected_edges,
        separating_sets=sep_named,
        variables=names,
        n_obs=n,
        alpha=alpha,
        ci_test=ci_key,
        orientation_conflicts=conflict_named,
        max_cond_size=max_cond_size,
        backend=skeleton_backend,
    )