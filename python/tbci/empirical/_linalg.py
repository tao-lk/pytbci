"""Dense linear algebra helpers used by the native estimators.

The operations mirror the numerical path of the reference implementations:
rank deficient designs use the Moore-Penrose pseudo-inverse, while full rank
paths use the same projection formulas.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _eps():
    return float(np.finfo(np.float64).eps)


def singular_values(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.linalg.svd(arr, compute_uv=False)


def matrix_rank(x, tol=None):
    """Rank using the singular value tolerance of numpy.linalg.matrix_rank."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if arr.size == 0:
        return 0
    sv = singular_values(arr)
    if sv.size == 0 or sv[0] == 0:
        return 0
    if tol is None:
        tol = max(arr.shape) * _eps() * sv[0]
    return int(np.sum(sv > tol))


def column_full_rank(x, scaled=False, tol=None):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("x must be two-dimensional")
    nobs, nvar = arr.shape
    if nobs < nvar:
        return False
    if nvar == 0:
        return True
    if scaled:
        norms = np.linalg.norm(arr, axis=0)
        if not np.all(norms > 0):
            return False
        target = arr / norms
        sv = singular_values(target)
        if tol is None:
            tol = max(nobs, nvar) * _eps()
        return bool(sv.size == nvar and sv[-1] > tol * sv[0])
    sv = singular_values(arr)
    if tol is None:
        tol = max(nobs, nvar) * _eps()
    return bool(sv.size == nvar and sv[-1] > tol * sv[0])


def pinv(x, rcond=1e-15):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("x must be two-dimensional")
    return np.linalg.pinv(arr, rcond=rcond)


def lstsq(x, y, rcond=None):
    result = np.linalg.lstsq(np.asarray(x, dtype=np.float64),
                             np.asarray(y, dtype=np.float64), rcond=rcond)
    return result[0]


def symmetrize(matrix):
    arr = np.asarray(matrix, dtype=np.float64)
    return (arr + arr.T) / 2.0


def solve_spd(matrix, rhs):
    """Solve a symmetric system, falling back to pinv only for singular input."""
    arr = np.asarray(matrix, dtype=np.float64)
    rhs_arr = np.asarray(rhs, dtype=np.float64)
    try:
        return np.linalg.solve(arr, rhs_arr)
    except np.linalg.LinAlgError:
        return pinv(arr) @ rhs_arr


def inv_or_pinv(matrix, assume_spd=False):
    arr = np.asarray(matrix, dtype=np.float64)
    if assume_spd and arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        if np.all(np.isfinite(arr)) and not np.any(arr == 0):
            try:
                chol = np.linalg.cholesky(symmetrize(arr))
                inv_chol = np.linalg.inv(chol)
                return inv_chol.T @ inv_chol
            except np.linalg.LinAlgError:
                pass
    try:
        return np.linalg.inv(arr)
    except np.linalg.LinAlgError:
        return pinv(arr)


def orthonormal_basis(x, method="qr"):
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    if method == "pinv":
        # An orthonormal basis of the column space from a thin SVD is used only
        # when callers explicitly ask for a basis. The default follows QR.
        u, sv, _ = np.linalg.svd(arr, full_matrices=False)
        tol = max(arr.shape) * _eps() * (sv[0] if sv.size else 0.0)
        keep = sv > tol
        return u[:, keep]
    q, r = np.linalg.qr(arr, mode="reduced")
    # Match the reference treatment of rank deficiency through the SVD of R.
    sv = singular_values(r)
    if sv.size == 0 or sv[0] == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    keep = sv > max(arr.shape) * _eps() * sv[0]
    if np.all(keep):
        return q
    u, _, _ = np.linalg.svd(r, full_matrices=False)
    return q @ u[:, keep]


def project(target, basis, method="pinv"):
    """Project target onto the column space of basis."""
    y = np.asarray(target, dtype=np.float64)
    z = np.asarray(basis, dtype=np.float64)
    if z.ndim != 2 or y.ndim != 2:
        raise ValueError("target and basis must be two-dimensional")
    if z.shape[0] != y.shape[0]:
        raise ValueError("target and basis must have the same number of rows")
    if z.shape[1] == 0:
        return np.zeros_like(y)
    if method == "qr":
        q = orthonormal_basis(z, method="qr")
        return q @ (q.T @ y)
    if method != "pinv":
        raise ValueError('method must be "pinv" or "qr"')
    return z @ (pinv(z) @ y)


def annihilate(target, basis, method="pinv"):
    """Remove the projection of target on basis from target."""
    y = np.asarray(target, dtype=np.float64)
    return y - project(y, basis, method=method)


def leverage_matrix(x, bread=None):
    """Diagonal of the projection matrix X (X'X)^-1 X'."""
    arr = np.asarray(x, dtype=np.float64)
    if bread is None:
        px = pinv(arr)
        bread = px @ px.T
    else:
        bread = np.asarray(bread, dtype=np.float64)
    return np.sum((arr @ bread) * arr, axis=1)


def affine_rank(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[1] == 0:
        return 0
    centered = arr - arr.mean(axis=0, keepdims=True)
    return matrix_rank(centered)


def quadratic_form(matrix, vector):
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    m = np.asarray(matrix, dtype=np.float64)
    return float(v @ m @ v)


def correlation_from_covariance(cov):
    arr = np.asarray(cov, dtype=np.float64)
    std = np.sqrt(np.clip(np.diag(arr), 0.0, np.inf))
    if np.any(std <= 0):
        return None
    return arr / np.outer(std, std)


def is_positive_definite(cov, tol=1e-10):
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    variances = np.diag(arr)
    if np.any(variances <= 0):
        return False
    corr = arr / np.sqrt(np.outer(variances, variances))
    try:
        eig = np.linalg.eigvalsh(symmetrize(corr))
    except np.linalg.LinAlgError:
        return False
    if eig.size == 0:
        return False
    return bool(eig[0] > tol * max(1.0, abs(float(eig[-1]))))


def pinv_bread(x):
    """Return pinv(X) and pinv(X) pinv(X)' as in the reference HC formulas."""
    px = pinv(x)
    bread = px @ px.T
    return px, bread


def row_sums_by_group(values, group_ids, n_groups):
    """Sum rows of a 2d array by non-negative integer group ids."""
    arr = np.asarray(values, dtype=np.float64)
    gids = np.asarray(group_ids)
    out = np.zeros((n_groups, arr.shape[1]), dtype=np.float64)
    np.add.at(out, gids, arr)
    return out


def sorted_group_starts(sorted_ids):
    arr = np.asarray(sorted_ids)
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=int)
    changed = np.empty(arr.shape[0], dtype=bool)
    changed[0] = True
    changed[1:] = arr[1:] != arr[:-1]
    return np.nonzero(changed)[0]


def group_sorted_sums(values, group_ids):
    """Group sums following the sorted order used by linearmodels cov_cluster."""
    arr = np.asarray(values, dtype=np.float64)
    gid = np.asarray(group_ids)
    order = np.argsort(gid, kind="mergesort")
    sorted_gid = gid[order]
    starts = sorted_group_starts(sorted_gid)
    if starts.size == 0:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    sorted_values = arr[order]
    # reduceat requires a final stop; append zero row to obtain the last group.
    extended = np.vstack([sorted_values, np.zeros((1, arr.shape[1]))])
    return np.add.reduceat(extended, starts, axis=0, dtype=np.float64)