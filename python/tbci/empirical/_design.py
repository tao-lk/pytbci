"""Design matrix preparation shared by the empirical estimators."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import (
    as_float_1d,
    as_float_2d,
    dependent_name,
    finite_mask,
    names_for,
    normalize_weights,
    to_numpy,
)
from ._linalg import matrix_rank


class DesignInfo(object):
    """Metadata for a prepared design matrix.

    The rank is computed lazily so callers that immediately fit the design do
    not pay for an extra singular value decomposition during preparation.
    """

    def __init__(self, names, n_original, n_used, dropped_rows=None,
                 added_constant=False, constant_present=False, rank=0,
                 ncols=0, rank_matrix=None):
        self.names = list(names)
        self.n_original = int(n_original)
        self.n_used = int(n_used)
        self.dropped_rows = [] if dropped_rows is None else list(dropped_rows)
        self.added_constant = bool(added_constant)
        self.constant_present = bool(constant_present)
        self._rank = int(rank)
        self._rank_matrix = rank_matrix
        self.ncols = int(ncols)

    @property
    def rank(self):
        if self._rank_matrix is not None:
            self._rank = matrix_rank(self._rank_matrix)
            self._rank_matrix = None
        return int(self._rank)

    @rank.setter
    def rank(self, value):
        self._rank = int(value)
        self._rank_matrix = None

    def __repr__(self):
        return (
            "DesignInfo(names=%r, n_original=%r, n_used=%r, dropped_rows=%r, "
            "added_constant=%r, constant_present=%r, rank=%r, ncols=%r)"
            % (self.names, self.n_original, self.n_used, self.dropped_rows,
               self.added_constant, self.constant_present, self.rank, self.ncols)
        )


def has_constant_column(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] == 0:
        return False
    return bool(np.any(np.ptp(arr, axis=0) == 0.0))


def constant_column_indices(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] == 0:
        return []
    return [int(i) for i in np.nonzero(np.ptp(arr, axis=0) == 0.0)[0]]


def has_constant_span(x):
    """Return whether the column space of x contains a constant vector.

    A constant is explicit when a nonzero column is constant. Otherwise the
    ones vector is regressed on scaled columns using SVD, matching
    linearmodels.shared.linalg.has_constant up to the relative residual
    tolerance of sqrt(machine precision).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] == 0:
        return False
    if np.any(np.all(arr == 1.0, axis=0)):
        return True
    single = (np.ptp(arr, axis=0) == 0.0) & ~np.all(arr == 0.0, axis=0)
    if np.any(single):
        return True
    nobs = arr.shape[0]
    peak = np.maximum(arr.max(axis=0), -arr.min(axis=0))
    nonzero = peak != 0.0
    if not np.any(nonzero):
        return False
    scaled = arr[:, nonzero] / peak[nonzero]
    ones = np.ones(nobs, dtype=np.float64)
    cond = max(scaled.shape) * np.finfo(np.float64).eps
    coef, _, rank, _ = np.linalg.lstsq(scaled, ones, rcond=cond)
    relative_resid = np.linalg.norm(ones - scaled @ coef) / np.sqrt(float(nobs))
    tolerance = np.sqrt(np.finfo(np.float64).eps)
    return bool(rank < nobs and relative_resid <= tolerance)


def _append_constant_column(x, prepend=True):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("x must be one- or two-dimensional")
    if arr.shape[0] == 0:
        raise ValueError("x must have at least one observation")
    if has_constant_column(arr):
        return arr.copy(), False
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    if prepend:
        return np.hstack([ones, arr]), True
    return np.hstack([arr, ones]), True


def add_constant(x, prepend=True):
    return _append_constant_column(x, prepend=prepend)


def drop_missing_rows(arrays, labels=None, missing="drop"):
    """Apply one row mask to every array; arrays may be None."""
    present = [arr for arr in arrays if arr is not None]
    if not present:
        return list(arrays), [], np.zeros(0, dtype=int)
    if missing not in ("drop", "raise"):
        raise ValueError('missing must be "drop" or "raise"')
    mask = finite_mask(*present)
    dropped = np.nonzero(~mask)[0]
    if dropped.size and missing == "raise":
        if labels:
            message = "missing or non-finite values found in: " + ", ".join(labels)
        else:
            message = "missing or non-finite values found"
        raise ValueError(message)
    kept = [None if arr is None else arr[mask] for arr in arrays]
    return kept, dropped.tolist(), mask


def prepare_xy(y, x, *, add_constant=True, missing="drop", weights=None,
               columns=None, y_name=None, x_name="x"):
    """Prepare y, X and optional weights with aligned rows and column names."""
    y_arr = as_float_1d(y, "dependent variable")
    x_arr = as_float_2d(x, "exog")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("dependent variable and exog must have the same length")
    if columns is not None:
        column_names = [str(name) for name in columns]
        if len(column_names) != x_arr.shape[1]:
            raise ValueError("columns must name every exog column")
    else:
        column_names = names_for(x, x_arr.shape[1], x_name)
    dep_name = str(y_name) if y_name is not None else dependent_name(y, "y")
    weights_arr = None
    if weights is not None:
        weights_arr = as_float_1d(weights, "weights")
        if weights_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("weights must have the same length as observations")
    n_original = y_arr.shape[0]
    kept, dropped, _ = drop_missing_rows(
        [y_arr, x_arr, weights_arr], labels=["dependent", "exog", "weights"],
        missing=missing,
    )
    y_clean, x_clean, weights_clean = kept
    if y_clean.shape[0] == 0:
        raise ValueError("no observations remain after removing missing rows")
    if weights_clean is not None:
        if np.any(weights_clean <= 0):
            raise ValueError("weights must be strictly positive")
        weights_clean = normalize_weights(weights_clean, weights_clean.shape[0])
    column_count = x_clean.shape[1]
    if column_count and x_clean.shape[0]:
        constant_before = bool(np.any(np.ptp(x_clean, axis=0) == 0.0))
    else:
        constant_before = False
    added = False
    if add_constant and not constant_before:
        x_clean, added = _append_constant_column(x_clean, prepend=True)
        column_names = ["const"] + column_names
    info = DesignInfo(
        names=column_names,
        n_original=n_original,
        n_used=int(y_clean.shape[0]),
        dropped_rows=dropped,
        added_constant=added,
        constant_present=bool(constant_before or add_constant),
        rank_matrix=x_clean,
        ncols=int(x_clean.shape[1]),
    )
    return y_clean, x_clean, weights_clean, info


def add_constant_for_prediction(x, info):
    arr = as_float_2d(x, "exog")
    if info.ncols == arr.shape[1] + 1 and info.added_constant:
        return np.hstack([np.ones((arr.shape[0], 1), dtype=np.float64), arr])
    if arr.shape[1] != info.ncols:
        raise ValueError(
            "prediction exog must have %d columns" % info.ncols
        )
    return arr


def categorical_matrix(values, *, drop_first=True, prefix="cat",
                       categories=None):
    """Encode one categorical variable as 0/1 indicator columns.

    Returns the matrix and the category labels. The reference category, when
    drop_first is True, is the first sorted category.
    """
    raw = np.asarray(to_numpy(values))
    if raw.ndim != 1:
        raise ValueError("categorical values must be one-dimensional")
    if categories is None:
        unique = np.unique(raw)
        categories = list(unique)
    else:
        categories = list(categories)
    if not categories:
        raise ValueError("categories must not be empty")
    if drop_first:
        levels = categories[1:]
    else:
        levels = categories
    columns = []
    names = []
    for level in levels:
        columns.append((raw == level).astype(np.float64))
        names.append("%s_%s" % (prefix, level))
    if columns:
        matrix = np.column_stack(columns)
    else:
        matrix = np.zeros((raw.shape[0], 0), dtype=np.float64)
    return matrix, names, categories


def design_matrix(columns_data, *, add_constant=False, missing="drop",
                  prefixes=None):
    """Stack numeric and categorical columns into a design matrix.

    ``columns_data`` is a sequence of tuples ``(name, values, is_categorical,
    drop_first)``. This helper is deliberately explicit and language neutral.
    """
    arrays = []
    names = []
    raw_rows = None
    for index, item in enumerate(columns_data):
        if len(item) == 2:
            name, values = item
            categorical = False
            drop_first = True
        elif len(item) == 3:
            name, values, categorical = item
            drop_first = True
        else:
            name, values, categorical, drop_first = item
        if raw_rows is None:
            raw_rows = len(values)
        elif len(values) != raw_rows:
            raise ValueError("all design columns must have the same length")
        if categorical:
            matrix, cat_names, _ = categorical_matrix(
                values, drop_first=drop_first,
                prefix=str(name),
            )
            arrays.append(matrix)
            names.extend(cat_names)
        else:
            vec = as_float_1d(values, str(name)).reshape(-1, 1)
            arrays.append(vec)
            names.append(str(name))
    if not arrays:
        raise ValueError("at least one design column is required")
    matrix = np.hstack(arrays)
    if add_constant and not has_constant_column(matrix):
        matrix = np.hstack([np.ones((matrix.shape[0], 1), dtype=np.float64),
                            matrix])
        names = ["const"] + names
    mask = finite_mask(matrix)
    if missing == "raise" and not np.all(mask):
        raise ValueError("missing or non-finite values found in design columns")
    matrix = matrix[mask]
    if matrix.shape[0] == 0:
        raise ValueError("no observations remain after removing missing rows")
    return matrix, names


def combine_groups(groups, n):
    """Validate and encode one or two cluster variables as integer codes."""
    if groups is None:
        raise ValueError("groups are required for clustered covariance")
    if isinstance(groups, (list, tuple)) and len(groups) == 2 and not isinstance(groups[0], (int, np.integer)):
        first_raw = np.asarray(to_numpy(groups[0]))
        second_raw = np.asarray(to_numpy(groups[1]))
        if first_raw.ndim != 1 or second_raw.ndim != 1:
            raise ValueError("each cluster variable must be one-dimensional")
        arr = np.column_stack([first_raw, second_raw])
    else:
        raw = np.asarray(to_numpy(groups))
        if raw.ndim == 1:
            arr = raw.reshape(-1, 1)
        elif raw.ndim == 2:
            arr = raw
        else:
            raise ValueError("groups must be one- or two-dimensional")
    if arr.shape[0] != n:
        raise ValueError("groups must have one row per observation")
    if arr.shape[1] < 1 or arr.shape[1] > 2:
        raise ValueError("only one-way or two-way clustering is supported")
    if arr.dtype.kind in "fc":
        values = arr.astype(np.float64, copy=False)
        if np.any(np.isnan(values)) or np.any(np.isinf(values)):
            raise ValueError("groups cannot contain missing values")
    elif arr.dtype.kind == "O":
        for value in arr.reshape(-1):
            if value is None:
                raise ValueError("groups cannot contain missing values")
            if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
                raise ValueError("groups cannot contain missing values")
    encoded = np.empty((n, arr.shape[1]), dtype=np.int64)
    for j in range(arr.shape[1]):
        _, inverse = np.unique(arr[:, j], return_inverse=True)
        encoded[:, j] = inverse.astype(np.int64)
    return encoded


def check_inputs_same_length(**arrays):
    n = None
    for name, value in arrays.items():
        if value is None:
            continue
        size = len(value)
        if n is None:
            n = size
        elif size != n:
            raise ValueError("%s must have the same number of rows" % name)
    return n