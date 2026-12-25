"""Compatibility helpers shared by the empirical estimators.

Only type conversion and Python 3.8 compatible aliases live here. Numerical
algorithms must not branch on the Python version.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


def to_numpy(value, dtype=None):
    """Convert array-like objects without importing pandas."""
    if value is None:
        return None
    if hasattr(value, "to_numpy"):
        array = value.to_numpy()
    elif hasattr(value, "ndarray"):
        array = value.ndarray
    elif hasattr(value, "values") and not isinstance(value, np.ndarray):
        array = value.values
    else:
        array = value
    return np.asarray(array, dtype=dtype)


def as_float_1d(value, name="array", allow_empty=False):
    array = np.asarray(to_numpy(value), dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        if array.ndim == 2 and 1 in array.shape:
            array = array.reshape(-1)
        else:
            raise ValueError("%s must be one-dimensional" % name)
    if array.size == 0 and not allow_empty:
        raise ValueError("%s must not be empty" % name)
    return array


def as_float_2d(value, name="array", allow_empty_columns=False):
    array = np.asarray(to_numpy(value), dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("%s must be two-dimensional" % name)
    if array.shape[0] == 0:
        raise ValueError("%s must have at least one observation" % name)
    if array.shape[1] == 0 and not allow_empty_columns:
        raise ValueError("%s must have at least one column" % name)
    return array


def names_for(value, ncols, default="x"):
    if value is not None and hasattr(value, "columns"):
        columns = list(value.columns)
        if len(columns) == ncols:
            return [str(name) for name in columns]
        if ncols == 1 and hasattr(value, "name") and value.name is not None:
            return [str(value.name)]
    return ["%s%d" % (default, index + 1) for index in range(ncols)]


def dependent_name(value, default="y"):
    if value is not None and hasattr(value, "name") and value.name is not None:
        return str(value.name)
    return default


def finite_mask(*arrays):
    """Return a row mask for rows that are finite in every supplied array."""
    n = None
    mask = None
    for array in arrays:
        if array is None:
            continue
        arr = np.asarray(array)
        if arr.ndim == 0:
            continue
        if n is None:
            n = arr.shape[0]
        elif arr.shape[0] != n:
            raise ValueError("all inputs must have the same number of rows")
        row_ok = np.isfinite(arr.astype(np.float64, copy=False))
        if row_ok.ndim == 1:
            row_mask = row_ok
        else:
            row_mask = row_ok.all(axis=1)
        mask = row_mask if mask is None else (mask & row_mask)
    if mask is None:
        return np.ones(0, dtype=bool)
    return mask


def has_missing(array):
    arr = np.asarray(array)
    if arr.dtype.kind in "fc":
        try:
            return bool(np.isnan(arr).any() or np.isinf(arr).any())
        except TypeError:
            return bool(np.isnan(arr).any())
    return False


def scalar_float(value, name="value"):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 0:
        raise TypeError("%s must be a scalar" % name)
    if not math.isfinite(float(arr)):
        raise ValueError("%s must be finite" % name)
    return float(arr)


def normalize_weights(weights, nobs):
    if weights is None:
        return np.ones(nobs, dtype=np.float64)
    arr = as_float_1d(weights, "weights")
    if arr.shape[0] != nobs:
        raise ValueError("weights must have one entry per observation")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights must be finite")
    if np.any(arr <= 0):
        raise ValueError("weights must be strictly positive")
    mean = float(arr.mean())
    if mean <= 0:
        raise ValueError("weights must have a positive mean")
    return arr / mean


def format_float(value, digits=4):
    if value is None:
        return "NA"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(x):
        return "NA"
    return ("%." + str(digits) + "f") % x


def format_pvalue(value):
    if value is None:
        return "NA"
    x = float(value)
    if not math.isfinite(x):
        return "NA"
    if x < 0.0001:
        return "<0.0001"
    return "%.4f" % x


def ensure_optional_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def is_scalar_number(value):
    return np.asarray(value).ndim == 0


def unique_count(values):
    if values is None:
        return 0
    arr = np.asarray(values)
    if arr.ndim == 1:
        return int(np.unique(arr).size)
    return int(np.unique(arr, axis=0).shape[0])


def index_of_first_difference(values):
    arr = np.asarray(values)
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=int)
    changed = np.empty(arr.shape[0], dtype=bool)
    changed[0] = True
    changed[1:] = arr[1:] != arr[:-1]
    return np.nonzero(changed)[0]


def broadcast_column(array, n):
    arr = np.asarray(array)
    if arr.ndim == 1 and arr.shape[0] == n:
        return arr
    if arr.ndim == 2 and arr.shape[0] == n:
        return arr
    raise ValueError("input must have %d rows" % n)