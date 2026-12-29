"""Randomization inference helpers shared by placebo and experiment modules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _as_float_1d(values, name, n=None):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if n is not None and arr.shape[0] != n:
        raise ValueError("%s must have length %d" % (name, int(n)))
    if arr.size == 0:
        raise ValueError("%s must not be empty" % name)
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain finite values" % name)
    return arr


def permutation_pvalue(observed, distribution, alternative="two-sided", add_one=True):
    """Compute a permutation p-value from placebo or permuted statistics.

    ``distribution`` contains permuted statistics excluding the observed
    statistic. With ``add_one=True`` the p-value is
    ``(1 + extreme count) / (len(distribution) + 1)``. ``alternative`` is
    ``"two-sided"``, ``"greater"`` or ``"less"``.
    """
    observed_value = float(observed)
    dist = _as_float_1d(distribution, "distribution")
    if not math.isfinite(observed_value):
        raise ValueError("observed must be finite")
    alt = str(alternative).strip().lower()
    if alt not in ("two-sided", "greater", "less"):
        raise ValueError('alternative must be "two-sided", "greater" or "less"')
    # Exact permutation distributions contain repeated statistics whose
    # floating-point sums can differ in the last bits. Treat near-equal
    # statistics as ties rather than misclassifying boundary permutations.
    scale = max(1.0, abs(observed_value), float(np.max(np.abs(dist))))
    tol = 1e-12 * scale
    if alt == "two-sided":
        extreme = int(np.sum(np.abs(dist) >= abs(observed_value) - tol))
    elif alt == "greater":
        extreme = int(np.sum(dist >= observed_value - tol))
    else:
        extreme = int(np.sum(dist <= observed_value + tol))
    if add_one:
        return float(extreme + 1) / float(dist.size + 1)
    return float(extreme) / float(dist.size)


def extract_estimate(value, name="estimate"):
    """Extract a scalar estimate from a number or result container."""
    if value is None:
        raise ValueError("%s is missing" % name)
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    for attr in ("estimate", "theta", "coef", "att"):
        if hasattr(value, attr):
            candidate = getattr(value, attr)
            if candidate is not None:
                return float(np.asarray(candidate, dtype=np.float64).reshape(-1)[0])
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 1:
        return float(arr.reshape(-1)[0])
    raise ValueError("%s cannot be converted to a scalar estimate" % name)


def validate_alternative(alternative):
    alt = str(alternative).strip().lower()
    if alt not in ("two-sided", "greater", "less"):
        raise ValueError('alternative must be "two-sided", "greater" or "less"')
    return alt


def randomize_answer(pvalue, alpha=0.05):
    return bool(float(pvalue) < float(alpha))