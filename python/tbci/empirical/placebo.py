"""Placebo tests and negative-control outcome diagnostics."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ._unsupported import is_unsupported
from .ols import ols
from .randomization import (
    _as_float_1d,
    extract_estimate,
    permutation_pvalue,
    validate_alternative,
)


def _default_estimator(y, treat, covariates=None):
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treat, "treat", y_arr.shape[0])
    if covariates is None:
        x = t_arr.reshape(-1, 1)
        model = ols(y_arr, x, add_constant=True, columns=["treat"])
        return float(model.params[1])
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.ndim != 2 or cov.shape[0] != y_arr.shape[0]:
        raise ValueError("covariates must be two-dimensional with one row per observation")
    if not np.all(np.isfinite(cov)):
        raise ValueError("covariates must contain finite values")
    design = np.column_stack([t_arr, cov])
    model = ols(y_arr, design, add_constant=True,
                columns=["treat"] + ["z%d" % (j + 1) for j in range(cov.shape[1])])
    return float(model.params[1])


def _check_n(n, name):
    value = int(n)
    if value < 1:
        raise ValueError("%s must be a positive integer" % name)
    return value


def _shuffle_permutation(treat, rng):
    return rng.permutation(treat)


def _cluster_permutation(treat, clusters, rng):
    arr = np.asarray(clusters)
    if arr.ndim != 1 or arr.shape[0] != treat.shape[0]:
        raise ValueError("clusters must be one-dimensional and match treat")
    unique = []
    seen = {}
    codes = np.empty(arr.shape[0], dtype=np.int64)
    for index, value in enumerate(arr.tolist()):
        key = str(value)
        if key not in seen:
            seen[key] = len(unique)
            unique.append(key)
        codes[index] = seen[key]
    k = len(unique)
    if k < 2:
        raise ValueError("cluster permutation requires at least two clusters")
    block_values = []
    for c in range(k):
        values = treat[codes == c]
        if values.size > 1 and not np.all(values == values[0]):
            raise ValueError("cluster permutation requires treatment constant within cluster")
        block_values.append(float(values[0]))
    order = rng.permutation(k)
    permuted_blocks = [block_values[order[c]] for c in range(k)]
    return np.asarray([permuted_blocks[int(code)] for code in codes], dtype=np.float64)


def _prepare_entities(entity):
    arr = np.asarray(entity)
    if arr.ndim != 1:
        raise ValueError("entity must be one-dimensional")
    labels = [str(value) for value in arr.tolist()]
    uniques = sorted(set(labels))
    return labels, uniques


def _is_panel_balanced(labels, uniques):
    counts = [labels.count(label) for label in uniques]
    return len(set(counts)) == 1 and counts[0] > 0


def _pseudo_time_permutation(treat, entity, time, rng):
    labels, uniques = _prepare_entities(entity)
    t_arr = _as_float_1d(time, "time", treat.shape[0])
    result = np.empty_like(treat)
    for label in uniques:
        rows = [i for i, value in enumerate(labels) if value == label]
        order = sorted(rows, key=lambda i: t_arr[i])
        values = treat[order]
        n = values.size
        if n < 2:
            raise ValueError("pseudo_time requires at least two periods per entity")
        if np.all(values == values[0]):
            result[order] = values
            continue
        shift = int(rng.integers(1, n))
        result[order] = np.roll(values, shift)
    return result.reshape(-1)


def _pseudo_unit_permutation(treat, entity, rng):
    labels, uniques = _prepare_entities(entity)
    if not _is_panel_balanced(labels, uniques):
        raise ValueError("pseudo_unit requires a balanced panel of equal-length entity blocks")
    k = len(uniques)
    if k < 2:
        raise ValueError("pseudo_unit requires at least two entities")
    order = rng.permutation(k)
    result = np.empty_like(treat)
    for index, label in enumerate(uniques):
        rows = [i for i, value in enumerate(labels) if value == label]
        donor_label = uniques[int(order[index])]
        donor_rows = [i for i, value in enumerate(labels) if value == donor_label]
        result[rows] = treat[donor_rows]
    return result.reshape(-1)


def _validate_scheme_inputs(treat, scheme_name, clusters, entity=None, time=None, rng=None):
    if scheme_name == "cluster":
        _cluster_permutation(treat, clusters, rng)
    elif scheme_name == "pseudo_time":
        _pseudo_time_permutation(treat, entity, time, rng)
    elif scheme_name == "pseudo_unit":
        _pseudo_unit_permutation(treat, entity, rng)


def _exact_binary_permutations(treat, max_exact=5000):
    t_arr = _as_float_1d(treat, "treat")
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("exact permutation requires binary 0/1 treatment")
    n_treated = int(np.sum(t_arr == 1.0))
    n = t_arr.shape[0]
    total = math.comb(n, n_treated)
    if total > int(max_exact):
        raise ValueError("exact permutation has %d assignments, above max_exact=%d" % (total, int(max_exact)))
    observed_key = tuple(int(v) for v in t_arr.tolist())
    output = []
    for indices in itertools.combinations(range(n), n_treated):
        candidate = np.zeros(n, dtype=np.float64)
        candidate[list(indices)] = 1.0
        if tuple(int(v) for v in candidate.tolist()) == observed_key:
            continue
        output.append(candidate)
    return output


@dataclass
class PlaceboResult:
    """Result of a placebo permutation or pseudo-assignment test."""

    observed: float
    placebo: np.ndarray
    pvalue: float
    pvalue_two_sided: float
    pvalue_greater: float
    pvalue_less: float
    alternative: str
    scheme: str
    n_rep: int
    n_success: int
    n_fail: int
    failures: List[str]
    seed: Optional[int]
    exact: bool

    def as_dict(self):
        return {
            "observed": float(self.observed),
            "placebo_mean": float(np.mean(self.placebo)),
            "placebo_std": float(np.std(self.placebo, ddof=1)) if self.placebo.size > 1 else float("nan"),
            "placebo_min": float(np.min(self.placebo)),
            "placebo_max": float(np.max(self.placebo)),
            "pvalue": float(self.pvalue),
            "pvalue_two_sided": float(self.pvalue_two_sided),
            "pvalue_greater": float(self.pvalue_greater),
            "pvalue_less": float(self.pvalue_less),
            "alternative": self.alternative,
            "scheme": self.scheme,
            "n_rep": int(self.n_rep),
            "n_success": int(self.n_success),
            "n_fail": int(self.n_fail),
            "failures": list(self.failures),
            "seed": self.seed,
            "exact": bool(self.exact),
        }

    def summary(self):
        lines = [
            "Placebo test",
            "Scheme: %s" % self.scheme,
            "Observed: %.6f" % self.observed,
            "Placebo draws: %d successful, %d failed" % (self.n_success, self.n_fail),
            "P-value: %.6f" % self.pvalue,
        ]
        return "\n".join(lines)


def placebo_test(
    y,
    treat,
    estimator=None,
    *,
    covariates=None,
    clusters=None,
    entity=None,
    time=None,
    scheme="permutation",
    n_rep=999,
    seed=42,
    alternative="two-sided",
    exact=False,
    max_exact=5000,
    progress=None,
):
    """Run a placebo test by reassigning treatment and recomputing a statistic.

    ``estimator`` may be omitted for the OLS coefficient of treatment in a
    regression on treatment and ``covariates``. A callable estimator receives
    ``y`` and the permuted treatment vector and should return a scalar or a
    result with an ``estimate``, ``theta``, ``coef`` or ``att`` attribute.
    ``scheme`` supports unit permutation, cluster permutation, pseudo-time
    within-entity rotation and pseudo-unit block reassignment. Failures on
    permuted samples are counted and excluded from the reference distribution.
    """
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treat, "treat", y_arr.shape[0])
    n_rep = _check_n(n_rep, "n_rep")
    alt = validate_alternative(alternative)
    scheme_name = str(scheme).strip().lower()
    if scheme_name not in ("permutation", "cluster", "pseudo_time", "pseudo_unit"):
        raise ValueError(
            'scheme must be "permutation", "cluster", "pseudo_time" or "pseudo_unit"'
        )
    if clusters is None and scheme_name == "cluster":
        raise ValueError("clusters are required for scheme='cluster'")
    if entity is None and scheme_name in ("pseudo_time", "pseudo_unit"):
        raise ValueError("entity is required for pseudo_time and pseudo_unit")
    if time is None and scheme_name == "pseudo_time":
        raise ValueError("time is required for pseudo_time")
    if scheme_name != "permutation":
        _validate_scheme_inputs(t_arr, scheme_name, clusters, entity=entity, time=time,
                                rng=np.random.default_rng(0))
    if exact and scheme_name == "permutation":
        _exact_binary_permutations(t_arr, max_exact=max_exact)
    if estimator is None:
        estimator_fn = lambda yy, tt: _default_estimator(yy, tt, covariates=covariates)
    elif callable(estimator):
        estimator_fn = estimator
    else:
        raise TypeError("estimator must be callable or None")

    observed_raw = estimator_fn(y_arr, t_arr)
    if is_unsupported(observed_raw):
        return observed_raw
    observed = extract_estimate(observed_raw, "observed estimate")
    if not math.isfinite(observed):
        raise ValueError("observed estimate must be finite")
    rng = np.random.default_rng(seed)
    placebo_values = []
    failures = []
    n_fail = 0
    if exact:
        if scheme_name != "permutation":
            raise ValueError("exact=True is supported only for scheme='permutation'")
        candidates = _exact_binary_permutations(t_arr, max_exact=max_exact)
    else:
        candidates = None
    total_draws = len(candidates) if candidates is not None else n_rep
    from ..shared.progress import resolve_progress, report

    reporter = resolve_progress(progress, "placebo_test")
    report(reporter, 0, total_draws)
    for draw in range(total_draws):
        if candidates is not None:
            permuted = candidates[draw]
        elif scheme_name == "permutation":
            permuted = _shuffle_permutation(t_arr, rng)
        elif scheme_name == "cluster":
            permuted = _cluster_permutation(t_arr, clusters, rng)
        elif scheme_name == "pseudo_time":
            permuted = _pseudo_time_permutation(t_arr, entity, time, rng)
        else:
            permuted = _pseudo_unit_permutation(t_arr, entity, rng)
        try:
            raw = estimator_fn(y_arr, permuted)
            if is_unsupported(raw):
                raise ValueError("estimator returned UnsupportedOperation")
            value = extract_estimate(raw, "placebo estimate")
            if not math.isfinite(value):
                raise ValueError("placebo estimate is not finite")
            placebo_values.append(value)
        except Exception as exc:
            n_fail += 1
            if len(failures) < 20:
                failures.append("%s: %s" % (type(exc).__name__, exc))
        report(reporter, draw + 1, total_draws)
    if not placebo_values:
        raise ValueError("all placebo draws failed; check estimator and scheme")
    placebo_arr = np.asarray(placebo_values, dtype=np.float64)
    p_two = permutation_pvalue(observed, placebo_arr, "two-sided", add_one=True)
    p_greater = permutation_pvalue(observed, placebo_arr, "greater", add_one=True)
    p_less = permutation_pvalue(observed, placebo_arr, "less", add_one=True)
    p_selected = {"two-sided": p_two, "greater": p_greater, "less": p_less}[alt]
    return PlaceboResult(
        observed=float(observed),
        placebo=placebo_arr,
        pvalue=p_selected,
        pvalue_two_sided=p_two,
        pvalue_greater=p_greater,
        pvalue_less=p_less,
        alternative=alt,
        scheme=scheme_name,
        n_rep=int(n_rep),
        n_success=int(placebo_arr.size),
        n_fail=int(n_fail),
        failures=failures,
        seed=None if seed is None else int(seed),
        exact=bool(exact),
    )


@dataclass
class NegativeControlResult:
    """Treatment effect on a negative-control outcome with HC1 inference."""

    estimate: float
    std_error: float
    t_stat: float
    p_value: float
    ci_lower: float
    ci_upper: float
    nobs: int
    alpha: float
    rejects_null: bool

    def as_dict(self):
        return {
            "estimate": float(self.estimate),
            "std_error": float(self.std_error),
            "t_stat": float(self.t_stat),
            "p_value": float(self.p_value),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "nobs": int(self.nobs),
            "alpha": float(self.alpha),
            "rejects_null": bool(self.rejects_null),
        }


def negative_control_test(
    y,
    treat,
    covariates=None,
    *,
    cov_type="HC1",
    alpha=0.05,
):
    """Estimate a treatment effect on a negative-control outcome.

    The null of no effect should not be rejected for a valid negative
    control. The model is OLS with treatment and optional covariates and
    classical or HC covariance.
    """
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treat, "treat", y_arr.shape[0])
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must be binary 0/1")
    cov_name = str(cov_type).strip().lower().replace("-", "_")
    if cov_name not in ("nonrobust", "hc0", "hc1", "hc2", "hc3"):
        raise ValueError("cov_type must be nonrobust or HC0 to HC3")
    alpha_value = float(alpha)
    if not 0.0 < alpha_value < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if covariates is None:
        design = t_arr.reshape(-1, 1)
        names = ["treat"]
    else:
        cov = np.asarray(covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov.reshape(-1, 1)
        if cov.ndim != 2 or cov.shape[0] != y_arr.shape[0]:
            raise ValueError("covariates must be two-dimensional with one row per observation")
        design = np.column_stack([t_arr, cov])
        names = ["treat"] + ["z%d" % (j + 1) for j in range(cov.shape[1])]
    model = ols(y_arr, design, add_constant=True, columns=names,
                cov_type=cov_name, use_t=True)
    ci = model.conf_int(level=1.0 - alpha_value)
    return NegativeControlResult(
        estimate=float(model.params[1]),
        std_error=float(model.std_errors[1]),
        t_stat=float(model.tstats[1]),
        p_value=float(model.pvalues[1]),
        ci_lower=float(ci[1, 0]),
        ci_upper=float(ci[1, 1]),
        nobs=int(model.nobs),
        alpha=alpha_value,
        rejects_null=bool(float(model.pvalues[1]) < alpha_value),
    )