"""Experimental randomization designs, balance diagnostics and inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._distributions import f_sf, t_ppf, t_two_sided_pvalue
from .placebo import _exact_binary_permutations
from .randomization import (
    _as_float_1d,
    extract_estimate,
    permutation_pvalue,
    validate_alternative,
)


def _validate_n(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("%s must be a positive integer" % name)
    try:
        number = int(value)
    except Exception:
        raise ValueError("%s must be a positive integer" % name)
    if number != value or number < 1:
        raise ValueError("%s must be a positive integer" % name)
    return number


def _validate_nonnegative_int(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("%s must be a nonnegative integer" % name)
    try:
        number = int(value)
    except Exception:
        raise ValueError("%s must be a nonnegative integer" % name)
    if number != value or number < 0:
        raise ValueError("%s must be a nonnegative integer" % name)
    return number


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    try:
        result = value != value
        if isinstance(result, (bool, np.bool_)):
            return bool(result)
    except Exception:
        return False
    return False


def _encode_labels(values, name, n=None):
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError("%s must be one-dimensional" % name)
    if n is not None and arr.shape[0] != int(n):
        raise ValueError("%s must have length %d" % (name, int(n)))
    if arr.size == 0:
        raise ValueError("%s must not be empty" % name)
    items = arr.tolist()
    for value in items:
        if _is_missing(value):
            raise ValueError("%s must not contain missing values" % name)
    try:
        unique = sorted(set(items))
    except TypeError:
        unique = sorted(set(items), key=lambda value: str(value))
    index = {value: position for position, value in enumerate(unique)}
    codes = np.asarray([index[value] for value in items], dtype=np.int64)
    return codes, unique


def _normalize_prob(n_arms, prob):
    if n_arms < 2:
        raise ValueError("n_arms must be at least 2")
    if prob is None:
        return np.full(n_arms, 1.0 / float(n_arms), dtype=np.float64)
    arr = np.asarray(prob, dtype=np.float64)
    if arr.ndim == 0:
        if n_arms != 2:
            raise ValueError("scalar prob is valid only when n_arms == 2")
        p = float(arr)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError("prob must lie in [0, 1]")
        return np.asarray([1.0 - p, p], dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.shape[0] != n_arms:
        raise ValueError("prob must contain one entry per arm")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("prob must contain nonnegative finite values")
    if abs(float(np.sum(arr)) - 1.0) > 1e-9:
        raise ValueError("prob must sum to 1")
    return arr.astype(np.float64, copy=True)


def _complete_ra(n, prob, rng):
    # Same allocation rule as randomizr::complete_ra and StatsPAI: every
    # arm receives floor(n * prob) units and the remaining misfits are
    # sampled without replacement with probabilities proportional to the
    # fractional remainders before the labels are permuted.
    floor = np.floor(n * prob + 1e-9).astype(np.int64)
    remainder = int(n - int(floor.sum()))
    labels = np.repeat(np.arange(prob.shape[0], dtype=np.int64), floor)
    if remainder > 0:
        fix = n * prob - floor
        fix = np.clip(fix, 0.0, None)
        extra = rng.choice(prob.shape[0], size=remainder, replace=False,
                           p=fix / fix.sum())
        labels = np.concatenate([labels, extra])
    rng.shuffle(labels)
    return labels.astype(np.int64, copy=False)


def _arm_counts(assignment, n_arms):
    return [int(value) for value in np.bincount(assignment, minlength=n_arms)]


@dataclass
class RandomizationDesign:
    """Result of an experimental treatment assignment."""

    assignment: np.ndarray
    method: str
    n_units: int
    n_arms: int
    arm_counts: List[int]
    prob: List[float]
    seed: Optional[int]
    n_treated: Optional[int] = None
    n_control: Optional[int] = None
    strata_labels: Optional[List[Any]] = None
    block_labels: Optional[List[Any]] = None
    cluster_labels: Optional[List[Any]] = None
    cluster_sizes: Optional[List[int]] = None
    cluster_assignment: Optional[np.ndarray] = None
    cluster_arm_counts: Optional[List[int]] = None

    def as_dict(self):
        return {
            "assignment": [int(value) for value in self.assignment.tolist()],
            "method": self.method,
            "n_units": int(self.n_units),
            "n_arms": int(self.n_arms),
            "arm_counts": [int(value) for value in self.arm_counts],
            "prob": [float(value) for value in self.prob],
            "seed": self.seed,
            "n_treated": self.n_treated,
            "n_control": self.n_control,
            "strata_labels": None if self.strata_labels is None else list(self.strata_labels),
            "block_labels": None if self.block_labels is None else list(self.block_labels),
            "cluster_labels": None if self.cluster_labels is None else list(self.cluster_labels),
            "cluster_sizes": None if self.cluster_sizes is None else [int(v) for v in self.cluster_sizes],
            "cluster_assignment": None if self.cluster_assignment is None else [
                int(value) for value in self.cluster_assignment.tolist()
            ],
            "cluster_arm_counts": None if self.cluster_arm_counts is None else [
                int(value) for value in self.cluster_arm_counts
            ],
        }


def simple_randomization(n, *, n_arms=2, prob=None, seed=None):
    """Independent Bernoulli arm assignment for each unit."""
    n_units = _validate_n(n, "n")
    arms = _validate_n(n_arms, "n_arms")
    if arms < 2:
        raise ValueError("n_arms must be at least 2")
    prob_arr = _normalize_prob(arms, prob)
    rng = np.random.default_rng(seed)
    assignment = rng.choice(arms, size=n_units, p=prob_arr).astype(np.int64)
    counts = _arm_counts(assignment, arms)
    return RandomizationDesign(
        assignment=assignment, method="simple", n_units=n_units, n_arms=arms,
        arm_counts=counts, prob=prob_arr.tolist(), seed=seed,
        n_treated=counts[1] if arms == 2 else None,
        n_control=(n_units - counts[1]) if arms == 2 else None,
    )


def complete_randomization(n, *, n_treated=None, n_arms=2, prob=None, seed=None):
    """Complete randomization with fixed arm counts or equal allocation."""
    n_units = _validate_n(n, "n")
    arms = _validate_n(n_arms, "n_arms")
    if arms < 2:
        raise ValueError("n_arms must be at least 2")
    if n_treated is not None:
        if arms != 2:
            raise ValueError("n_treated is valid only when n_arms == 2")
        if prob is not None:
            raise ValueError("pass either n_treated or prob, not both")
        k = _validate_nonnegative_int(n_treated, "n_treated")
        if k > n_units:
            raise ValueError("n_treated must not exceed n")
        prob_arr = np.asarray(
            [(n_units - k) / float(n_units), k / float(n_units)],
            dtype=np.float64,
        )
    else:
        prob_arr = _normalize_prob(arms, prob)
    rng = np.random.default_rng(seed)
    assignment = _complete_ra(n_units, prob_arr, rng)
    counts = _arm_counts(assignment, arms)
    return RandomizationDesign(
        assignment=assignment, method="complete", n_units=n_units,
        n_arms=arms, arm_counts=counts, prob=prob_arr.tolist(), seed=seed,
        n_treated=counts[1] if arms == 2 else None,
        n_control=(n_units - counts[1]) if arms == 2 else None,
    )


def _group_randomization(values, name, method, n_treated, n_arms, prob, seed):
    codes, labels = _encode_labels(values, name)
    n_units = int(codes.shape[0])
    arms = _validate_n(n_arms, "n_arms")
    if arms < 2:
        raise ValueError("n_arms must be at least 2")
    if n_treated is not None:
        if arms != 2:
            raise ValueError("n_treated is valid only when n_arms == 2")
        if prob is not None:
            raise ValueError("pass either n_treated or prob, not both")
        if isinstance(n_treated, (bool, np.bool_)):
            raise ValueError("n_treated must be a nonnegative integer")
        try:
            k = int(n_treated)
        except Exception:
            raise ValueError("n_treated must be a nonnegative integer")
        if k != n_treated or k < 0:
            raise ValueError("n_treated must be a nonnegative integer")
    else:
        k = None
        prob_arr = _normalize_prob(arms, prob)
    if k is not None:
        base_prob = None
    else:
        base_prob = prob_arr
    rng = np.random.default_rng(seed)
    assignment = np.empty(n_units, dtype=np.int64)
    for group in range(len(labels)):
        idx = np.flatnonzero(codes == group)
        m = int(idx.shape[0])
        if k is not None:
            if k > m:
                raise ValueError(
                    "n_treated=%d exceeds group size %d" % (k, m)
                )
            local_prob = np.asarray(
                [(m - k) / float(m), k / float(m)], dtype=np.float64
            )
        else:
            local_prob = base_prob
        assignment[idx] = _complete_ra(m, local_prob, rng)
    counts = _arm_counts(assignment, arms)
    stored_prob = [float(v) for v in base_prob] if base_prob is not None else None
    meta = {
        "strata_labels": labels if method == "stratified" else None,
        "block_labels": labels if method == "block" else None,
    }
    return RandomizationDesign(
        assignment=assignment, method=method, n_units=n_units,
        n_arms=arms, arm_counts=counts,
        prob=stored_prob if stored_prob is not None else [],
        seed=seed,
        n_treated=counts[1] if arms == 2 else None,
        n_control=(n_units - counts[1]) if arms == 2 else None,
        **meta,
    )


def stratified_randomization(strata, *, n_treated=None, n_arms=2,
                             prob=None, seed=None):
    """Complete randomization within each stratum."""
    return _group_randomization(
        strata, "strata", "stratified", n_treated, n_arms, prob, seed
    )


def block_randomization(blocks, *, n_treated=None, n_arms=2,
                        prob=None, seed=None):
    """Permuted-block randomization with fixed allocation within blocks.

    Block randomization is the special case of stratified randomization
    whose strata are the randomization blocks. ``n_treated`` fixes the
    treated count in every block, while ``prob`` allows unequal allocation.
    """
    return _group_randomization(
        blocks, "blocks", "block", n_treated, n_arms, prob, seed
    )


def cluster_randomization(cluster_ids, *, n_clusters_treated=None,
                          n_arms=2, prob=None, strata=None, seed=None):
    """Assign whole clusters to arms, optionally within strata."""
    cluster_codes, cluster_labels = _encode_labels(cluster_ids, "cluster_ids")
    n_units = int(cluster_codes.shape[0])
    n_clusters = len(cluster_labels)
    if n_clusters < 2:
        raise ValueError("cluster randomization requires at least two clusters")
    arms = _validate_n(n_arms, "n_arms")
    if arms < 2:
        raise ValueError("n_arms must be at least 2")
    strata_codes = None
    strata_labels = None
    if strata is not None:
        if n_clusters_treated is not None:
            raise ValueError(
                "n_clusters_treated is not supported together with strata"
            )
        strata_codes, strata_labels = _encode_labels(strata, "strata", n=n_units)
        cluster_strata = np.empty(n_clusters, dtype=np.int64)
        for c in range(n_clusters):
            local = np.unique(strata_codes[cluster_codes == c])
            if local.shape[0] != 1:
                raise ValueError(
                    "cluster %r spans more than one stratum" % (cluster_labels[c],)
                )
            cluster_strata[c] = int(local[0])
    if n_clusters_treated is not None:
        if arms != 2:
            raise ValueError("n_clusters_treated is valid only when n_arms == 2")
        if prob is not None:
            raise ValueError("pass either n_clusters_treated or prob, not both")
        if isinstance(n_clusters_treated, (bool, np.bool_)):
            raise ValueError("n_clusters_treated must be a nonnegative integer")
        try:
            k = int(n_clusters_treated)
        except Exception:
            raise ValueError("n_clusters_treated must be a nonnegative integer")
        if k != n_clusters_treated or k < 0:
            raise ValueError("n_clusters_treated must be a nonnegative integer")
        if k > n_clusters:
            raise ValueError("n_clusters_treated must not exceed the number of clusters")
        prob_arr = np.asarray(
            [(n_clusters - k) / float(n_clusters), k / float(n_clusters)],
            dtype=np.float64,
        )
    else:
        prob_arr = _normalize_prob(arms, prob)
    rng = np.random.default_rng(seed)
    cluster_assignment = np.empty(n_clusters, dtype=np.int64)
    if strata_codes is None:
        cluster_assignment[:] = _complete_ra(n_clusters, prob_arr, rng)
        method = "cluster"
    else:
        for group in range(len(strata_labels)):
            idx = np.flatnonzero(cluster_strata == group)
            if idx.size == 0:
                continue
            cluster_assignment[idx] = _complete_ra(int(idx.size), prob_arr, rng)
        method = "stratified_cluster"
    assignment = cluster_assignment[cluster_codes]
    counts = _arm_counts(assignment, arms)
    cluster_counts = _arm_counts(cluster_assignment, arms)
    cluster_sizes = [int(v) for v in np.bincount(cluster_codes, minlength=n_clusters)]
    return RandomizationDesign(
        assignment=assignment, method=method, n_units=n_units,
        n_arms=arms, arm_counts=counts, prob=prob_arr.tolist(), seed=seed,
        n_treated=counts[1] if arms == 2 else None,
        n_control=(n_units - counts[1]) if arms == 2 else None,
        strata_labels=strata_labels,
        cluster_labels=list(cluster_labels),
        cluster_sizes=cluster_sizes,
        cluster_assignment=cluster_assignment,
        cluster_arm_counts=cluster_counts,
    )


@dataclass
class ExperimentBalanceResult:
    """Covariate balance table for a randomized experiment."""

    table: List[Dict[str, Any]]
    normalized_diffs: Dict[str, float]
    omnibus_f: float
    omnibus_p: float
    n_treat: int
    n_control: int
    equal_var: bool = False

    def as_dict(self):
        return {
            "table": [dict(row) for row in self.table],
            "normalized_diffs": {
                key: float(value) for key, value in self.normalized_diffs.items()
            },
            "omnibus_f": float(self.omnibus_f),
            "omnibus_p": float(self.omnibus_p),
            "n_treat": int(self.n_treat),
            "n_control": int(self.n_control),
            "equal_var": bool(self.equal_var),
        }


def randomization_balance(treat, covariates, *, columns=None, equal_var=False):
    """Report arm means, normalized differences, t tests and omnibus F.

    Normalized differences follow Imbens and Rubin: the mean difference is
    divided by the square root of the average of the two arm variances.
    The omnibus F statistic regresses the treatment indicator on all
    covariates and uses the rank of the covariate matrix as numerator
    degrees of freedom.
    """
    t_arr = _as_float_1d(treat, "treat")
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must contain binary 0/1 values")
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.ndim != 2 or cov.shape[0] != t_arr.shape[0]:
        raise ValueError("covariates must be two-dimensional with one row per observation")
    if cov.shape[1] < 1:
        raise ValueError("covariates must contain at least one column")
    if not np.all(np.isfinite(cov)):
        raise ValueError("covariates must contain finite values")
    n_obs, n_cov = cov.shape
    if columns is None:
        names = ["x%d" % (j + 1) for j in range(n_cov)]
    else:
        names = [str(value) for value in list(columns)]
        if len(names) != n_cov:
            raise ValueError("columns must have one name per covariate")
    treated = t_arr == 1.0
    control = t_arr == 0.0
    n_t = int(np.sum(treated))
    n_c = int(np.sum(control))
    if n_t < 2 or n_c < 2:
        raise ValueError("each treatment arm needs at least two observations")
    rows = []
    norm_diffs = {}
    for j in range(n_cov):
        xt = cov[treated, j]
        xc = cov[control, j]
        mt = float(np.mean(xt))
        mc = float(np.mean(xc))
        st = float(np.std(xt, ddof=1))
        sc = float(np.std(xc, ddof=1))
        diff = mt - mc
        pooled_sd = math.sqrt(0.5 * (st * st + sc * sc))
        nd = diff / pooled_sd if pooled_sd > 0.0 else 0.0
        if equal_var:
            sp2 = ((n_t - 1) * st * st + (n_c - 1) * sc * sc) / float(n_t + n_c - 2)
            se = math.sqrt(sp2 * (1.0 / n_t + 1.0 / n_c))
            df = float(n_t + n_c - 2)
        else:
            v1 = st * st / n_t
            v0 = sc * sc / n_c
            se = math.sqrt(v1 + v0)
            denom = (v1 * v1 / (n_t - 1) + v0 * v0 / (n_c - 1))
            df = ((v1 + v0) ** 2 / denom) if denom > 0.0 else float("nan")
        if se > 0.0 and math.isfinite(df) and df > 0.0:
            t_stat = diff / se
            p_value = float(t_two_sided_pvalue(t_stat, df))
        else:
            t_stat = float("nan")
            p_value = float("nan")
        rows.append({
            "variable": names[j],
            "mean_treat": mt,
            "mean_control": mc,
            "diff": diff,
            "norm_diff": float(nd),
            "t_stat": float(t_stat),
            "p_value": float(p_value),
        })
        norm_diffs[names[j]] = float(nd)
    design = np.column_stack([np.ones(n_obs, dtype=np.float64), cov])
    beta = np.linalg.lstsq(design, t_arr, rcond=None)[0]
    resid = t_arr - design @ beta
    rss = float(resid @ resid)
    tss = float(np.sum((t_arr - np.mean(t_arr)) ** 2))
    rank = int(np.linalg.matrix_rank(design))
    k = rank - 1
    if k < 1:
        raise ValueError("every covariate is constant")
    df_resid = n_obs - k - 1
    if df_resid <= 0:
        raise ValueError("not enough residual degrees of freedom for the omnibus F test")
    if rss <= 0.0:
        raise ValueError("omnibus F test is undefined because treatment is perfectly explained")
    f_stat = ((tss - rss) / float(k)) / (rss / float(df_resid))
    f_p = float(f_sf(f_stat, float(k), float(df_resid)))
    return ExperimentBalanceResult(
        table=rows, normalized_diffs=norm_diffs,
        omnibus_f=float(f_stat), omnibus_p=f_p,
        n_treat=n_t, n_control=n_c, equal_var=bool(equal_var),
    )


@dataclass
class RandomizationTestResult:
    """Result of a randomization inference test for a binary experiment."""

    observed: float
    permutation_distribution: np.ndarray
    pvalue: float
    pvalue_two_sided: float
    pvalue_greater: float
    pvalue_less: float
    alternative: str
    design: str
    n_rep: int
    n_success: int
    n_fail: int
    failures: List[str]
    seed: Optional[int]
    exact: bool

    def as_dict(self):
        return {
            "observed": float(self.observed),
            "permutation_mean": float(np.mean(self.permutation_distribution)),
            "permutation_std": (
                float(np.std(self.permutation_distribution, ddof=1))
                if self.permutation_distribution.size > 1 else float("nan")
            ),
            "pvalue": float(self.pvalue),
            "pvalue_two_sided": float(self.pvalue_two_sided),
            "pvalue_greater": float(self.pvalue_greater),
            "pvalue_less": float(self.pvalue_less),
            "alternative": self.alternative,
            "design": self.design,
            "n_rep": int(self.n_rep),
            "n_success": int(self.n_success),
            "n_fail": int(self.n_fail),
            "failures": list(self.failures),
            "seed": self.seed,
            "exact": bool(self.exact),
        }


def _difference_in_means(y, treat):
    treated = treat == 1.0
    control = treat == 0.0
    if not np.any(treated) or not np.any(control):
        raise ValueError("both treatment arms must contain observations")
    return float(np.mean(y[treated]) - np.mean(y[control]))


def _experiment_statistic(y, treat, statistic):
    if statistic is None or statistic == "difference_in_means":
        return _difference_in_means(y, treat)
    if callable(statistic):
        return extract_estimate(statistic(y, treat), "statistic")
    raise ValueError(
        'statistic must be "difference_in_means" or a callable returning a scalar'
    )


def randomization_test(y, treat, *, strata=None, clusters=None, n_rep=999,
                       seed=42, alternative="two-sided", exact=False,
                       max_exact=5000, statistic=None, progress=None):
    """Randomization inference for an experimental binary treatment.

    The observed statistic is compared with its distribution under
    re-randomization. Strata preserve treated counts within strata;
    clusters permute whole-cluster assignments, and strata combined with
    clusters permute whole clusters within each stratum. The p-value uses
    ``permutation_pvalue`` with the ``1 + extreme`` finite-sample rule.
    """
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treat, "treat", y_arr.shape[0])
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must contain binary 0/1 values")
    if not np.any(t_arr == 1.0) or not np.any(t_arr == 0.0):
        raise ValueError("both treatment arms must contain observations")
    alt = validate_alternative(alternative)
    observed = _experiment_statistic(y_arr, t_arr, statistic)
    cluster_codes = None
    cluster_values = None
    cluster_strata = None
    strata_codes = None
    if clusters is not None:
        cluster_codes, cluster_labels = _encode_labels(clusters, "clusters", n=y_arr.shape[0])
        n_clusters = len(cluster_labels)
        if n_clusters < 2:
            raise ValueError("cluster permutation requires at least two clusters")
        cluster_values = np.empty(n_clusters, dtype=np.float64)
        for c in range(n_clusters):
            values = t_arr[cluster_codes == c]
            if values.size > 1 and not np.all(values == values[0]):
                raise ValueError("cluster permutation requires treatment constant within cluster")
            cluster_values[c] = float(values[0])
        if strata is not None:
            strata_codes, strata_labels = _encode_labels(strata, "strata", n=y_arr.shape[0])
            cluster_strata = np.empty(n_clusters, dtype=np.int64)
            for c in range(n_clusters):
                local = np.unique(strata_codes[cluster_codes == c])
                if local.shape[0] != 1:
                    raise ValueError("clusters must be nested within strata")
                cluster_strata[c] = int(local[0])
            design_label = "stratified_cluster"
        else:
            design_label = "cluster"
    elif strata is not None:
        strata_codes, strata_labels = _encode_labels(strata, "strata", n=y_arr.shape[0])
        design_label = "stratified"
    else:
        design_label = "complete"
    if exact:
        if design_label != "complete":
            raise ValueError("exact enumeration supports complete randomization only")
        assignments = _exact_binary_permutations(t_arr, max_exact=max_exact)
        from ..shared.progress import resolve_progress, report

        reporter = resolve_progress(progress, "randomization_test")
        total = len(assignments)
        report(reporter, 0, total)
        values = []
        for position, assignment in enumerate(assignments, 1):
            values.append(
                _experiment_statistic(y_arr, np.asarray(assignment, dtype=np.float64), statistic)
            )
            report(reporter, position, total)
        distribution = np.asarray(values, dtype=np.float64)
        pvalue = permutation_pvalue(observed, distribution, alternative=alt)
        return RandomizationTestResult(
            observed=observed, permutation_distribution=distribution,
            pvalue=pvalue,
            pvalue_two_sided=permutation_pvalue(observed, distribution, "two-sided"),
            pvalue_greater=permutation_pvalue(observed, distribution, "greater"),
            pvalue_less=permutation_pvalue(observed, distribution, "less"),
            alternative=alt, design=design_label, n_rep=int(distribution.size),
            n_success=int(distribution.size), n_fail=0, failures=[],
            seed=None, exact=True,
        )
    reps = _validate_n(n_rep, "n_rep")
    rng = np.random.default_rng(seed)
    draws = []
    failures = []
    from ..shared.progress import resolve_progress, report

    reporter = resolve_progress(progress, "randomization_test")
    report(reporter, 0, reps)
    for draw in range(reps):
        try:
            if cluster_codes is not None:
                if cluster_strata is None:
                    permuted_cluster = rng.permutation(cluster_values)
                else:
                    permuted_cluster = cluster_values.copy()
                    for group in range(int(np.max(cluster_strata)) + 1):
                        idx = np.flatnonzero(cluster_strata == group)
                        if idx.size:
                            permuted_cluster[idx] = rng.permutation(cluster_values[idx])
                perm_t = permuted_cluster[cluster_codes]
            elif strata_codes is not None:
                perm_t = np.empty_like(t_arr)
                for group in range(int(np.max(strata_codes)) + 1):
                    idx = np.flatnonzero(strata_codes == group)
                    perm_t[idx] = rng.permutation(t_arr[idx])
            else:
                perm_t = rng.permutation(t_arr)
            draws.append(_experiment_statistic(y_arr, perm_t, statistic))
        except Exception as exc:
            failures.append("%s: %s" % (type(exc).__name__, exc))
        report(reporter, draw + 1, reps)
    if not draws:
        raise ValueError("all randomization draws failed")
    distribution = np.asarray(draws, dtype=np.float64)
    pvalue = permutation_pvalue(observed, distribution, alternative=alt)
    return RandomizationTestResult(
        observed=observed, permutation_distribution=distribution,
        pvalue=pvalue,
        pvalue_two_sided=permutation_pvalue(observed, distribution, "two-sided"),
        pvalue_greater=permutation_pvalue(observed, distribution, "greater"),
        pvalue_less=permutation_pvalue(observed, distribution, "less"),
        alternative=alt, design=design_label, n_rep=reps,
        n_success=int(distribution.size), n_fail=len(failures),
        failures=failures, seed=seed, exact=False,
    )


@dataclass
class ExperimentEffectResult:
    """Difference-in-means estimate with Welch inference."""

    estimate: float
    std_error: float
    df: float
    t_stat: float
    pvalue: float
    ci_lower: float
    ci_upper: float
    n_treated: int
    n_control: int
    alpha: float

    def as_dict(self):
        return {
            "estimate": float(self.estimate),
            "std_error": float(self.std_error),
            "df": float(self.df),
            "t_stat": float(self.t_stat),
            "pvalue": float(self.pvalue),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "n_treated": int(self.n_treated),
            "n_control": int(self.n_control),
            "alpha": float(self.alpha),
        }


def experiment_effect(y, treat, *, alpha=0.05):
    """Difference in means with Welch standard error and t inference."""
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treat, "treat", y_arr.shape[0])
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must contain binary 0/1 values")
    alpha_value = float(alpha)
    if not 0.0 < alpha_value < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    yt = y_arr[t_arr == 1.0]
    yc = y_arr[t_arr == 0.0]
    n_t = int(yt.shape[0])
    n_c = int(yc.shape[0])
    if n_t < 2 or n_c < 2:
        raise ValueError("each treatment arm needs at least two observations")
    estimate = float(np.mean(yt) - np.mean(yc))
    v_t = float(np.var(yt, ddof=1)) / n_t
    v_c = float(np.var(yc, ddof=1)) / n_c
    variance = v_t + v_c
    if variance <= 0.0:
        raise ValueError("zero within-arm variance prevents Welch inference")
    std_error = math.sqrt(variance)
    denom = (v_t * v_t / (n_t - 1)) + (v_c * v_c / (n_c - 1))
    if denom <= 0.0:
        raise ValueError("Welch degrees of freedom are undefined")
    df = (variance * variance) / denom
    t_stat = estimate / std_error
    pvalue = float(t_two_sided_pvalue(t_stat, df))
    crit = float(t_ppf(1.0 - alpha_value / 2.0, df))
    return ExperimentEffectResult(
        estimate=estimate, std_error=std_error, df=float(df),
        t_stat=float(t_stat), pvalue=pvalue,
        ci_lower=estimate - crit * std_error,
        ci_upper=estimate + crit * std_error,
        n_treated=n_t, n_control=n_c, alpha=alpha_value,
    )