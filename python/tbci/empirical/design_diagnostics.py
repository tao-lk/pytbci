"""Design diagnostics for DiD, RD and propensity-score matching."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._distributions import normal_sf
from ._unsupported import is_unsupported
from .did import event_study, twfe_did
from .matching import MatchResult
from .placebo import placebo_test
from .rd import rdbwselect, rdrobust
from .randomization import _as_float_1d


@dataclass
class DIDPretrendSensitivity:
    pretrend_stat: Optional[float]
    pretrend_pvalue: Optional[float]
    pre_slope: float
    raw_post_average: float
    adjusted_post_average: float
    bias_adjustment: float
    relative_times: List[float]
    coefficients: List[float]
    drop_one: List[Dict[str, Any]]

    def as_dict(self):
        return {
            "pretrend_stat": self.pretrend_stat,
            "pretrend_pvalue": self.pretrend_pvalue,
            "pre_slope": float(self.pre_slope),
            "raw_post_average": float(self.raw_post_average),
            "adjusted_post_average": float(self.adjusted_post_average),
            "bias_adjustment": float(self.bias_adjustment),
            "relative_times": [float(v) for v in self.relative_times],
            "coefficients": [float(v) for v in self.coefficients],
            "drop_one": [dict(row) for row in self.drop_one],
        }


def _post_terms_and_coefs(result):
    event = getattr(result, "event_study", None)
    if event is None:
        raise ValueError("result does not contain event-study metadata")
    rel_times = np.asarray(event["relative_times"], dtype=np.float64)
    names = list(event["terms"])
    coefs = np.asarray([result.params[result.names.index(name)] for name in names],
                       dtype=np.float64)
    return rel_times, coefs


def did_pretrend_sensitivity(
    y,
    entity,
    time,
    event_time,
    *,
    window=None,
    bin_ends=True,
    reference=-1,
    covariates=None,
    cov_type="clustered",
    clusters=None,
    cluster_entity=True,
    cluster_time=False,
    group_debias=True,
    debiased=True,
):
    """Pre-trend sensitivity for a TWFE event study.

    Reports the joint pre-trend Wald test, a linear pre-trend extrapolation
    anchored at the reference period, and a drop-one-period sensitivity table
    that removes observations at each pre-treatment relative period in turn
    and recomputes the pre-trend test and post-period average coefficient.
    The linear extrapolation subtracts the projected pre-trend from each
    post-period event-study coefficient; it is a sensitivity display rather
    than a formal partial-identification bound.
    """
    y_arr = _as_float_1d(y, "y")
    ent = np.asarray(entity)
    tim_arr = _as_float_1d(time, "time", y_arr.shape[0])
    ev_arr = np.asarray(event_time, dtype=np.float64).reshape(-1)
    if ev_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("event_time must match y")
    if np.any(np.isinf(ev_arr)):
        raise ValueError("event_time must not contain infinite values")
    base = event_study(
        y_arr, ent, tim_arr, ev_arr, window=window, bin_ends=bin_ends,
        reference=reference, covariates=covariates, cov_type=cov_type,
        clusters=clusters, cluster_entity=cluster_entity,
        cluster_time=cluster_time, group_debias=group_debias,
        debiased=debiased,
    )
    if is_unsupported(base):
        return base
    rel_times, coefs = _post_terms_and_coefs(base)
    pre_mask = rel_times < float(reference)
    post_mask = rel_times > float(reference)
    pre_times = rel_times[pre_mask]
    pre_coefs = coefs[pre_mask]
    post_times = rel_times[post_mask]
    post_coefs = coefs[post_mask]
    if pre_times.size == 0:
        raise ValueError("event study has no pre-treatment periods for sensitivity")
    distances = pre_times - float(reference)
    denom = float(np.sum(distances ** 2))
    if denom <= 0.0:
        raise ValueError("pre-treatment relative times have zero variation")
    slope = float(np.sum(distances * pre_coefs) / denom)
    if post_times.size:
        extrapolated = slope * (post_times - float(reference))
        adjusted = post_coefs - extrapolated
        raw_average = float(np.mean(post_coefs))
        adjusted_average = float(np.mean(adjusted))
        bias_adjustment = float(np.mean(extrapolated))
    else:
        raw_average = float("nan")
        adjusted_average = float("nan")
        bias_adjustment = float("nan")
    pretrend = getattr(base, "pretrend", None)
    pretrend_stat = None if pretrend is None else float(pretrend.stat)
    pretrend_p = None if pretrend is None else float(pretrend.pvalue)

    treated_mask = np.isfinite(ev_arr)
    rel_all = np.full(y_arr.shape[0], np.nan, dtype=np.float64)
    rel_all[treated_mask] = tim_arr[treated_mask] - ev_arr[treated_mask]
    rel_compare = rel_all.copy()
    if window is not None and bin_ends:
        lo, hi = float(window[0]), float(window[1])
        finite = np.isfinite(rel_compare)
        rel_compare[finite] = np.clip(rel_compare[finite], lo, hi)
    drop_one = []
    for drop_time in pre_times.tolist():
        keep = ~(treated_mask & np.isclose(rel_compare, drop_time))
        if int(np.sum(keep)) == 0:
            continue
        try:
            reduced = event_study(
                y_arr[keep], ent[keep], tim_arr[keep], ev_arr[keep],
                window=window, bin_ends=bin_ends, reference=reference,
                covariates=None if covariates is None else np.asarray(covariates)[keep],
                cov_type=cov_type, clusters=None if clusters is None else np.asarray(clusters)[keep],
                cluster_entity=cluster_entity, cluster_time=cluster_time,
                group_debias=group_debias, debiased=debiased,
            )
            if is_unsupported(reduced):
                drop_one.append({
                    "dropped_relative_time": float(drop_time),
                    "nobs": int(np.sum(keep)),
                    "pretrend_stat": None,
                    "pretrend_pvalue": None,
                    "post_average": None,
                    "status": "unsupported",
                })
                continue
            r_rel, r_coef = _post_terms_and_coefs(reduced)
            r_post = r_coef[r_rel > float(reference)]
            r_pre = getattr(reduced, "pretrend", None)
            drop_one.append({
                "dropped_relative_time": float(drop_time),
                "nobs": int(np.sum(keep)),
                "pretrend_stat": None if r_pre is None else float(r_pre.stat),
                "pretrend_pvalue": None if r_pre is None else float(r_pre.pvalue),
                "post_average": float(np.mean(r_post)) if r_post.size else None,
                "status": "ok",
            })
        except Exception as exc:
            drop_one.append({
                "dropped_relative_time": float(drop_time),
                "nobs": int(np.sum(keep)),
                "pretrend_stat": None,
                "pretrend_pvalue": None,
                "post_average": None,
                "status": "%s: %s" % (type(exc).__name__, exc),
            })
    return DIDPretrendSensitivity(
        pretrend_stat=pretrend_stat,
        pretrend_pvalue=pretrend_p,
        pre_slope=slope,
        raw_post_average=raw_average,
        adjusted_post_average=adjusted_average,
        bias_adjustment=bias_adjustment,
        relative_times=[float(v) for v in rel_times],
        coefficients=[float(v) for v in coefs],
        drop_one=drop_one,
    )


def _did_placebo(
    y, entity, time, treatment, *, scheme, covariates=None, clusters=None,
    n_rep=199, seed=42, alternative="two-sided",
    cluster_entity=True, cluster_time=False, group_debias=True, debiased=True,
    progress=None,
):
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treatment, "treatment", y_arr.shape[0])

    def estimator(yy, tt):
        res = twfe_did(
            yy, tt, entity, time, covariates=covariates,
            cov_type="clustered", clusters=clusters,
            cluster_entity=cluster_entity, cluster_time=cluster_time,
            group_debias=group_debias, debiased=debiased,
        )
        if is_unsupported(res):
            return res
        return float(res.att)

    kwargs = {"entity": entity, "n_rep": n_rep, "seed": seed,
              "alternative": alternative, "progress": progress}
    if scheme == "pseudo_time":
        kwargs["time"] = time
    return placebo_test(y_arr, t_arr, estimator=estimator, scheme=scheme, **kwargs)


def did_placebo_time(y, entity, time, treatment, **kwargs):
    """Placebo test rotating treatment within entities over time."""
    return _did_placebo(y, entity, time, treatment, scheme="pseudo_time", **kwargs)


def did_placebo_unit(y, entity, time, treatment, **kwargs):
    """Placebo test reassigning entity treatment blocks across entities."""
    return _did_placebo(y, entity, time, treatment, scheme="pseudo_unit", **kwargs)


@dataclass
class RDDensityResult:
    n_left: int
    n_right: int
    n_total: int
    bandwidth: float
    cutoff: float
    z_statistic: float
    pvalue: float
    share_right: float
    density_ratio: float

    def as_dict(self):
        return {
            "n_left": int(self.n_left),
            "n_right": int(self.n_right),
            "n_total": int(self.n_total),
            "bandwidth": float(self.bandwidth),
            "cutoff": float(self.cutoff),
            "z_statistic": float(self.z_statistic),
            "pvalue": float(self.pvalue),
            "share_right": float(self.share_right),
            "density_ratio": float(self.density_ratio),
        }


def _binomial_exact_two_sided(k, n, prob=0.5):
    if n <= 0:
        raise ValueError("n must be positive")
    k = int(k)
    if k < 0 or k > n:
        raise ValueError("k must lie between 0 and n")
    log_p = math.log(prob)
    log_q = math.log1p(-prob)
    log_terms = []
    for i in range(n + 1):
        log_terms.append(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * log_p + (n - i) * log_q
        )
    observed_log = log_terms[k]
    inclusive = observed_log + math.log1p(1e-7)
    total = 0.0
    for log_pmf in log_terms:
        if log_pmf <= inclusive:
            total += math.exp(log_pmf)
    return float(min(1.0, total))


def rd_density_test(x, *, cutoff=0.0, bandwidth=None):
    """Local symmetry diagnostic for running-variable density at the cutoff.

    Counts observations in symmetric windows on both sides of the cutoff and
    tests equal side counts by an exact two-sided binomial test. This is a
    local density balance check, not the full Cattaneo-Jansson-Ma
    manipulation test. A small p-value flags asymmetric mass near the cutoff.
    """
    x_arr = _as_float_1d(x, "x")
    cut = float(cutoff)
    if not math.isfinite(cut):
        raise ValueError("cutoff must be finite")
    if bandwidth is None:
        std = float(np.std(x_arr))
        if std <= 0.0:
            raise ValueError("running variable has zero variance; supply bandwidth")
        h = 0.5 * 1.06 * std * (x_arr.size ** (-0.2))
    else:
        h = float(bandwidth)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("bandwidth must be positive and finite")
    left = (x_arr >= cut - h) & (x_arr < cut)
    right = (x_arr >= cut) & (x_arr <= cut + h)
    n_left = int(np.sum(left))
    n_right = int(np.sum(right))
    total = n_left + n_right
    if total == 0:
        raise ValueError("no observations lie inside the density window")
    k = n_right
    z = (float(k) - 0.5 * float(total)) / math.sqrt(0.25 * float(total))
    p = _binomial_exact_two_sided(k, total, 0.5)
    share_right = float(k) / float(total)
    ratio = float(n_right) / float(n_left) if n_left > 0 else math.inf
    return RDDensityResult(
        n_left=n_left, n_right=n_right, n_total=total, bandwidth=h,
        cutoff=cut, z_statistic=float(z), pvalue=float(p),
        share_right=share_right, density_ratio=float(ratio),
    )


@dataclass
class RDDesignRow:
    estimate: float
    std_error: float
    pvalue: float
    ci_lower: float
    ci_upper: float
    h_left: float
    h_right: float
    cutoff: float
    label: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self):
        row = {
            "estimate": float(self.estimate),
            "std_error": float(self.std_error),
            "pvalue": float(self.pvalue),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "h_left": float(self.h_left),
            "h_right": float(self.h_right),
            "cutoff": float(self.cutoff),
            "label": self.label,
        }
        row.update(self.extra)
        return row


def _rd_row(result, label, extra=None):
    return RDDesignRow(
        estimate=float(result.estimate),
        std_error=float(result.se),
        pvalue=float(result.pvalue),
        ci_lower=float(result.ci[0]),
        ci_upper=float(result.ci[1]),
        h_left=float(result.h_left),
        h_right=float(result.h_right),
        cutoff=float(result.cutoff),
        label=label,
        extra={} if extra is None else dict(extra),
    )


@dataclass
class RDDesignDiagnostics:
    rows: List[RDDesignRow]
    kind: str

    def as_dict(self):
        return {
            "kind": self.kind,
            "rows": [row.as_dict() for row in self.rows],
        }


def _rd_base_h(y, x, cutoff, p=1, q=2, kernel="triangular", vce="hc1",
               masspoints="adjust", donut=0.0):
    bw = rdbwselect(
        y, x, cutoff=cutoff, p=p, q=q, kernel=kernel,
        bwselect="mserd", vce=vce, masspoints=masspoints, donut=donut,
    )
    if is_unsupported(bw):
        return bw
    return float(bw.h_left), float(bw.h_right)


def rd_balance_test(
    covariates,
    x,
    *,
    cutoff=0.0,
    bandwidth=None,
    p=1,
    q=None,
    kernel="triangular",
    vce="hc1",
    masspoints="adjust",
    donut=0.0,
    covariate_names=None,
):
    """Continuity test for each covariate at the RD cutoff."""
    x_arr = _as_float_1d(x, "x")
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.ndim != 2 or cov.shape[0] != x_arr.shape[0]:
        raise ValueError("covariates must have one row per running-variable observation")
    if not np.all(np.isfinite(cov)):
        raise ValueError("covariates must contain finite values")
    names = ["x%d" % (j + 1) for j in range(cov.shape[1])] if covariate_names is None \
        else list(covariate_names)
    if len(names) != cov.shape[1]:
        raise ValueError("covariate_names must match covariates")
    rows = []
    if bandwidth is None:
        h_pairs = []
        for j in range(cov.shape[1]):
            pair = _rd_base_h(
                cov[:, j], x_arr, cutoff, p=p,
                q=p + 1 if q is None else q, kernel=kernel, vce=vce,
                masspoints=masspoints, donut=donut,
            )
            if is_unsupported(pair):
                h_pairs.append(pair)
            else:
                h_pairs.append(pair)
    else:
        bw = float(bandwidth)
        h_pairs = [(bw, bw)] * cov.shape[1]
    for j, name in enumerate(names):
        pair = h_pairs[j]
        if is_unsupported(pair):
            return pair
        result = rdrobust(
            cov[:, j], x_arr, cutoff=cutoff, p=p,
            q=p + 1 if q is None else q, kernel=kernel,
            h=pair, b=pair, vce=vce, masspoints=masspoints, donut=donut,
        )
        rows.append(_rd_row(result, name))
    return RDDesignDiagnostics(rows=rows, kind="balance")


def rd_placebo_test(
    y,
    x,
    placebo_cutoffs,
    *,
    cutoff=0.0,
    bandwidth=None,
    p=1,
    q=None,
    kernel="triangular",
    vce="hc1",
    masspoints="adjust",
    donut=0.0,
):
    """RD estimates at placebo cutoffs away from the true cutoff."""
    x_arr = _as_float_1d(x, "x")
    y_arr = _as_float_1d(y, "y", x_arr.shape[0])
    cuts = [float(value) for value in np.atleast_1d(placebo_cutoffs)]
    if not cuts:
        raise ValueError("placebo_cutoffs must not be empty")
    rows = []
    for place in cuts:
        if np.isclose(place, float(cutoff)):
            raise ValueError("placebo cutoff must differ from the true cutoff")
        if bandwidth is None:
            pair = _rd_base_h(
                y_arr, x_arr, place, p=p, q=p + 1 if q is None else q,
                kernel=kernel, vce=vce, masspoints=masspoints, donut=donut,
            )
            if is_unsupported(pair):
                return pair
        else:
            bw = float(bandwidth)
            pair = (bw, bw)
        result = rdrobust(
            y_arr, x_arr, cutoff=place, p=p, q=p + 1 if q is None else q,
            kernel=kernel, h=pair, b=pair, vce=vce, masspoints=masspoints,
            donut=donut,
        )
        rows.append(_rd_row(result, "placebo_%g" % place))
    return RDDesignDiagnostics(rows=rows, kind="placebo")


def rd_sensitivity(
    y,
    x,
    *,
    cutoff=0.0,
    base_bandwidth=None,
    bandwidth_multipliers=(0.5, 0.75, 1.0, 1.5, 2.0),
    donuts=(0.0,),
    p=1,
    q=None,
    kernel="triangular",
    vce="hc1",
    masspoints="adjust",
):
    """Bandwidth and donut sensitivity grid for the RD estimate."""
    x_arr = _as_float_1d(x, "x")
    y_arr = _as_float_1d(y, "y", x_arr.shape[0])
    if base_bandwidth is None:
        pair = _rd_base_h(
            y_arr, x_arr, cutoff, p=p, q=p + 1 if q is None else q,
            kernel=kernel, vce=vce, masspoints=masspoints, donut=0.0,
        )
        if is_unsupported(pair):
            return pair
    else:
        arr = np.asarray(base_bandwidth, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            pair = (float(arr[0]), float(arr[0]))
        elif arr.size == 2:
            pair = (float(arr[0]), float(arr[1]))
        else:
            raise ValueError("base_bandwidth must contain one or two values")
        if pair[0] <= 0.0 or pair[1] <= 0.0:
            raise ValueError("base_bandwidth must be positive")
    rows = []
    for multiplier in np.atleast_1d(bandwidth_multipliers):
        factor = float(multiplier)
        if factor <= 0.0:
            raise ValueError("bandwidth_multipliers must be positive")
        h_pair = (pair[0] * factor, pair[1] * factor)
        for donut in np.atleast_1d(donuts):
            value = float(donut)
            if value < 0.0:
                raise ValueError("donuts must be nonnegative")
            result = rdrobust(
                y_arr, x_arr, cutoff=cutoff, p=p, q=p + 1 if q is None else q,
                kernel=kernel, h=h_pair, b=h_pair, vce=vce,
                masspoints=masspoints, donut=value,
            )
            rows.append(_rd_row(
                result, "mult_%g_donut_%g" % (factor, value),
                extra={"multiplier": factor, "donut": value},
            ))
    return RDDesignDiagnostics(rows=rows, kind="sensitivity")


def matched_sample_data(
    result,
    y,
    treat,
    covariates=None,
    *,
    covariates_names=None,
    outcome_name="y",
    treat_name="treat",
    weight_name="psm_weight",
):
    """Extract unique matched observations with normalized ATT weights.

    Returns a mapping of column arrays plus ``row_index``. Treated matched
    units and any control used at least once are included once; controls
    matched multiple times receive proportionally larger weights.
    """
    if not isinstance(result, MatchResult):
        raise TypeError("result must be a MatchResult")
    y_arr = _as_float_1d(y, "y")
    t_arr = _as_float_1d(treat, "treat", result.n_obs)
    if covariates is None:
        cov = np.empty((result.n_obs, 0), dtype=np.float64)
        names = []
    else:
        cov = np.asarray(covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov.reshape(-1, 1)
        if cov.ndim != 2 or cov.shape[0] != result.n_obs:
            raise ValueError("covariates must have one row per observation")
        names = ["x%d" % (j + 1) for j in range(cov.shape[1])] \
            if covariates_names is None else list(covariates_names)
        if len(names) != cov.shape[1]:
            raise ValueError("covariates_names must match covariates")
    indices = result.matched_indices()
    data = {
        "row_index": indices.astype(np.int64),
        outcome_name: y_arr[indices],
        treat_name: t_arr[indices],
        weight_name: result.weights[indices],
    }
    for j, name in enumerate(names):
        data[name] = cov[indices, j]
    return data


def to_semopy_data(result, y, treat, covariates=None, **kwargs):
    """Return a pandas DataFrame suitable for semopy with matched weights."""
    import pandas as pd

    data = matched_sample_data(result, y, treat, covariates, **kwargs)
    return pd.DataFrame(data)


def to_lavaan_csv(result, y, treat, covariates, path, **kwargs):
    """Write unique matched observations to CSV for lavaan or SmartPLS."""
    data = matched_sample_data(result, y, treat, covariates, **kwargs)
    columns = list(data.keys())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        n = len(data[columns[0]])
        for i in range(n):
            writer.writerow([
                int(data[col][i]) if col == "row_index" else repr(float(data[col][i]))
                for col in columns
            ])
    return {
        "path": str(target),
        "nobs": int(len(data["row_index"])),
        "columns": columns,
        "weights_column": kwargs.get("weight_name", "psm_weight"),
    }