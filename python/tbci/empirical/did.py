"""Two-way fixed-effects difference-in-differences and event-study designs.

The estimators are direct applications of the native PanelOLS implementation,
so coefficients, covariance and finite-sample adjustments inherit its
linearmodels-compatible semantics. Outcome and covariates are row aligned;
entity and time identify panel units and periods.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d, names_for
from .panel import PanelOLS, PanelResult
from ._result import TestStatistic


def _covariates_matrix(covariates, nobs, names=None):
    if covariates is None:
        return None, []
    arr = as_float_2d(covariates, "covariates")
    if arr.shape[0] != nobs:
        raise ValueError("covariates must have one row per observation")
    if names is None:
        names = names_for(covariates, arr.shape[1], "cov")
    else:
        names = [str(name) for name in names]
        if len(names) != arr.shape[1]:
            raise ValueError("covariate names must match covariates columns")
    return arr, names


def _fit_panel_did(y, exog, names, entity, time, *, cov_type, clusters,
                   cluster_entity, cluster_time, group_debias, debiased):
    model = PanelOLS(
        y, exog, entity, time,
        entity_effects=True, time_effects=True,
        columns=names,
    )
    kwargs = dict(
        cov_type=cov_type,
        debiased=bool(debiased),
        group_debias=bool(group_debias),
    )
    if str(cov_type).strip().lower().replace("-", "_") in (
        "clustered", "cluster", "one_way", "oneway",
    ):
        kwargs.update(
            clusters=clusters,
            cluster_entity=bool(cluster_entity),
            cluster_time=bool(cluster_time),
        )
    return model.fit(**kwargs)


def _attach_att(result, term="treat"):
    if term not in result.names:
        raise ValueError("term %r is absent from the fitted model" % term)
    index = result.names.index(term)
    result.att = float(result.params[index])
    result.att_se = float(result.std_errors[index])
    result.att_t = float(result.tstats[index])
    result.att_pvalue = float(result.pvalues[index])
    result.att_conf_int = (result.conf_int(0.95)[index]).copy()
    result.att_term = term
    return result


def twfe_did(y, treatment, entity, time, *, covariates=None,
             covariate_names=None, cov_type="clustered", clusters=None,
             cluster_entity=True, cluster_time=False, group_debias=True,
             debiased=True):
    """Estimate a two-way fixed-effects DiD coefficient.

    ``treatment`` is the unit-by-period interaction D_it. The fitted model is
    ``y_it = alpha_i + gamma_t + tau * D_it + beta' X_it + e_it``. With the
    default clustered covariance the entity effect is nested in the default
    cluster variable, so it is not counted as an extra degree of freedom,
    matching linearmodels' automatic adjustment.
    """
    y_arr = as_float_1d(y, "y")
    treat = as_float_1d(treatment, "treatment")
    if y_arr.shape[0] != treat.shape[0]:
        raise ValueError("y and treatment must have the same length")
    cov, cov_names = _covariates_matrix(covariates, y_arr.shape[0], covariate_names)
    if cov is None:
        exog = treat.reshape(-1, 1)
        names = ["treat"]
    else:
        exog = np.column_stack([treat, cov])
        names = ["treat"] + cov_names
    result = _fit_panel_did(
        y_arr, exog, names, entity, time,
        cov_type=cov_type, clusters=clusters,
        cluster_entity=cluster_entity, cluster_time=cluster_time,
        group_debias=group_debias, debiased=debiased,
    )
    _attach_att(result, "treat")
    result.metadata["design"] = "twfe_did"
    return result


def _relative_time_label(value, prefix="rel"):
    value = int(round(float(value)))
    if value < 0:
        return "%s_m%d" % (prefix, abs(value))
    return "%s_%d" % (prefix, value)


def pretrend_test(result, terms=None, *, use_f=True):
    """Joint Wald test that the selected event-study coefficients are zero."""
    if terms is None:
        terms = [
            name for name in result.names
            if name.startswith("rel_m")
        ]
    terms = list(terms)
    if not terms:
        raise ValueError("no pre-period terms were supplied or detected")
    k = result.params.shape[0]
    matrix = np.zeros((len(terms), k), dtype=np.float64)
    for row, term in enumerate(terms):
        if term not in result.names:
            raise KeyError("unknown event-study term %r" % term)
        matrix[row, result.names.index(term)] = 1.0
    return result.wald_test(matrix, value=0.0, name="Pre-trend test", use_f=bool(use_f))


def event_study(y, entity, time, event_time, *, window=None, bin_ends=True,
                reference=-1, covariates=None, covariate_names=None,
                cov_type="clustered", clusters=None, cluster_entity=True,
                cluster_time=False, group_debias=True, debiased=True):
    """Estimate a TWFE event-study regression with binned relative periods.

    ``event_time`` gives the first treated period for each row and is NaN for
    never-treated rows, which serve as controls. ``window=(lo, hi)`` bounds the
    included relative periods; endpoints are binned when ``bin_ends=True``.
    The reference period is omitted and defaults to -1.
    """
    y_arr = as_float_1d(y, "y")
    ent = np.asarray(entity)
    tim_arr = as_float_1d(time, "time")
    ev_arr = as_float_1d(event_time, "event_time")
    nobs = y_arr.shape[0]
    if not (ent.shape[0] == tim_arr.shape[0] == ev_arr.shape[0] == nobs):
        raise ValueError("y, entity, time and event_time must have the same length")
    treated_mask = np.isfinite(ev_arr)
    rel_all = np.full(nobs, np.nan, dtype=np.float64)
    rel_all[treated_mask] = tim_arr[treated_mask] - ev_arr[treated_mask]
    if window is None:
        if not np.any(treated_mask):
            raise ValueError("event_time contains no treated observations")
        lo = float(np.min(rel_all[treated_mask]))
        hi = float(np.max(rel_all[treated_mask]))
    else:
        lo, hi = [float(value) for value in window]
        if lo > hi:
            raise ValueError("window lower bound must not exceed upper bound")
    if reference is None:
        reference = None
    else:
        reference = int(reference)
        if reference < lo or reference > hi:
            raise ValueError("reference period must lie inside the window")
    keep = np.ones(nobs, dtype=bool)
    if not bin_ends:
        outside = treated_mask & ((rel_all < lo) | (rel_all > hi))
        keep &= ~outside
    if not np.any(keep):
        raise ValueError("no observations remain in the event window")
    y_arr = y_arr[keep]
    ent = ent[keep]
    tim_arr = tim_arr[keep]
    ev_arr = ev_arr[keep]
    treated_mask = treated_mask[keep]
    rel = rel_all[keep]
    if bin_ends:
        rel_bin = rel.copy()
        rel_bin[treated_mask] = np.clip(rel[treated_mask], lo, hi)
    else:
        rel_bin = rel
    treated_rel = rel_bin[treated_mask]
    if treated_rel.size == 0:
        raise ValueError("no treated observations remain after window filtering")
    unique_rel = np.unique(treated_rel)
    if reference is not None and not np.any(np.isclose(unique_rel, reference)):
        raise ValueError(
            "reference period %d has no observations in the chosen window" % reference
        )
    terms_times = [value for value in unique_rel if reference is None or not np.isclose(value, reference)]
    if not terms_times:
        raise ValueError("no event-time dummies remain after omitting the reference")
    dummies = np.zeros((y_arr.shape[0], len(terms_times)), dtype=np.float64)
    for j, value in enumerate(terms_times):
        mask = treated_mask & np.isclose(rel_bin, value)
        dummies[mask, j] = 1.0
    term_names = [_relative_time_label(value) for value in terms_times]
    cov, cov_names = _covariates_matrix(covariates, nobs, covariate_names)
    if cov is not None:
        cov = cov[keep]
        exog = np.column_stack([dummies, cov])
        names = term_names + cov_names
    else:
        exog = dummies
        names = term_names
    result = _fit_panel_did(
        y_arr, exog, names, ent, tim_arr,
        cov_type=cov_type, clusters=clusters,
        cluster_entity=cluster_entity, cluster_time=cluster_time,
        group_debias=group_debias, debiased=debiased,
    )
    pre_terms = [
        name for value, name in zip(terms_times, term_names)
        if reference is not None and value < reference
    ]
    pre_test = pretrend_test(result, pre_terms) if pre_terms else None
    event = {
        "window": (lo, hi),
        "bin_ends": bool(bin_ends),
        "reference": reference,
        "relative_times": [float(value) for value in terms_times],
        "terms": list(term_names),
        "pre_terms": pre_terms,
        "pretrend": pre_test,
        "dropped": int(nobs - y_arr.shape[0]),
    }
    result.event_study = event
    result.pretrend = pre_test
    result.metadata["design"] = "event_study"
    result.metadata["event_study"] = event
    return result