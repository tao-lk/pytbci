"""Heterogeneity analysis for conditional average treatment effects.

The module provides interaction tests, subgroup treatment effects, group
average treatment effect summaries and best linear predictor calibration.
Numerical routines use only NumPy and the Python standard library; the AIPW
pseudo-outcomes reuse the package estimator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ._distributions import f_sf, normal_ppf, t_ppf, t_two_sided_pvalue, two_sided_normal_pvalue
from ._result import TestStatistic
from ._unsupported import UnsupportedOperation, is_unsupported
from .matching import aipw
from .ols import ols


_COV_TYPES = ("nonrobust", "hc0", "hc1", "hc2", "hc3")


def _as_1d(values, name, n=None):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if n is not None and arr.shape[0] != n:
        raise ValueError("%s must have length %d" % (name, n))
    if arr.size == 0:
        raise ValueError("%s must not be empty" % name)
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain finite values" % name)
    return arr


def _as_2d(values, name, n=None):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("%s must be a two-dimensional array" % name)
    if n is not None and arr.shape[0] != n:
        raise ValueError("%s must have %d rows" % (name, n))
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain finite values" % name)
    return arr


def _normalize_cov_type(cov_type):
    value = str(cov_type).strip().lower().replace("-", "_")
    if value not in _COV_TYPES:
        raise ValueError(
            "unsupported cov_type %r; use nonrobust, HC0, HC1, HC2 or HC3"
            % cov_type
        )
    return value


def _label_codes(groups):
    raw = np.asarray(groups)
    if raw.ndim != 1:
        raise ValueError("groups must be a one-dimensional array")
    if raw.size == 0:
        raise ValueError("groups must not be empty")
    if raw.dtype.kind in "iuf":
        values = raw.astype(np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("groups must contain finite values")
        unique = np.unique(values)
        labels = [str(int(v)) if float(v).is_integer() else str(v) for v in unique]
        codes = np.searchsorted(unique, values)
    else:
        text = np.asarray([str(value) for value in raw], dtype=object)
        if any(value.strip() == "" for value in text):
            raise ValueError("group labels must not be empty")
        unique_text = sorted(set(text.tolist()))
        labels = [str(value) for value in unique_text]
        lookup = {label: index for index, label in enumerate(labels)}
        codes = np.asarray([lookup[value] for value in text], dtype=np.int64)
    return codes, labels


def _critical_value(use_t, df):
    if use_t and df > 0:
        return float(t_ppf(0.975, df))
    return float(normal_ppf(0.975))


def _row_from_model(model, index, lower=None, upper=None):
    se = float(model.std_errors[index])
    estimate = float(model.params[index])
    stat = float(model.tstats[index])
    if lower is None or upper is None:
        ci = model.conf_int()
        lower = float(ci[index, 0])
        upper = float(ci[index, 1])
    return {
        "estimate": estimate,
        "std_error": se,
        "t_stat": stat,
        "p_value": float(model.pvalues[index]),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
    }


@dataclass
class InteractionTestResult:
    """Result of a treatment-by-moderator interaction model."""

    joint: TestStatistic
    terms: List[Dict[str, Any]]
    interaction_terms: List[str]
    base_term: str
    nobs: int
    cov_type: str
    model: Any
    moderator_names: List[str] = field(default_factory=list)

    def as_dict(self):
        return {
            "joint_stat": float(self.joint.stat),
            "joint_df": int(self.joint.df),
            "joint_df_denom": self.joint.df_denom,
            "joint_pvalue": float(self.joint.pvalue),
            "base_estimate": float(self.model.params[self.model.names.index(self.base_term)]),
            "terms": [dict(term) for term in self.terms],
            "interaction_terms": list(self.interaction_terms),
            "nobs": int(self.nobs),
            "cov_type": self.cov_type,
        }


def interaction_test(
    y,
    treat,
    moderators,
    covariates=None,
    *,
    cov_type="HC1",
    use_t=True,
    moderator_names=None,
    covariate_names=None,
):
    """Test treatment effect heterogeneity through interaction terms.

    The model regresses ``y`` on an intercept, ``treat``, moderator main
    effects, optional covariates, and ``treat`` by moderator products. The
    joint test uses all interaction coefficients; each ``terms`` entry reports
    the conditional effect slope of one moderator on the treatment effect.
    """
    y_arr = _as_1d(y, "y")
    n = y_arr.shape[0]
    t_arr = _as_1d(treat, "treat", n)
    m_arr = _as_2d(moderators, "moderators", n)
    p = m_arr.shape[1]
    if moderator_names is None:
        m_names = ["m%d" % (j + 1) for j in range(p)]
    else:
        m_names = [str(name) for name in moderator_names]
        if len(m_names) != p:
            raise ValueError("moderator_names must have one entry per moderator")
    if len(set(m_names)) != len(m_names):
        raise ValueError("moderator_names must be unique")
    if any(name in ("const", "treat") or name.startswith("treat_x_") for name in m_names):
        raise ValueError("moderator_names must not use reserved coefficient names")
    cov_name = _normalize_cov_type(cov_type)
    if covariates is None:
        c_arr = np.empty((n, 0), dtype=np.float64)
        c_names = []
    else:
        c_arr = _as_2d(covariates, "covariates", n)
        q = c_arr.shape[1]
        if covariate_names is None:
            c_names = ["z%d" % (j + 1) for j in range(q)]
        else:
            c_names = [str(name) for name in covariate_names]
            if len(c_names) != q:
                raise ValueError("covariate_names must have one entry per covariate")
        if len(set(c_names)) != len(c_names):
            raise ValueError("covariate_names must be unique")
        if any(name in ("const", "treat") or name.startswith("treat_x_") for name in c_names):
            raise ValueError("covariate_names must not use reserved coefficient names")
        if set(c_names) & set(m_names):
            raise ValueError("moderator_names and covariate_names must not overlap")
    interaction_names = ["treat_x_%s" % name for name in m_names]
    names = ["const", "treat"] + m_names + c_names + interaction_names
    design = np.column_stack(
        [np.ones(n, dtype=np.float64), t_arr, m_arr]
        + ([c_arr] if c_arr.shape[1] else [])
        + [t_arr.reshape(-1, 1) * m_arr]
    )
    model = ols(
        y_arr, design, cov_type=cov_name, add_constant=False,
        columns=names, use_t=bool(use_t),
    )
    ci = model.conf_int()
    interaction_indices = [model.names.index(name) for name in interaction_names]
    joint = model.wald_test(interaction_names)
    terms = []
    for name, index in zip(m_names, interaction_indices):
        row = _row_from_model(model, index, lower=ci[index, 0], upper=ci[index, 1])
        row["moderator"] = name
        row["coefficient"] = "treat_x_%s" % name
        terms.append(row)
    return InteractionTestResult(
        joint=joint,
        terms=terms,
        interaction_terms=interaction_names,
        base_term="treat",
        nobs=int(model.nobs),
        cov_type=cov_name,
        model=model,
        moderator_names=m_names,
    )


@dataclass
class SubgroupResult:
    """Subgroup treatment effects and a joint homogeneity test."""

    rows: List[Dict[str, Any]]
    homogeneity: Optional[TestStatistic]
    nobs: int
    cov_type: str
    model: Any
    groups: List[str] = field(default_factory=list)

    def as_dict(self):
        return {
            "rows": [dict(row) for row in self.rows],
            "homogeneity_stat": None if self.homogeneity is None else float(self.homogeneity.stat),
            "homogeneity_df": None if self.homogeneity is None else int(self.homogeneity.df),
            "homogeneity_df_denom": None if self.homogeneity is None else self.homogeneity.df_denom,
            "homogeneity_pvalue": None if self.homogeneity is None else float(self.homogeneity.pvalue),
            "nobs": int(self.nobs),
            "cov_type": self.cov_type,
        }


def subgroup_effects(
    y,
    treat,
    groups,
    covariates=None,
    *,
    cov_type="HC1",
    use_t=True,
):
    """Estimate treatment effects within groups and test homogeneity.

    The binary treatment must vary inside every group. The fitted model is a
    fully group-interacted regression whose treatment coefficients coincide
    with separate subgroup regressions; the homogeneity Wald test compares
    treatment coefficients across groups under the same covariance estimator.
    """
    y_arr = _as_1d(y, "y")
    n = y_arr.shape[0]
    t_arr = _as_1d(treat, "treat", n)
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("treat must be binary 0/1 for subgroup_effects")
    codes, labels = _label_codes(groups)
    if codes.shape[0] != n:
        raise ValueError("groups must have length %d" % n)
    cov_name = _normalize_cov_type(cov_type)
    if covariates is None:
        c_arr = np.empty((n, 0), dtype=np.float64)
    else:
        c_arr = _as_2d(covariates, "covariates", n)
    p = c_arr.shape[1]
    k = len(labels)
    blocks = []
    names = []
    treat_indices = []
    for g, label in enumerate(labels):
        mask = (codes == g).astype(np.float64)
        n_g = int(np.sum(mask))
        treated = int(np.sum((codes == g) & (t_arr == 1.0)))
        control = int(np.sum((codes == g) & (t_arr == 0.0)))
        if treated < 1 or control < 1:
            raise ValueError("group %r must contain both treated and control observations" % label)
        if n_g <= p + 2:
            raise ValueError("group %r has too few observations for the requested model" % label)
        blocks.append(mask.reshape(-1, 1))
        treat_col = mask * t_arr
        blocks.append(treat_col.reshape(-1, 1))
        names.append("group[%s]" % label)
        names.append("treat[%s]" % label)
        treat_indices.append(len(names) - 1)
        for j in range(p):
            blocks.append((mask * c_arr[:, j]).reshape(-1, 1))
            names.append("cov%d[%s]" % (j + 1, label))
    design = np.column_stack(blocks)
    model = ols(
        y_arr, design, cov_type=cov_name, add_constant=False,
        columns=names, use_t=bool(use_t),
    )
    ci = model.conf_int()
    rows = []
    for g, label in enumerate(labels):
        index = treat_indices[g]
        row = _row_from_model(model, index, lower=ci[index, 0], upper=ci[index, 1])
        mask = codes == g
        row.update({
            "group": label,
            "nobs": int(np.sum(mask)),
            "n_treated": int(np.sum(mask & (t_arr == 1.0))),
            "n_control": int(np.sum(mask & (t_arr == 0.0))),
        })
        rows.append(row)
    if k >= 2:
        contrast = np.zeros((k - 1, len(names)), dtype=np.float64)
        for g in range(1, k):
            contrast[g - 1, treat_indices[g]] = 1.0
            contrast[g - 1, treat_indices[0]] = -1.0
        homogeneity = model.wald_test(contrast, name="Subgroup homogeneity", use_f=bool(use_t))
    else:
        homogeneity = None
    return SubgroupResult(
        rows=rows,
        homogeneity=homogeneity,
        nobs=int(model.nobs),
        cov_type=cov_name,
        model=model,
        groups=labels,
    )


@dataclass
class CATESummary:
    """Distribution summary of predicted conditional treatment effects."""

    overall: Dict[str, float]
    groups: List[Dict[str, Any]]
    nobs: int

    def as_dict(self):
        return {
            "overall": dict(self.overall),
            "groups": [dict(row) for row in self.groups],
            "nobs": int(self.nobs),
        }


def _effect_stats(values, label=None):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    q = np.quantile(arr, [0.05, 0.25, 0.5, 0.75, 0.95])
    stats = {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else float("nan"),
        "min": float(np.min(arr)),
        "q05": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "q95": float(q[4]),
        "max": float(np.max(arr)),
        "share_positive": float(np.mean(arr > 0.0)),
        "nobs": int(arr.size),
    }
    if label is not None:
        stats["group"] = label
    return stats


def cate_summary(effects, groups=None):
    """Summarize a vector of predicted CATE values overall and by group."""
    arr = _as_1d(effects, "effects")
    overall = _effect_stats(arr)
    rows = []
    if groups is not None:
        codes, labels = _label_codes(groups)
        if codes.shape[0] != arr.shape[0]:
            raise ValueError("groups must have length %d" % arr.shape[0])
        for g, label in enumerate(labels):
            rows.append(_effect_stats(arr[codes == g], label=label))
    return CATESummary(overall=overall, groups=rows, nobs=int(arr.shape[0]))


def _resolve_scores(
    y,
    treat,
    effects,
    covariates,
    scores,
    cross_fit,
    n_folds,
    seed,
    trim,
    outcome_model,
    ps_model,
):
    arr = _as_1d(effects, "effects")
    n = arr.shape[0]
    if scores is not None:
        score_arr = _as_1d(scores, "scores", n)
        return arr, score_arr, "provided"
    if y is None or treat is None or covariates is None:
        raise ValueError("provide scores or y, treat and covariates")
    score_result = aipw(
        y,
        treat,
        covariates,
        estimand="ATE",
        cross_fit=bool(cross_fit),
        n_folds=int(n_folds),
        seed=seed,
        trim=trim,
        outcome_model=outcome_model,
        ps_model=ps_model,
    )
    if is_unsupported(score_result):
        return arr, score_result, "aipw"
    if np.asarray(score_result.psi).shape[0] != n:
        raise ValueError("scores and effects must have the same length")
    return arr, np.asarray(score_result.psi, dtype=np.float64).reshape(-1), "aipw"


@dataclass
class GATESResult:
    """Group average treatment effect summary from sorted CATE predictions."""

    rows: List[Dict[str, Any]]
    homogeneity: TestStatistic
    overall_ate: float
    overall_se: float
    nobs: int
    n_groups: int
    score_source: str

    def as_dict(self):
        return {
            "rows": [dict(row) for row in self.rows],
            "homogeneity_stat": float(self.homogeneity.stat),
            "homogeneity_df": int(self.homogeneity.df),
            "homogeneity_df_denom": self.homogeneity.df_denom,
            "homogeneity_pvalue": float(self.homogeneity.pvalue),
            "overall_ate": float(self.overall_ate),
            "overall_se": float(self.overall_se),
            "nobs": int(self.nobs),
            "n_groups": int(self.n_groups),
            "score_source": self.score_source,
        }


def gates(
    y,
    treat,
    effects,
    *,
    covariates=None,
    scores=None,
    n_groups=4,
    cross_fit=True,
    n_folds=5,
    seed=42,
    trim=0.01,
    outcome_model="linear",
    ps_model="logit",
    use_t=True,
):
    """Compute GATES from sorted CATE predictions and AIPW pseudo-outcomes.

    Observations are sorted by ``effects`` and split into near equal groups.
    Group estimates are sample means of the pseudo-outcomes; group standard
    errors use the sample standard deviation within each group. The joint
    homogeneity test is the classical one-way ANOVA F test across groups.
    """
    if scores is None and covariates is None:
        raise ValueError("provide scores or covariates for AIPW pseudo-outcomes")
    effects_arr, score_arr, source = _resolve_scores(
        y, treat, effects, covariates, scores, cross_fit, n_folds, seed, trim,
        outcome_model, ps_model,
    )
    if isinstance(score_arr, UnsupportedOperation):
        return score_arr
    k = int(n_groups)
    if k < 2:
        raise ValueError("n_groups must be at least 2")
    n = effects_arr.shape[0]
    if score_arr.shape[0] != n:
        raise ValueError("scores and effects must have the same length")
    if n < 2 * k:
        raise ValueError("at least two observations are required per group")
    order = np.argsort(effects_arr, kind="mergesort")
    chunks = np.array_split(order, k)
    rows = []
    group_means = []
    group_sizes = []
    within_ss = 0.0
    grand_mean = float(np.mean(score_arr))
    overall_se = float(np.std(score_arr, ddof=1) / np.sqrt(float(n)))
    for index, chunk in enumerate(chunks):
        values = score_arr[chunk]
        n_g = int(values.shape[0])
        mean_g = float(np.mean(values))
        var_g = float(np.var(values, ddof=1))
        se_g = float(np.sqrt(var_g / float(n_g)))
        critical = _critical_value(use_t, n_g - 1)
        t_stat = float("nan")
        p_value = float("nan")
        if se_g > 0.0:
            t_stat = mean_g / se_g
            if use_t:
                p_value = float(t_two_sided_pvalue(abs(t_stat), n_g - 1))
            else:
                p_value = float(two_sided_normal_pvalue(t_stat))
        rows.append({
            "group": index + 1,
            "nobs": n_g,
            "effect_mean": float(np.mean(effects_arr[chunk])),
            "effect_min": float(np.min(effects_arr[chunk])),
            "effect_max": float(np.max(effects_arr[chunk])),
            "estimate": mean_g,
            "std_error": se_g,
            "t_stat": float(t_stat),
            "p_value": float(p_value),
            "ci_lower": float(mean_g - critical * se_g),
            "ci_upper": float(mean_g + critical * se_g),
        })
        group_means.append(mean_g)
        group_sizes.append(n_g)
        within_ss += float(np.sum((values - mean_g) ** 2))
    df_between = k - 1
    df_within = n - k
    between_ss = float(sum(
        group_sizes[g] * (group_means[g] - grand_mean) ** 2 for g in range(k)
    ))
    ms_between = between_ss / float(df_between)
    ms_within = within_ss / float(df_within)
    if ms_within > 0.0:
        f_stat = ms_between / ms_within
        f_pvalue = float(f_sf(f_stat, df_between, df_within))
    elif ms_between > 0.0:
        f_stat = float("inf")
        f_pvalue = 0.0
    else:
        f_stat = 0.0
        f_pvalue = 1.0
    homogeneity = TestStatistic(
        f_stat,
        df_between,
        df_denom=df_within,
        pvalue=f_pvalue,
        name="GATES homogeneity",
        null="group means equal",
        dist="F",
    )
    return GATESResult(
        rows=rows,
        homogeneity=homogeneity,
        overall_ate=grand_mean,
        overall_se=overall_se,
        nobs=int(n),
        n_groups=k,
        score_source=source,
    )


@dataclass
class BLPResult:
    """Best linear predictor calibration of CATE predictions."""

    intercept: float
    slope: float
    intercept_se: float
    slope_se: float
    intercept_t: float
    slope_t: float
    intercept_pvalue: float
    slope_pvalue: float
    intercept_ci_lower: float
    intercept_ci_upper: float
    slope_ci_lower: float
    slope_ci_upper: float
    nobs: int
    cov_type: str
    model: Any
    slope_zero_test: TestStatistic
    slope_one_test: TestStatistic
    score_source: str

    def as_dict(self):
        return {
            "intercept": float(self.intercept),
            "slope": float(self.slope),
            "intercept_se": float(self.intercept_se),
            "slope_se": float(self.slope_se),
            "intercept_t": float(self.intercept_t),
            "slope_t": float(self.slope_t),
            "intercept_pvalue": float(self.intercept_pvalue),
            "slope_pvalue": float(self.slope_pvalue),
            "intercept_ci_lower": float(self.intercept_ci_lower),
            "intercept_ci_upper": float(self.intercept_ci_upper),
            "slope_ci_lower": float(self.slope_ci_lower),
            "slope_ci_upper": float(self.slope_ci_upper),
            "nobs": int(self.nobs),
            "cov_type": self.cov_type,
            "slope_zero_stat": float(self.slope_zero_test.stat),
            "slope_zero_pvalue": float(self.slope_zero_test.pvalue),
            "slope_one_stat": float(self.slope_one_test.stat),
            "slope_one_pvalue": float(self.slope_one_test.pvalue),
            "score_source": self.score_source,
        }


def blp(
    y,
    treat,
    effects,
    *,
    covariates=None,
    scores=None,
    cross_fit=True,
    n_folds=5,
    seed=42,
    trim=0.01,
    outcome_model="linear",
    ps_model="logit",
    cov_type="HC1",
    use_t=True,
):
    """Best linear predictor of CATE from AIPW pseudo-outcomes.

    Regresses pseudo-outcomes on an intercept and centered CATE predictions.
    The slope is a calibration slope; the slope zero test detects linear
    heterogeneity and the slope one test checks calibration.
    """
    if scores is None and covariates is None:
        raise ValueError("provide scores or covariates for AIPW pseudo-outcomes")
    effects_arr, score_arr, source = _resolve_scores(
        y, treat, effects, covariates, scores, cross_fit, n_folds, seed, trim,
        outcome_model, ps_model,
    )
    if isinstance(score_arr, UnsupportedOperation):
        return score_arr
    n = effects_arr.shape[0]
    if score_arr.shape[0] != n:
        raise ValueError("scores and effects must have the same length")
    if n < 3:
        raise ValueError("at least three observations are required")
    centered = effects_arr - float(np.mean(effects_arr))
    if not np.any(centered != 0.0):
        raise ValueError("effects must vary to identify the calibration slope")
    cov_name = _normalize_cov_type(cov_type)
    design = np.column_stack([np.ones(n, dtype=np.float64), centered])
    model = ols(
        score_arr,
        design,
        cov_type=cov_name,
        add_constant=False,
        use_t=bool(use_t),
    )
    ci = model.conf_int()
    df = int(model.df_inference)
    intercept = float(model.params[0])
    slope = float(model.params[1])
    intercept_se = float(model.std_errors[0])
    slope_se = float(model.std_errors[1])
    intercept_t = float(model.tstats[0])
    slope_t = float(model.tstats[1])
    if use_t:
        slope_zero_test = TestStatistic(
            slope_t, df, dist="t", name="BLP slope = 0", null="slope = 0"
        )
        slope_one_test = TestStatistic(
            (slope - 1.0) / slope_se if slope_se > 0.0 else float("nan"),
            df, dist="t", name="BLP slope = 1", null="slope = 1"
        )
    else:
        slope_zero_test = TestStatistic(
            slope_t, 1, dist="normal", name="BLP slope = 0", null="slope = 0"
        )
        slope_one_test = TestStatistic(
            (slope - 1.0) / slope_se if slope_se > 0.0 else float("nan"),
            1, dist="normal", name="BLP slope = 1", null="slope = 1"
        )
    return BLPResult(
        intercept=intercept,
        slope=slope,
        intercept_se=intercept_se,
        slope_se=slope_se,
        intercept_t=intercept_t,
        slope_t=slope_t,
        intercept_pvalue=float(model.pvalues[0]),
        slope_pvalue=float(model.pvalues[1]),
        intercept_ci_lower=float(ci[0, 0]),
        intercept_ci_upper=float(ci[0, 1]),
        slope_ci_lower=float(ci[1, 0]),
        slope_ci_upper=float(ci[1, 1]),
        nobs=int(model.nobs),
        cov_type=cov_name,
        model=model,
        slope_zero_test=slope_zero_test,
        slope_one_test=slope_one_test,
        score_source=source,
    )