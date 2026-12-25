"""Design, balance and overlap diagnostics for empirical estimators.

All routines operate on NumPy arrays and report the thresholds they use so a
caller can audit a claim rather than rely on an undocumented cutoff.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .did import pretrend_test
from .matching import standardized_mean_differences

_SMD_THRESHOLD = 0.1
_VIF_THRESHOLD = 10.0
_CONDITION_THRESHOLD = 30.0
_OVERLAP_EXTREME = 0.01


def _as_design(exog: Any, columns: Optional[Sequence[str]], add_constant: bool) -> tuple:
    x = np.asarray(exog, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] == 0:
        raise ValueError("exog must be a two-dimensional array with at least two rows")
    if not np.all(np.isfinite(x)):
        raise ValueError("exog must contain only finite values")
    labels = [f"x{j + 1}" for j in range(x.shape[1])] if columns is None else list(columns)
    if len(labels) != x.shape[1]:
        raise ValueError("columns must match the number of exog columns")
    if add_constant:
        if not np.any(np.all(np.isclose(x, x[0], rtol=0.0, atol=0.0), axis=0)):
            x = np.column_stack([np.ones(x.shape[0]), x])
            labels = ["const"] + labels
    return x, labels


def vif(
    exog: Any,
    columns: Optional[Sequence[str]] = None,
    *,
    add_constant: bool = True,
) -> Dict[str, float]:
    """Variance inflation factors for each regressor.

    A VIF above 10 is conventionally treated as severe collinearity. A column
    that is an exact linear combination of the others has infinite VIF.
    """
    x, labels = _as_design(exog, columns, add_constant)
    names = []
    values = []
    constant_like = []
    for j in range(x.shape[1]):
        col = x[:, j]
        constant_like.append(bool(np.ptp(col) == 0.0))
    for j in range(x.shape[1]):
        if constant_like[j]:
            continue
        others = [k for k in range(x.shape[1]) if k != j and not constant_like[k]]
        y = x[:, j]
        if not others:
            names.append(labels[j])
            values.append(1.0)
            continue
        design = np.column_stack([np.ones(x.shape[0])] + [x[:, k] for k in others])
        coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ coef
        sse = float(resid @ resid)
        sst = float(np.sum((y - y.mean()) ** 2))
        if sst <= 0.0:
            names.append(labels[j])
            values.append(1.0)
            continue
        r2 = 1.0 - sse / sst
        if r2 >= 1.0 - 1e-12:
            names.append(labels[j])
            values.append(float("inf"))
        else:
            names.append(labels[j])
            values.append(float(1.0 / (1.0 - r2)))
    return dict(zip(names, values))


def condition_number(
    exog: Any,
    columns: Optional[Sequence[str]] = None,
    *,
    add_constant: bool = True,
    scaled: bool = True,
) -> float:
    """Condition number of the design matrix.

    With ``scaled=True`` each non-constant column is divided by its Euclidean
    norm before the singular value ratio is taken, so coefficients recorded
    in different units do not inflate the number. Values above 30 suggest
    potential collinearity and values above 1000 severe collinearity.
    """
    x, _ = _as_design(exog, columns, add_constant)
    x = np.asarray(x, dtype=np.float64)
    if scaled:
        norms = np.linalg.norm(x, axis=0)
        norms[norms == 0.0] = 1.0
        x = x / norms
    singular = np.linalg.svd(x, compute_uv=False)
    if singular.size == 0 or singular[-1] <= 0.0:
        return float("inf")
    return float(singular[0] / singular[-1])


class DesignDiagnostics(object):
    """Numerical design summary with thresholds recorded."""

    def __init__(
        self,
        *,
        n_obs: int,
        n_columns: int,
        rank: int,
        condition: float,
        vif_values: Dict[str, float],
        threshold_condition: float,
        threshold_vif: float,
    ) -> None:
        self.n_obs = int(n_obs)
        self.n_columns = int(n_columns)
        self.rank = int(rank)
        self.condition_number = float(condition)
        self.vif = dict(vif_values)
        self.threshold_condition = float(threshold_condition)
        self.threshold_vif = float(threshold_vif)

    @property
    def full_rank(self) -> bool:
        return self.rank == self.n_columns

    @property
    def collinear_columns(self) -> List[str]:
        return [name for name, value in self.vif.items() if math.isinf(value)]

    @property
    def high_vif_columns(self) -> List[str]:
        return [
            name for name, value in self.vif.items()
            if math.isinf(value) or value > self.threshold_vif
        ]

    @property
    def flags(self) -> List[str]:
        out = []
        if not self.full_rank:
            out.append("rank_deficient")
        if self.condition_number > self.threshold_condition:
            out.append("high_condition_number")
        if self.high_vif_columns:
            out.append("high_vif")
        return out

    def summary(self) -> str:
        lines = [
            "Design diagnostics",
            f"  n={self.n_obs}  columns={self.n_columns}  rank={self.rank}  "
            f"condition={self.condition_number:.4g} (threshold {self.threshold_condition:g})",
            "  VIF (threshold "
            f"{self.threshold_vif:g}): "
            + ", ".join(f"{name}={value:.4g}" for name, value in self.vif.items()),
        ]
        if self.flags:
            lines.append("  flags: " + ", ".join(self.flags))
        return "\n".join(lines)

    __repr__ = lambda self: self.summary()


def design_diagnostics(
    exog: Any,
    columns: Optional[Sequence[str]] = None,
    *,
    add_constant: bool = True,
    vif_threshold: float = _VIF_THRESHOLD,
    condition_threshold: float = _CONDITION_THRESHOLD,
) -> DesignDiagnostics:
    """Summarize rank, collinearity and conditioning of a design matrix."""
    x, labels = _as_design(exog, columns, add_constant)
    rank = int(np.linalg.matrix_rank(x))
    return DesignDiagnostics(
        n_obs=x.shape[0],
        n_columns=x.shape[1],
        rank=rank,
        condition=condition_number(x, labels, add_constant=False, scaled=True),
        vif_values=vif(x, labels, add_constant=False),
        threshold_condition=condition_threshold,
        threshold_vif=vif_threshold,
    )


def balance_table(
    covariates: Any,
    treat: Any,
    *,
    weights: Optional[Any] = None,
    columns: Optional[Sequence[str]] = None,
    threshold: float = _SMD_THRESHOLD,
) -> Dict[str, Dict[str, float]]:
    """Per-covariate means and standardized differences by treatment arm.

    The standardized difference threshold defaults to 0.1 in absolute value.
    It is a screening flag rather than a formal balance test.
    """
    smd = standardized_mean_differences(covariates, treat, weights=weights, columns=columns)
    x = np.asarray(covariates, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    labels = [f"x{j + 1}" for j in range(x.shape[1])] if columns is None else list(columns)
    if len(labels) != x.shape[1]:
        raise ValueError("columns must match the number of covariates")
    t = np.asarray(treat, dtype=np.float64)
    if t.ndim != 1 or t.shape[0] != x.shape[0]:
        raise ValueError("treat must be one-dimensional and match covariates")
    if not np.all((t == 0.0) | (t == 1.0)):
        raise ValueError("treat must be binary 0/1")
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and (w.ndim != 1 or w.shape[0] != x.shape[0]):
        raise ValueError("weights must be one-dimensional and match covariates")
    out = {}
    for j, name in enumerate(labels):
        value = float(smd[j])
        col = x[:, j]
        if w is None:
            mean_t = float(col[t == 1.0].mean())
            mean_c = float(col[t == 0.0].mean())
        else:
            wt = w[t == 1.0]
            wc = w[t == 0.0]
            mean_t = float(np.sum(wt * col[t == 1.0]) / np.sum(wt))
            mean_c = float(np.sum(wc * col[t == 0.0]) / np.sum(wc))
        out[name] = {
            "mean_treated": mean_t,
            "mean_control": mean_c,
            "smd": value,
            "imbalanced": float(abs(value) > threshold),
        }
    return out


class OverlapResult(object):
    """Propensity-score overlap diagnostics with the evidence behind flags."""

    def __init__(
        self,
        *,
        n_obs: int,
        n_treated: int,
        n_control: int,
        treated_min: float,
        treated_max: float,
        control_min: float,
        control_max: float,
        treated_quantiles: Dict[str, float],
        control_quantiles: Dict[str, float],
        common_lower: float,
        common_upper: float,
        treated_outside: float,
        control_outside: float,
        share_extreme: float,
        overlap_coefficient: float,
        extreme_threshold: float,
        bins: int,
    ) -> None:
        self.n_obs = int(n_obs)
        self.n_treated = int(n_treated)
        self.n_control = int(n_control)
        self.treated_min = float(treated_min)
        self.treated_max = float(treated_max)
        self.control_min = float(control_min)
        self.control_max = float(control_max)
        self.treated_quantiles = dict(treated_quantiles)
        self.control_quantiles = dict(control_quantiles)
        self.common_lower = float(common_lower)
        self.common_upper = float(common_upper)
        self.treated_outside = float(treated_outside)
        self.control_outside = float(control_outside)
        self.share_extreme = float(share_extreme)
        self.overlap_coefficient = float(overlap_coefficient)
        self.extreme_threshold = float(extreme_threshold)
        self.bins = int(bins)

    @property
    def has_common_support(self) -> bool:
        return self.common_lower < self.common_upper

    @property
    def flags(self) -> List[str]:
        out = []
        if not self.has_common_support:
            out.append("no_common_support")
        if self.treated_outside > 0.0 or self.control_outside > 0.0:
            out.append("outside_other_range")
        if self.share_extreme > 0.05:
            out.append("extreme_scores")
        if self.overlap_coefficient < 0.5:
            out.append("low_overlap")
        return out

    def summary(self) -> str:
        return (
            "Propensity-score overlap\n"
            f"  n={self.n_obs} treated={self.n_treated} control={self.n_control}\n"
            f"  treated range=[{self.treated_min:.4g}, {self.treated_max:.4g}]  "
            f"control range=[{self.control_min:.4g}, {self.control_max:.4g}]\n"
            f"  common support=[{self.common_lower:.4g}, {self.common_upper:.4g}]  "
            f"outside: treated={self.treated_outside:.3f}, control={self.control_outside:.3f}\n"
            f"  extreme share={self.share_extreme:.3f}  overlap coefficient="
            f"{self.overlap_coefficient:.3f}"
        )

    __repr__ = lambda self: self.summary()


def overlap_diagnostics(
    score: Any,
    treat: Any,
    *,
    trim: tuple = (_OVERLAP_EXTREME, 1.0 - _OVERLAP_EXTREME),
    bins: int = 20,
) -> OverlapResult:
    """Summarize propensity-score overlap and flag weak common support.

    ``trim`` defines extreme scores outside the interval; ``bins`` sets the
    histogram resolution for the overlap coefficient
    ``sum min(f1, f0) * bin_width``, which equals one for identical score
    distributions and zero for disjoint supports.
    """
    p = np.asarray(score, dtype=np.float64)
    t = np.asarray(treat, dtype=np.float64)
    if p.ndim != 1 or t.ndim != 1 or p.shape[0] != t.shape[0]:
        raise ValueError("score and treat must be one-dimensional and aligned")
    if p.size == 0 or not np.all(np.isfinite(p)) or not np.all(np.isfinite(t)):
        raise ValueError("score and treat must be finite and non-empty")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("score must lie in [0, 1]")
    if not np.all((t == 0.0) | (t == 1.0)):
        raise ValueError("treat must be binary 0/1")
    if np.unique(t).size < 2:
        raise ValueError("treat must contain both arms")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if len(trim) != 2 or not (0.0 <= float(trim[0]) < float(trim[1]) <= 1.0):
        raise ValueError("trim must be an increasing pair inside [0, 1]")
    lo, hi = float(trim[0]), float(trim[1])
    p1 = p[t == 1.0]
    p0 = p[t == 0.0]
    qs = [0.01, 0.05, 0.5, 0.95, 0.99]
    q1 = {f"q{int(q * 100):02d}": float(np.quantile(p1, q)) for q in qs}
    q0 = {f"q{int(q * 100):02d}": float(np.quantile(p0, q)) for q in qs}
    common_lower = max(float(np.min(p1)), float(np.min(p0)))
    common_upper = min(float(np.max(p1)), float(np.max(p0)))
    treated_outside = float(np.mean((p1 < float(np.min(p0))) | (p1 > float(np.max(p0)))))
    control_outside = float(np.mean((p0 < float(np.min(p1))) | (p0 > float(np.max(p1)))))
    share_extreme = float(np.mean((p < lo) | (p > hi)))
    edges = np.linspace(float(np.min(p)), float(np.max(p)), bins + 1)
    if edges[-1] <= edges[0]:
        overlap = 1.0
    else:
        hist1, _ = np.histogram(p1, bins=edges, density=True)
        hist0, _ = np.histogram(p0, bins=edges, density=True)
        width = edges[1] - edges[0]
        overlap = float(np.sum(np.minimum(hist1, hist0)) * width)
    return OverlapResult(
        n_obs=p.size,
        n_treated=p1.size,
        n_control=p0.size,
        treated_min=float(np.min(p1)),
        treated_max=float(np.max(p1)),
        control_min=float(np.min(p0)),
        control_max=float(np.max(p0)),
        treated_quantiles=q1,
        control_quantiles=q0,
        common_lower=common_lower,
        common_upper=common_upper,
        treated_outside=treated_outside,
        control_outside=control_outside,
        share_extreme=share_extreme,
        overlap_coefficient=overlap,
        extreme_threshold=max(lo, 1.0 - hi),
        bins=bins,
    )


__all__ = [
    "DesignDiagnostics",
    "OverlapResult",
    "balance_table",
    "condition_number",
    "design_diagnostics",
    "overlap_diagnostics",
    "pretrend_test",
    "standardized_mean_differences",
    "vif",
]