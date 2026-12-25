"""Regression discontinuity estimation with CCT bandwidths and robust inference.

This module implements the sharp and fuzzy RD estimator of Calonico,
Cattaneo and Titiunik (2014) with the direct plug-in bandwidth cascade and
the nearest-neighbour, heteroskedasticity and cluster variance estimators of
StatsPAI 1.43.1. The numerical kernel, bandwidth and bias-correction code
lives in :mod:`tbci.empirical.rd_cct` and depends only on NumPy.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._distributions import normal_ppf, normal_sf
from .rd_cct import (
    BW_SELECTORS,
    cct_bandwidth,
    cct_bias_corrected,
    masspoint_shares,
    release_conventions,
)
from .rd_cct._cct_bandwidth import _VCE_KINDS, _cluster_vce_note
from .rd_cct._cct_side import kernel_name
from .rd_cct._core import _check_covariate_rank
from .rd_cct.exceptions import DataInsufficient, NumericalInstability, StatsPAIWarning

Bandwidth = Union[float, Tuple[float, float]]


def _as_float_1d(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise DataInsufficient(f"rdrobust: {name} is empty")
    return arr


def _as_covariates(value: Any, n: int, names: Optional[Sequence[str]]) -> Tuple[Optional[np.ndarray], Optional[List[str]]]:
    if value is None:
        return None, None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("covariates must be one- or two-dimensional")
    if arr.shape[0] != n:
        raise ValueError("covariates must have the same number of rows as y")
    if arr.shape[1] == 0:
        return None, None
    if names is None:
        labels = [f"z{j + 1}" for j in range(arr.shape[1])]
    else:
        labels = list(names)
        if len(labels) != arr.shape[1]:
            raise ValueError("covariate_names must match the number of covariates")
    return arr, labels


def _parse_bandwidth(value: Any, name: str) -> Bandwidth:
    if np.isscalar(value):
        out = float(value)
        if not np.isfinite(out) or out <= 0:
            raise ValueError(f"{name} must be positive and finite")
        return out
    seq = tuple(value)
    if len(seq) != 2:
        raise ValueError(f"{name} must be a scalar or a (left, right) pair")
    left, right = float(seq[0]), float(seq[1])
    if not (math.isfinite(left) and left > 0 and math.isfinite(right) and right > 0):
        raise ValueError(f"{name} entries must be positive and finite")
    return left, right


def _split_bw(value: Bandwidth) -> Tuple[float, float]:
    return value if isinstance(value, tuple) else (value, value)


def _same_bw(left: float, right: float) -> Bandwidth:
    if abs(left - right) <= 1e-12 * max(left, right):
        return float(left)
    return float(left), float(right)


def _require_int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return out


def _finite_rows(*arrays: Any) -> np.ndarray:
    keep = None
    for arr in arrays:
        if arr is None:
            continue
        a = np.asarray(arr)
        if a.dtype.kind not in "fc":
            continue
        ok = np.isfinite(a) if a.ndim == 1 else np.isfinite(a).all(axis=1)
        keep = ok if keep is None else (keep & ok)
    if keep is None:
        return np.ones(0, dtype=bool)
    return keep


def _clean_inputs(
    y: Any,
    x: Any,
    *,
    cutoff: float,
    covariates: Any,
    fuzzy: Any,
    weights: Any,
    cluster: Any,
    donut: float,
) -> Dict[str, Any]:
    y_arr = _as_float_1d(y, "y")
    x_arr = _as_float_1d(x, "x")
    n = y_arr.size
    if x_arr.size != n:
        raise ValueError("x and y must have the same length")
    if not math.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    z_arr, z_names = _as_covariates(covariates, n, None)
    d_arr = None if fuzzy is None else _as_float_1d(fuzzy, "fuzzy")
    w_arr = None if weights is None else _as_float_1d(weights, "weights")
    c_arr = None if cluster is None else np.asarray(cluster)
    if c_arr is not None:
        if c_arr.ndim != 1 or c_arr.size != n:
            raise ValueError("cluster must be one-dimensional with the same length as y")
    if d_arr is not None and d_arr.size != n:
        raise ValueError("fuzzy and y must have the same length")
    if w_arr is not None and w_arr.size != n:
        raise ValueError("weights and y must have the same length")
    keep = _finite_rows(y_arr, x_arr, z_arr, d_arr, w_arr)
    xc = x_arr - cutoff
    if donut > 0:
        keep = keep & (np.abs(xc) > donut)
    if int(np.sum(keep)) < 10:
        raise DataInsufficient("rdrobust: too few complete observations remain after filtering")
    return {
        "y": y_arr[keep],
        "x": x_arr[keep],
        "x_centered": xc[keep],
        "covariates": None if z_arr is None else z_arr[keep],
        "covariate_names": z_names,
        "fuzzy": None if d_arr is None else d_arr[keep],
        "weights": None if w_arr is None else w_arr[keep],
        "cluster": None if c_arr is None else c_arr[keep],
    }


def _check_split_balance(xc: np.ndarray, p: int) -> None:
    left = xc < 0
    right = xc >= 0
    if int(np.sum(left)) <= p + 1 or int(np.sum(right)) <= p + 1:
        raise DataInsufficient(
            "rdrobust: too few observations on one side of the cutoff "
            f"for polynomial order {p}"
        )


def _result_components(
    y: np.ndarray,
    x_raw: np.ndarray,
    cutoff: float,
    h: Bandwidth,
    b: Bandwidth,
    p: int,
    q: int,
    deriv: int,
    kernel: str,
    covariates: Optional[np.ndarray],
    vce: str,
    cluster: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    fuzzy: Optional[np.ndarray],
    nnmatch: int,
    release: str,
) -> Tuple[float, float, float, float]:
    hl, hr = _split_bw(h)
    bl, br = _split_bw(b)
    xc = x_raw - cutoff
    left = xc < 0
    right = ~left
    needed = {
        "h_left": (int(np.sum(left & (xc >= -hl))), p + 1),
        "h_right": (int(np.sum(right & (xc <= hr))), p + 1),
        "b_left": (int(np.sum(left & (xc >= -bl))), q + 1),
        "b_right": (int(np.sum(right & (xc <= br))), q + 1),
    }
    short = {key: value for key, value in needed.items() if value[0] <= value[1]}
    if short:
        detail = ", ".join(f"{key}: {n} (need > {k})" for key, (n, k) in short.items())
        raise DataInsufficient(
            "rdrobust: insufficient observations inside the bandwidth: " + detail
        )
    return cct_bias_corrected(
        y,
        x_raw,
        cutoff,
        hl,
        hr,
        bl,
        br,
        p,
        q,
        deriv,
        kernel,
        nnmatch=nnmatch,
        covs=covariates,
        vce=vce,
        cluster=cluster,
        fuzzy=fuzzy,
        weights=weights,
        release=release,
    )


class BandwidthResult(object):
    """Selected MSE- or CER-optimal RD bandwidths."""

    def __init__(
        self,
        h_left: float,
        h_right: float,
        b_left: float,
        b_right: float,
        *,
        bwselect: str,
        kernel: str,
        cutoff: float,
        n_obs: int,
        p: int,
        q: int,
        deriv: int,
        vce: str,
        covariates: Optional[Sequence[str]],
        cluster: bool,
        weighted: bool,
        fuzzy: bool,
        stdvars: bool,
        release: str,
        score_scale: Optional[float],
        masspoints: Dict[str, Any],
    ) -> None:
        self.h_left = float(h_left)
        self.h_right = float(h_right)
        self.b_left = float(b_left)
        self.b_right = float(b_right)
        self.bwselect = bwselect
        self.kernel = kernel
        self.cutoff = float(cutoff)
        self.n_obs = int(n_obs)
        self.p = p
        self.q = q
        self.deriv = deriv
        self.vce = vce
        self.covariates = None if covariates is None else list(covariates)
        self.cluster = bool(cluster)
        self.weighted = bool(weighted)
        self.fuzzy = bool(fuzzy)
        self.stdvars = bool(stdvars)
        self.release = release
        self.score_scale = score_scale
        self.masspoints = dict(masspoints)

    @property
    def h(self) -> Bandwidth:
        return _same_bw(self.h_left, self.h_right)

    @property
    def b(self) -> Bandwidth:
        return _same_bw(self.b_left, self.b_right)

    def summary(self) -> str:
        return (
            f"RD bandwidth selection ({self.bwselect}, {self.kernel} kernel)\n"
            f"  cutoff={self.cutoff:g}  n={self.n_obs}\n"
            f"  h=({self.h_left:.6g}, {self.h_right:.6g})  "
            f"b=({self.b_left:.6g}, {self.b_right:.6g})"
        )

    __repr__ = lambda self: self.summary()


class RDResult(object):
    """Sharp or fuzzy RD estimate with conventional and robust inference."""

    def __init__(
        self,
        *,
        estimate: float,
        se: float,
        pvalue: float,
        ci: Tuple[float, float],
        alpha: float,
        conventional_estimate: float,
        conventional_se: float,
        conventional_pvalue: float,
        conventional_ci: Tuple[float, float],
        h_left: float,
        h_right: float,
        b_left: float,
        b_right: float,
        cutoff: float,
        p: int,
        q: int,
        deriv: int,
        kernel: str,
        bwselect: str,
        vce: str,
        nnmatch: int,
        n_obs: int,
        n_left: int,
        n_right: int,
        n_effective_left: int,
        n_effective_right: int,
        covariates: Optional[Sequence[str]],
        cluster: bool,
        weighted: bool,
        fuzzy: bool,
        scalepar: float,
        first_stage_F: Optional[float],
        stdvars: bool,
        release: str,
        score_scale: Optional[float],
        masspoints: Dict[str, Any],
        n_unique_running: int,
    ) -> None:
        self.estimate = float(estimate)
        self.se = float(se)
        self.pvalue = float(pvalue)
        self.ci = (float(ci[0]), float(ci[1]))
        self.alpha = float(alpha)
        self.conventional_estimate = float(conventional_estimate)
        self.conventional_se = float(conventional_se)
        self.conventional_pvalue = float(conventional_pvalue)
        self.conventional_ci = (float(conventional_ci[0]), float(conventional_ci[1]))
        self.robust_estimate = self.estimate
        self.robust_se = self.se
        self.robust_pvalue = self.pvalue
        self.robust_ci = self.ci
        self.h_left = float(h_left)
        self.h_right = float(h_right)
        self.b_left = float(b_left)
        self.b_right = float(b_right)
        self.cutoff = float(cutoff)
        self.p = p
        self.q = q
        self.deriv = deriv
        self.kernel = kernel
        self.bwselect = bwselect
        self.vce = vce
        self.nnmatch = nnmatch
        self.n_obs = int(n_obs)
        self.n_left = int(n_left)
        self.n_right = int(n_right)
        self.n_effective_left = int(n_effective_left)
        self.n_effective_right = int(n_effective_right)
        self.covariates = None if covariates is None else list(covariates)
        self.cluster = bool(cluster)
        self.weighted = bool(weighted)
        self.fuzzy = bool(fuzzy)
        self.scalepar = float(scalepar)
        self.first_stage_F = first_stage_F
        self.stdvars = bool(stdvars)
        self.release = release
        self.score_scale = score_scale
        self.masspoints = dict(masspoints)
        self.n_unique_running = int(n_unique_running)

    @property
    def h(self) -> Bandwidth:
        return _same_bw(self.h_left, self.h_right)

    @property
    def b(self) -> Bandwidth:
        return _same_bw(self.b_left, self.b_right)

    @property
    def detail(self) -> Dict[str, Any]:
        return {
            "method": ["Conventional", "Robust bias-corrected"],
            "estimate": [self.conventional_estimate, self.estimate],
            "se": [self.conventional_se, self.se],
            "pvalue": [self.conventional_pvalue, self.pvalue],
            "ci_lower": [self.conventional_ci[0], self.ci[0]],
            "ci_upper": [self.conventional_ci[1], self.ci[1]],
        }

    @property
    def model_info(self) -> Dict[str, Any]:
        return {
            "cutoff": self.cutoff,
            "p": self.p,
            "q": self.q,
            "deriv": self.deriv,
            "kernel": self.kernel,
            "bwselect": self.bwselect,
            "h": self.h,
            "b": self.b,
            "vce": self.vce,
            "nnmatch": self.nnmatch,
            "n_obs": self.n_obs,
            "n_left": self.n_left,
            "n_right": self.n_right,
            "n_effective_left": self.n_effective_left,
            "n_effective_right": self.n_effective_right,
            "covariates": self.covariates,
            "cluster": self.cluster,
            "weighted": self.weighted,
            "fuzzy": self.fuzzy,
            "scalepar": self.scalepar,
            "first_stage_F": self.first_stage_F,
            "stdvars": self.stdvars,
            "release": self.release,
            "score_scale": self.score_scale,
            "masspoints": self.masspoints,
            "n_unique_running": self.n_unique_running,
            "conventional": {
                "estimate": self.conventional_estimate,
                "se": self.conventional_se,
                "pvalue": self.conventional_pvalue,
                "ci": self.conventional_ci,
            },
            "robust": {
                "estimate": self.estimate,
                "se": self.se,
                "pvalue": self.pvalue,
                "ci": self.ci,
            },
        }

    def summary(self) -> str:
        stars = ""
        if self.pvalue < 0.01:
            stars = "***"
        elif self.pvalue < 0.05:
            stars = "**"
        elif self.pvalue < 0.1:
            stars = "*"
        return (
            f"RD estimate ({'fuzzy' if self.fuzzy else 'sharp'}, {self.kernel} kernel)\n"
            f"  cutoff={self.cutoff:g}  h=({self.h_left:.6g}, {self.h_right:.6g})  "
            f"b=({self.b_left:.6g}, {self.b_right:.6g})\n"
            f"  robust estimate={self.estimate:.6g}{stars}  se={self.se:.6g}  "
            f"p={self.pvalue:.4g}  ci=[{self.ci[0]:.6g}, {self.ci[1]:.6g}]\n"
            f"  conventional estimate={self.conventional_estimate:.6g}  "
            f"se={self.conventional_se:.6g}  p={self.conventional_pvalue:.4g}\n"
            f"  n={self.n_obs} (left={self.n_left}, right={self.n_right})"
        )

    __repr__ = lambda self: self.summary()


def rdbwselect(
    y: Any,
    x: Any,
    *,
    cutoff: float = 0.0,
    p: int = 1,
    q: Optional[int] = None,
    deriv: int = 0,
    kernel: str = "triangular",
    bwselect: str = "mserd",
    scaleregul: float = 1.0,
    nnmatch: int = 3,
    masspoints: str = "adjust",
    bwcheck: Optional[int] = None,
    bwrestrict: bool = True,
    covariates: Any = None,
    vce: str = "nn",
    cluster: Any = None,
    fuzzy: Any = None,
    weights: Any = None,
    stdvars: bool = False,
    release: str = "4.0.0",
    donut: float = 0.0,
    covariate_names: Optional[Sequence[str]] = None,
) -> BandwidthResult:
    """Select MSE- or CER-optimal bandwidths with the CCT plug-in rule."""

    p = _require_int(p, "p", 0)
    q = p + 1 if q is None else _require_int(q, "q", 0)
    deriv = _require_int(deriv, "deriv", 0)
    if deriv > p:
        raise ValueError("deriv must be <= p")
    if q < p + 1:
        raise ValueError("q must be >= p + 1")
    nnmatch = _require_int(nnmatch, "nnmatch", 1)
    if not isinstance(bwselect, str) or bwselect not in BW_SELECTORS:
        raise ValueError(f"bwselect must be one of {BW_SELECTORS}")
    kernel = kernel_name(kernel)
    vce = str(vce).lower()
    if vce not in _VCE_KINDS:
        raise ValueError(f"vce must be one of {sorted(_VCE_KINDS)}")
    cutoff = float(cutoff)
    donut = float(donut)
    if not math.isfinite(donut) or donut < 0:
        raise ValueError("donut must be finite and non-negative")
    if not math.isfinite(float(scaleregul)) or float(scaleregul) < 0:
        raise ValueError("scaleregul must be finite and non-negative")
    if bwcheck is not None:
        bwcheck = _require_int(bwcheck, "bwcheck", 0)
    release_conventions(release)
    y_arr = _as_float_1d(y, "y")
    x_arr = _as_float_1d(x, "x")
    z_arr, z_names = _as_covariates(covariates, y_arr.size, covariate_names)
    data = _clean_inputs(
        y_arr,
        x_arr,
        cutoff=cutoff,
        covariates=z_arr,
        fuzzy=fuzzy,
        weights=weights,
        cluster=cluster,
        donut=donut,
    )
    vce = _cluster_vce_note(vce, data["cluster"], "rdbwselect")
    z = data["covariates"]
    if z is not None:
        _check_covariate_rank(data["x_centered"], z, p, names=z_names, where="rdbwselect")
    w = data["weights"]
    if w is not None and np.any(w < 0):
        raise ValueError("weights must be non-negative")
    _check_split_balance(data["x_centered"], max(p, q))
    mass_info = masspoint_shares(data["x_centered"], masspoints, "rdbwselect")
    bw = cct_bandwidth(
        data["y"],
        data["x"],
        c=cutoff,
        p=p,
        q=q,
        deriv=deriv,
        kernel=kernel,
        bwselect=bwselect,
        covs=z,
        vce=vce,
        cluster=data["cluster"],
        fuzzy=data["fuzzy"],
        weights=w,
        masspoints=masspoints,
        nnmatch=nnmatch,
        scaleregul=float(scaleregul),
        bwcheck=bwcheck,
        bwrestrict=bool(bwrestrict),
        stdvars=bool(stdvars),
        release=release,
    )
    return BandwidthResult(
        bw["h_left"],
        bw["h_right"],
        bw["b_left"],
        bw["b_right"],
        bwselect=bwselect,
        kernel=kernel,
        cutoff=cutoff,
        n_obs=data["y"].size,
        p=p,
        q=q,
        deriv=deriv,
        vce=vce,
        covariates=z_names,
        cluster=cluster is not None,
        weighted=w is not None,
        fuzzy=data["fuzzy"] is not None,
        stdvars=bool(stdvars),
        release=release_conventions(release).get("release", str(release)),
        score_scale=bw.get("score_scale"),
        masspoints=mass_info,
    )


def rdrobust(
    y: Any,
    x: Any,
    *,
    cutoff: float = 0.0,
    p: int = 1,
    q: Optional[int] = None,
    deriv: int = 0,
    kernel: str = "triangular",
    bwselect: str = "mserd",
    h: Optional[Bandwidth] = None,
    b: Optional[Bandwidth] = None,
    rho: Optional[float] = None,
    covariates: Any = None,
    vce: str = "nn",
    cluster: Any = None,
    nnmatch: int = 3,
    weights: Any = None,
    scaleregul: float = 1.0,
    masspoints: str = "adjust",
    bwcheck: Optional[int] = None,
    bwrestrict: bool = True,
    stdvars: bool = False,
    release: str = "4.0.0",
    donut: float = 0.0,
    fuzzy: Any = None,
    alpha: float = 0.05,
    scalepar: float = 1.0,
    covariate_names: Optional[Sequence[str]] = None,
    warn_weak_first_stage: bool = True,
) -> RDResult:
    """Estimate a sharp or fuzzy regression discontinuity design.

    The default computes CCT (2014) MSE-optimal bandwidths, then reports the
    bias-corrected estimate and its robust standard error. Supply ``h`` and
    optionally ``b`` or ``rho`` for a manual bandwidth; when only ``h`` is
    supplied ``b = h`` follows rdrobust conventions. ``vce`` accepts ``'nn'``,
    ``'hc0'``-``'hc3'`` and ``'cr1'``-``'cr3'``; with ``cluster`` the CR
    variants use the clustered variance.
    """

    p = _require_int(p, "p", 0)
    q = p + 1 if q is None else _require_int(q, "q", 0)
    deriv = _require_int(deriv, "deriv", 0)
    if deriv > p:
        raise ValueError("deriv must be <= p")
    if q < p + 1:
        raise ValueError("q must be >= p + 1")
    nnmatch = _require_int(nnmatch, "nnmatch", 1)
    kernel = kernel_name(kernel)
    if not isinstance(bwselect, str) or bwselect not in BW_SELECTORS:
        raise ValueError(f"bwselect must be one of {BW_SELECTORS}")
    if not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1")
    alpha = float(alpha)
    if not math.isfinite(float(scalepar)) or float(scalepar) == 0.0:
        raise ValueError("scalepar must be finite and non-zero")
    scalepar = float(scalepar)
    cutoff = float(cutoff)
    donut = float(donut)
    if not math.isfinite(donut) or donut < 0:
        raise ValueError("donut must be finite and non-negative")
    if rho is not None and b is not None:
        raise ValueError("pass at most one of b or rho")
    if rho is not None and (not isinstance(rho, (int, float)) or not math.isfinite(float(rho)) or float(rho) <= 0):
        raise ValueError("rho must be positive and finite")
    if not math.isfinite(float(scaleregul)) or float(scaleregul) < 0:
        raise ValueError("scaleregul must be finite and non-negative")
    if bwcheck is not None:
        bwcheck = _require_int(bwcheck, "bwcheck", 0)
    if h is not None:
        h = _parse_bandwidth(h, "h")
    if b is not None:
        b = _parse_bandwidth(b, "b")
    vce = str(vce).lower()
    if vce not in _VCE_KINDS:
        raise ValueError(f"vce must be one of {sorted(_VCE_KINDS)}")
    conv = release_conventions(release)

    y_arr = _as_float_1d(y, "y")
    x_arr = _as_float_1d(x, "x")
    z_arr, z_names = _as_covariates(covariates, y_arr.size, covariate_names)
    data = _clean_inputs(
        y_arr,
        x_arr,
        cutoff=cutoff,
        covariates=z_arr,
        fuzzy=fuzzy,
        weights=weights,
        cluster=cluster,
        donut=donut,
    )
    yv = data["y"]
    x_raw = data["x"]
    xc = data["x_centered"]
    z = data["covariates"]
    d = data["fuzzy"]
    w = data["weights"]
    cl = data["cluster"]
    vce = _cluster_vce_note(vce, cl, "rdrobust")
    if w is not None and np.any(w < 0):
        raise ValueError("weights must be non-negative")
    _check_split_balance(xc, max(p, q))
    if z is not None:
        _check_covariate_rank(xc, z, p, names=z_names, where="rdrobust")
    mass_info = masspoint_shares(xc, masspoints, "rdrobust")
    n_unique = int(np.unique(xc).size)
    left = xc < 0
    right = ~left
    n_left = int(np.sum(left))
    n_right = int(np.sum(right))

    h_auto = h is None
    bw = None
    if h_auto:
        bw = cct_bandwidth(
            yv,
            x_raw,
            c=cutoff,
            p=p,
            q=q,
            deriv=deriv,
            kernel=kernel,
            bwselect=bwselect,
            covs=z,
            vce=vce,
            cluster=cl,
            fuzzy=d,
            weights=w,
            masspoints=masspoints,
            nnmatch=nnmatch,
            scaleregul=float(scaleregul),
            bwcheck=bwcheck,
            bwrestrict=bool(bwrestrict),
            stdvars=bool(stdvars),
            release=conv["release"],
        )
        h = _same_bw(float(bw["h_left"]), float(bw["h_right"]))
        if rho is not None:
            hl, hr = _split_bw(h)
            b = (hl / float(rho), hr / float(rho))
        elif b is None:
            b = _same_bw(float(bw["b_left"]), float(bw["b_right"]))
    else:
        if b is None:
            if rho is not None:
                hl, hr = _split_bw(h)
                b = (hl / float(rho), hr / float(rho))
            else:
                b = h

    x_est = x_raw
    score_scale = None if bw is None else bw.get("score_scale")
    if score_scale:
        x_est = (x_raw / score_scale) * score_scale
    tau_conv, tau_bc, se_conv, se_robust = _result_components(
        yv,
        x_est,
        cutoff,
        h,
        b,
        p,
        q,
        deriv,
        kernel,
        z,
        vce,
        cl,
        w,
        d,
        nnmatch,
        conv["release"],
    )

    fs_F = None
    if d is not None:
        hl, hr = _split_bw(h)
        bl, br = _split_bw(b)
        fs_c, _, fs_s, _ = cct_bias_corrected(
            d,
            x_raw,
            cutoff,
            hl,
            hr,
            bl,
            br,
            p,
            q,
            deriv,
            kernel,
            covs=z,
            vce=vce,
            cluster=cl,
            weights=w,
            nnmatch=nnmatch,
            release=conv["release"],
        )
        fs_F = float((fs_c / fs_s) ** 2) if fs_s > 0 else float("inf")
        if warn_weak_first_stage and math.isfinite(fs_F) and fs_F < 10:
            warnings.warn(
                f"rdrobust (fuzzy): first-stage F = {fs_F:.2f} < 10; report the "
                "intent-to-treat estimate alongside the Wald ratio",
                UserWarning,
                stacklevel=2,
            )

    if scalepar != 1.0:
        tau_conv *= scalepar
        tau_bc *= scalepar
        se_conv *= abs(scalepar)
        se_robust *= abs(scalepar)

    if not (math.isfinite(se_conv) and math.isfinite(se_robust)):
        raise NumericalInstability(
            "rdrobust: standard error is not finite on this sample; "
            "use a larger bandwidth or lower polynomial order"
        )

    z_crit = float(normal_ppf(1.0 - alpha / 2.0))
    z_conv = tau_conv / se_conv if se_conv > 0 else 0.0
    z_rob = tau_bc / se_robust if se_robust > 0 else 0.0
    pv_conv = float(2.0 * normal_sf(abs(z_conv)))
    pv_rob = float(2.0 * normal_sf(abs(z_rob)))
    ci_conv = (tau_conv - z_crit * se_conv, tau_conv + z_crit * se_conv)
    ci_rob = (tau_bc - z_crit * se_robust, tau_bc + z_crit * se_robust)

    hl, hr = _split_bw(h)
    bl, br = _split_bw(b)
    pos = np.ones(yv.size, dtype=bool) if w is None else (w > 0)
    n_eff_l = int(np.sum(left & pos & (xc >= -hl)))
    n_eff_r = int(np.sum(right & pos & (xc <= hr)))
    return RDResult(
        estimate=tau_bc,
        se=se_robust,
        pvalue=pv_rob,
        ci=ci_rob,
        alpha=alpha,
        conventional_estimate=tau_conv,
        conventional_se=se_conv,
        conventional_pvalue=pv_conv,
        conventional_ci=ci_conv,
        h_left=hl,
        h_right=hr,
        b_left=bl,
        b_right=br,
        cutoff=cutoff,
        p=p,
        q=q,
        deriv=deriv,
        kernel=kernel,
        bwselect=bwselect if h_auto else "manual",
        vce=vce,
        nnmatch=nnmatch,
        n_obs=yv.size,
        n_left=n_left,
        n_right=n_right,
        n_effective_left=n_eff_l,
        n_effective_right=n_eff_r,
        covariates=z_names,
        cluster=cl is not None,
        weighted=w is not None,
        fuzzy=d is not None,
        scalepar=scalepar,
        first_stage_F=fs_F,
        stdvars=bool(stdvars),
        release=conv["release"] if "release" in conv else str(release),
        score_scale=score_scale,
        masspoints=mass_info,
        n_unique_running=n_unique,
    )


__all__ = ["BandwidthResult", "RDResult", "rdbwselect", "rdrobust"]