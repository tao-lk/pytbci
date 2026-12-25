"""Explicit adapters between tbci.empirical and external libraries.

Nothing in this module is imported by the estimators. Calls that need pandas
or other libraries import them lazily, and result adapters only use
duck-typed attributes so a parameter object from another library can be
converted without making that library a runtime requirement.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._result import EmpiricalResult


class ExternalResult(object):
    """Minimal scalar-effect result read from an external library."""

    def __init__(
        self,
        *,
        estimate: float,
        se: float,
        pvalue: float,
        ci: Tuple[float, float],
        alpha: float = 0.05,
        method: str = "external",
        params: Optional[Dict[str, float]] = None,
        model_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.estimate = float(estimate)
        self.se = float(se)
        self.pvalue = float(pvalue)
        self.ci = (float(ci[0]), float(ci[1]))
        self.alpha = float(alpha)
        self.method = method
        self.params = None if params is None else dict(params)
        self.model_info = dict(model_info or {})

    def summary(self) -> str:
        return (
            f"{self.method} estimate={self.estimate:.6g} se={self.se:.6g} "
            f"p={self.pvalue:.4g} ci=[{self.ci[0]:.6g}, {self.ci[1]:.6g}]"
        )

    __repr__ = lambda self: self.summary()


def _names_from_object(obj: Any, n: int) -> List[str]:
    if hasattr(obj, "index"):
        names = [str(value) for value in list(obj.index)]
        if len(names) == n:
            return names
    return [f"x{j + 1}" for j in range(n)]


def as_arrays(
    data: Any,
    columns: Optional[Sequence[str]] = None,
    *,
    add_constant: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """Convert a DataFrame, mapping or array to a float design matrix.

    DataFrames are read through their column order without importing pandas
    in this module. Rows containing non-finite values raise ``ValueError`` so
    missing-data handling stays explicit.
    """
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):
        all_names = [str(name) for name in list(data.columns)]
        if columns is None:
            selected = data
            names = all_names
        else:
            names = [str(name) for name in columns]
            missing = [name for name in names if name not in all_names]
            if missing:
                raise KeyError(f"missing columns: {missing}")
            selected = data[names]
        arr = np.asarray(selected.to_numpy(dtype=np.float64), dtype=np.float64)
    elif isinstance(data, dict):
        if columns is None:
            names = [str(name) for name in data.keys()]
        else:
            names = [str(name) for name in columns]
            missing = [name for name in names if name not in data]
            if missing:
                raise KeyError(f"missing columns: {missing}")
        cols = [np.asarray(data[name], dtype=np.float64) for name in names]
        if not cols:
            raise ValueError("data mapping is empty")
        lengths = {col.shape[0] for col in cols if col.ndim == 1}
        if len(lengths) > 1 or any(col.ndim != 1 for col in cols):
            raise ValueError("mapping values must be one-dimensional and aligned")
        arr = np.column_stack(cols)
    else:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError("data must be a DataFrame, mapping or two-dimensional array")
        if columns is None:
            names = [f"x{j + 1}" for j in range(arr.shape[1])]
        else:
            names = [str(name) for name in columns]
            if len(names) != arr.shape[1]:
                raise ValueError("columns must match the number of data columns")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("data must contain at least one row and one column")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data contains missing or non-finite values")
    if add_constant:
        names = ["const"] + names
        arr = np.column_stack([np.ones(arr.shape[0], dtype=np.float64), arr])
    return arr, names


def to_dataframe(data: Any, columns: Optional[Sequence[str]] = None, index: Any = None) -> Any:
    """Create a pandas DataFrame from arrays or a mapping.

    pandas is imported lazily and remains an optional dependency.
    """
    try:
        import pandas as pandas_module
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("to_dataframe requires pandas to be installed") from exc
    if isinstance(data, dict):
        return pandas_module.DataFrame(data, index=index)
    arr, names = as_arrays(data, columns)
    return pandas_module.DataFrame(arr, columns=names, index=index)


def from_statsmodels_result(result: Any) -> EmpiricalResult:
    """Convert a statsmodels-like fit result into :class:`EmpiricalResult`."""
    params_obj = result.params
    params = np.asarray(params_obj, dtype=np.float64).reshape(-1)
    names = None
    if hasattr(params_obj, "index"):
        index_values = list(params_obj.index)
        candidate = [str(value) for value in index_values]
        looks_default = all(isinstance(value, (int, np.integer)) for value in index_values)
        if len(candidate) == params.size and not looks_default:
            names = candidate
    if names is None:
        model_obj = getattr(result, "model", None)
        candidate = getattr(model_obj, "exog_names", None) if model_obj is not None else None
        if candidate is not None and len(candidate) == params.size:
            names = [str(value) for value in candidate]
    if names is None:
        names = _names_from_object(params_obj, params.size)
    cov_obj = result.cov_params
    cov = cov_obj() if callable(cov_obj) else cov_obj
    cov = np.asarray(cov, dtype=np.float64)
    nobs = int(getattr(result, "nobs", getattr(result, "nobs", params.size)))
    df_resid = int(getattr(result, "df_resid", max(nobs - params.size, 0)))
    df_model = getattr(result, "df_model", None)
    residuals = getattr(result, "resid", None)
    fitted = getattr(result, "fittedvalues", None)
    rsquared = getattr(result, "rsquared", None)
    rsquared_adj = getattr(result, "rsquared_adj", None)
    fvalue = getattr(result, "fvalue", None)
    fpvalue = getattr(result, "f_pvalue", None)
    cov_type = str(getattr(result, "cov_type", "nonrobust"))
    model_obj = getattr(result, "model", None)
    depname = getattr(model_obj, "endog_names", "y") if model_obj is not None else "y"
    return EmpiricalResult(
        params=params,
        cov=cov,
        names=names,
        nobs=nobs,
        df_resid=df_resid,
        df_model=None if df_model is None else int(df_model),
        rank=params.size,
        residuals=None if residuals is None else np.asarray(residuals, dtype=np.float64),
        fitted=None if fitted is None else np.asarray(fitted, dtype=np.float64),
        depname=str(depname),
        cov_type=cov_type,
        use_t=True,
        rsquared=None if rsquared is None else float(rsquared),
        rsquared_adj=None if rsquared_adj is None else float(rsquared_adj),
        f_statistic=None if fvalue is None else float(fvalue),
        f_pvalue=None if fpvalue is None else float(fpvalue),
        method="statsmodels",
        metadata={"source": "statsmodels"},
    )


def from_linearmodels_result(result: Any) -> EmpiricalResult:
    """Convert a linearmodels-like fit result into :class:`EmpiricalResult`."""
    params_obj = result.params
    params = np.asarray(params_obj, dtype=np.float64).reshape(-1)
    names = _names_from_object(params_obj, params.size)
    cov = np.asarray(result.cov, dtype=np.float64)
    nobs = int(getattr(result, "nobs", params.size))
    df_resid = int(getattr(result, "df_resid", max(nobs - params.size, 0)))
    residuals = getattr(result, "resids", None)
    fitted = getattr(result, "fitted_values", None)
    rsquared = getattr(result, "rsquared", None)
    rsquared_adj = getattr(result, "rsquared_adj", None)
    f_stat = getattr(result, "f_statistic", None)
    fvalue = None if f_stat is None else float(getattr(f_stat, "stat", f_stat))
    fpvalue = None if f_stat is None else float(getattr(f_stat, "pval", float("nan")))
    return EmpiricalResult(
        params=params,
        cov=cov,
        names=names,
        nobs=nobs,
        df_resid=df_resid,
        rank=params.size,
        residuals=None if residuals is None else np.asarray(residuals, dtype=np.float64),
        fitted=None if fitted is None else np.asarray(fitted, dtype=np.float64),
        cov_type=str(getattr(result, "cov_type", "nonrobust")),
        use_t=bool(getattr(result, "use_t", True)),
        rsquared=None if rsquared is None else float(rsquared),
        rsquared_adj=None if rsquared_adj is None else float(rsquared_adj),
        f_statistic=fvalue,
        f_pvalue=fpvalue,
        method="linearmodels",
        metadata={"source": "linearmodels"},
    )


def from_statspai_result(result: Any) -> ExternalResult:
    """Read the scalar fields of a StatsPAI-style causal result."""
    estimate = float(result.estimate)
    se = float(result.se)
    pvalue = float(getattr(result, "pvalue", getattr(result, "pval", float("nan"))))
    ci = getattr(result, "ci", (estimate - 1.96 * se, estimate + 1.96 * se))
    if isinstance(ci, dict):
        ci = (ci.get("lower"), ci.get("upper"))
    else:
        ci = tuple(ci)
    params = getattr(result, "params", None)
    if params is not None and hasattr(params, "to_dict"):
        params = {str(k): float(v) for k, v in params.to_dict().items()}
    return ExternalResult(
        estimate=estimate,
        se=se,
        pvalue=pvalue,
        ci=(float(ci[0]), float(ci[1])),
        alpha=float(getattr(result, "alpha", 0.05)),
        method=str(getattr(result, "method", "statspai")),
        params=params,
        model_info=getattr(result, "model_info", None),
    )


def to_result_dict(result: Any) -> Dict[str, Any]:
    """Copy the scalar summary of a supported fit result into a dictionary."""
    if isinstance(result, ExternalResult):
        return {
            "estimate": result.estimate,
            "se": result.se,
            "pvalue": result.pvalue,
            "ci": result.ci,
            "alpha": result.alpha,
            "method": result.method,
            "params": result.params,
            "model_info": result.model_info,
        }
    if isinstance(result, EmpiricalResult):
        ci = result.conf_int()
        return {
            "params": dict(zip(result.names, result.params.tolist())),
            "std_errors": dict(zip(result.names, result.std_errors.tolist())),
            "tstats": dict(zip(result.names, result.tstats.tolist())),
            "pvalues": dict(zip(result.names, result.pvalues.tolist())),
            "conf_int": {
                name: (float(low), float(high))
                for name, low, high in zip(
                    result.names, ci[:, 0], ci[:, 1]
                )
            },
            "nobs": result.nobs,
            "df_resid": result.df_resid,
            "cov_type": result.cov_type,
            "rsquared": result.rsquared,
            "rsquared_adj": result.rsquared_adj,
            "method": result.method,
        }
    if hasattr(result, "params") and hasattr(result, "cov"):
        params = result.params
        if hasattr(params, "items"):
            names = [str(k) for k, _ in params.items()]
            values = [float(v) for _, v in params.items()]
        else:
            values = np.asarray(params, dtype=np.float64).reshape(-1).tolist()
            names = [f"x{j + 1}" for j in range(len(values))]
        cov = np.asarray(result.cov, dtype=np.float64)
        se = np.sqrt(np.diag(cov))
        return {
            "params": dict(zip(names, values)),
            "std_errors": dict(zip(names, se.tolist())),
            "nobs": getattr(result, "nobs", None),
            "cov": cov.tolist(),
            "method": str(getattr(result, "method", type(result).__name__)),
        }
    raise TypeError("unsupported result type for to_result_dict")


__all__ = [
    "ExternalResult",
    "as_arrays",
    "from_linearmodels_result",
    "from_statspai_result",
    "from_statsmodels_result",
    "to_dataframe",
    "to_result_dict",
]