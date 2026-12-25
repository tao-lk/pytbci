"""Native empirical estimators for causal and policy analysis.

The subpackage is optional and imports only NumPy and the Python standard
library. Import it explicitly with ``from tbci.empirical import OLS, WLS`` or
``import tbci.empirical``.
"""

from __future__ import annotations

from ._distributions import (
    chi2_cdf,
    chi2_ppf,
    chi2_sf,
    f_cdf,
    f_ppf,
    f_sf,
    normal_cdf,
    normal_ppf,
    normal_sf,
    t_cdf,
    t_ppf,
    t_sf,
)
from ._result import EmpiricalResult, TestStatistic
from .iv import FirstStageResults, IV2SLS, IVResult
from .ols import OLS, WLS, ols, wls

__all__ = [
    "OLS", "WLS", "ols", "wls",
    "IV2SLS", "IVResult", "FirstStageResults",
    "EmpiricalResult", "TestStatistic",
    "normal_cdf", "normal_sf", "normal_ppf",
    "t_cdf", "t_sf", "t_ppf",
    "chi2_cdf", "chi2_sf", "chi2_ppf",
    "f_cdf", "f_sf", "f_ppf",
]