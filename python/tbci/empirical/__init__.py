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
from ._unsupported import UnsupportedOperation, is_unsupported
from .did import event_study, pretrend_test, twfe_did
from .diagnostics import (
    DesignDiagnostics,
    OverlapResult,
    balance_table,
    condition_number,
    design_diagnostics,
    overlap_diagnostics,
    vif,
)
from .dml import DMLEstimate, DoubleMLIIVM, DoubleMLIRM, DoubleMLPLIV, DoubleMLPLR
from .learners import LinearRegression, LogisticRegression, Ridge, clone_estimator, resolve_learner
from .metalearners import DRLearner, SLearner, TLearner, XLearner
from .interop import (
    ExternalResult,
    as_arrays,
    from_linearmodels_result,
    from_statspai_result,
    from_statsmodels_result,
    to_dataframe,
    to_result_dict,
)
from .iv import FirstStageResults, IV2SLS, IVResult
from .matching import (
    AIPWResult,
    EffectResult,
    MatchResult,
    PropensityScoreResult,
    aipw,
    fit_logit,
    fit_probit,
    ipw,
    nearest_neighbor_match,
    propensity_score,
    ps_weights,
    standardized_mean_differences,
)
from .ols import OLS, WLS, ols, wls
from .panel import PanelOLS, PanelResult
from .rd import BandwidthResult, RDResult, rdbwselect, rdrobust

__all__ = [
    "OLS", "WLS", "ols", "wls",
    "IV2SLS", "IVResult", "FirstStageResults",
    "PanelOLS", "PanelResult",
    "twfe_did", "event_study", "pretrend_test",
    "fit_logit", "fit_probit", "propensity_score", "ps_weights",
    "standardized_mean_differences", "ipw", "aipw",
    "nearest_neighbor_match", "PropensityScoreResult", "EffectResult",
    "AIPWResult", "MatchResult",
    "rdbwselect", "rdrobust", "BandwidthResult", "RDResult",
    "vif", "condition_number", "design_diagnostics", "DesignDiagnostics",
    "balance_table", "overlap_diagnostics", "OverlapResult",
    "as_arrays", "to_dataframe", "to_result_dict", "ExternalResult",
    "from_statsmodels_result", "from_linearmodels_result", "from_statspai_result",
    "LinearRegression", "Ridge", "LogisticRegression",
    "clone_estimator", "resolve_learner",
    "DMLEstimate", "DoubleMLPLR", "DoubleMLIRM", "DoubleMLPLIV", "DoubleMLIIVM",
    "TLearner", "SLearner", "XLearner", "DRLearner",
    "EmpiricalResult", "TestStatistic", "UnsupportedOperation", "is_unsupported",
    "normal_cdf", "normal_sf", "normal_ppf",
    "t_cdf", "t_sf", "t_ppf",
    "chi2_cdf", "chi2_sf", "chi2_ppf",
    "f_cdf", "f_sf", "f_ppf",
]