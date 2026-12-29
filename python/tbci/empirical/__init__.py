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
from .capabilities import (
    ALIASES,
    CAPABILITY_REGISTRY,
    capability_matrix,
    get_capability,
    list_capabilities,
)
from ._unsupported import UnsupportedOperation, is_unsupported
from .did import event_study, pretrend_test, twfe_did
from .did_modern import (
    ModernDIDResult,
    did_imputation,
    did_m,
    did_multiplegt,
    drdid,
    drdid_panel,
    stacked_did,
    wooldridge_did,
)
from .discovery import PCResult, fisher_z_pvalue, fisher_z_pvalues, pc_algorithm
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
    to_external_result,
    to_result_dict,
    to_statspai_result,
)
from .adapters import (
    CallableEstimator,
    CAUSAL_ESTIMATOR_REGISTRY,
    adapt_external_estimator,
    describe_causal_estimator,
    fit_causal_estimator,
    get_causal_estimator,
    list_causal_estimators,
    normalize_external_output,
    register_causal_estimator,
    unregister_causal_estimator,
)
from .forest import CausalForest, LinearMomentForest
from .placebo import NegativeControlResult, PlaceboResult, negative_control_test, placebo_test
from .randomization import permutation_pvalue
from .heterogeneity import (
    BLPResult,
    CATESummary,
    GATESResult,
    InteractionTestResult,
    SubgroupResult,
    blp,
    cate_summary,
    gates,
    interaction_test,
    subgroup_effects,
)
from .iv import FirstStageResults, IV2SLS, IVResult
from .design_diagnostics import (
    DIDPretrendSensitivity,
    RDDesignDiagnostics,
    RDDesignRow,
    RDDensityResult,
    did_placebo_time,
    did_placebo_unit,
    did_pretrend_sensitivity,
    matched_sample_data,
    rd_balance_test,
    rd_density_test,
    rd_placebo_test,
    rd_sensitivity,
    to_lavaan_csv,
    to_semopy_data,
)
from .iv_diagnostics import (
    ARConfidenceSet,
    ARTestResult,
    DMLIVDiagnostics,
    DMLIVSensitivityResult,
    DirectEffectSensitivity,
    EffectiveFResult,
    FirstStageFResult,
    IVDiagnosticsResult,
    SarganResult,
    ar_confidence_set,
    ar_test,
    direct_effect_sensitivity,
    dml_iv_diagnostics,
    dml_iv_sensitivity,
    effective_f_test,
    first_stage_f,
    iv_diagnostics,
    sargan_test,
)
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
from .sensitivity import (
    ContourGrid,
    DMLSensitivityResult,
    SensitivityResult,
    SensitivityStats,
    adjusted_estimate,
    adjusted_se,
    adjusted_t,
    dml_sensitivity,
    dml_sensitivity_variation,
    ovb_bounds,
    ovb_contour_grid,
    ovb_partial_r2_bound,
    partial_f2,
    partial_r2,
    robustness_value,
    sensitivity_analysis,
    sensitivity_stats,
)
from .experiment import (
    ExperimentBalanceResult,
    ExperimentEffectResult,
    RandomizationDesign,
    RandomizationTestResult,
    block_randomization,
    cluster_randomization,
    complete_randomization,
    experiment_effect,
    randomization_balance,
    randomization_test,
    simple_randomization,
    stratified_randomization,
)
from .staggered import (
    BaconResult,
    StaggeredResult,
    SunAbrahamResult,
    callaway_santanna,
    goodman_bacon,
    sun_abraham,
)
from .synth import SyntheticControlResult, synthetic_control
from .sem import (
    PLSSEMResult,
    SEMResult,
    cbsem,
    path_analysis,
    plssem,
    sem_cb,
    sem_pls,
)

__all__ = [
    "OLS", "WLS", "ols", "wls",
    "IV2SLS", "IVResult", "FirstStageResults",
    "PanelOLS", "PanelResult",
    "twfe_did", "event_study", "pretrend_test",
    "did_imputation", "wooldridge_did", "did_multiplegt", "did_m",
    "stacked_did", "drdid", "drdid_panel", "ModernDIDResult",
    "callaway_santanna", "sun_abraham", "goodman_bacon",
    "StaggeredResult", "SunAbrahamResult", "BaconResult",
    "synthetic_control", "SyntheticControlResult",
    "pc_algorithm", "PCResult", "fisher_z_pvalue", "fisher_z_pvalues",
    "SEMResult", "PLSSEMResult", "cbsem", "plssem", "sem_cb", "sem_pls",
    "path_analysis",
    "CausalForest", "LinearMomentForest",
    "fit_logit", "fit_probit", "propensity_score", "ps_weights",
    "standardized_mean_differences", "ipw", "aipw",
    "nearest_neighbor_match", "PropensityScoreResult", "EffectResult",
    "AIPWResult", "MatchResult",
    "rdbwselect", "rdrobust", "BandwidthResult", "RDResult",
    "partial_r2", "partial_f2", "robustness_value",
    "adjusted_estimate", "adjusted_se", "adjusted_t",
    "sensitivity_stats", "ovb_partial_r2_bound", "ovb_bounds",
    "sensitivity_analysis", "ovb_contour_grid",
    "dml_sensitivity", "dml_sensitivity_variation",
    "SensitivityStats", "SensitivityResult", "ContourGrid",
    "DMLSensitivityResult",
    "interaction_test", "subgroup_effects", "cate_summary",
    "gates", "blp",
    "InteractionTestResult", "SubgroupResult", "CATESummary",
    "GATESResult", "BLPResult",
    "placebo_test", "negative_control_test", "permutation_pvalue",
    "PlaceboResult", "NegativeControlResult",
    "first_stage_f", "effective_f_test", "ar_test", "ar_confidence_set",
    "sargan_test", "direct_effect_sensitivity", "iv_diagnostics",
    "dml_iv_diagnostics", "dml_iv_sensitivity",
    "FirstStageFResult", "EffectiveFResult", "ARTestResult",
    "ARConfidenceSet", "SarganResult", "DirectEffectSensitivity",
    "IVDiagnosticsResult", "DMLIVDiagnostics", "DMLIVSensitivityResult",
    "did_pretrend_sensitivity", "did_placebo_time", "did_placebo_unit",
    "rd_density_test", "rd_balance_test", "rd_placebo_test", "rd_sensitivity",
    "matched_sample_data", "to_semopy_data", "to_lavaan_csv",
    "DIDPretrendSensitivity", "RDDensityResult", "RDDesignRow",
    "RDDesignDiagnostics",
    "simple_randomization", "complete_randomization",
    "stratified_randomization", "block_randomization",
    "cluster_randomization", "randomization_balance",
    "randomization_test", "experiment_effect",
    "RandomizationDesign", "ExperimentBalanceResult",
    "RandomizationTestResult", "ExperimentEffectResult",
    "vif", "condition_number", "design_diagnostics", "DesignDiagnostics",
    "balance_table", "overlap_diagnostics", "OverlapResult",
    "as_arrays", "to_dataframe", "to_result_dict", "ExternalResult",
    "from_statsmodels_result", "from_linearmodels_result", "from_statspai_result",
    "to_external_result", "to_statspai_result",
    "CallableEstimator", "adapt_external_estimator", "normalize_external_output",
    "register_causal_estimator", "unregister_causal_estimator",
    "list_causal_estimators", "describe_causal_estimator",
    "get_causal_estimator", "fit_causal_estimator", "CAUSAL_ESTIMATOR_REGISTRY",
    "CAPABILITY_REGISTRY", "ALIASES", "list_capabilities",
    "get_capability", "capability_matrix",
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