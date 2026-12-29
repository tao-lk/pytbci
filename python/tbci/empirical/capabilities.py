"""Capability registry for the pure NumPy empirical subpackage.

Each entry records what an estimator supports, the options that are refused
with ``UnsupportedOperation``, and the standalone API that exposes the
capability. The registry is descriptive metadata only; it is never consulted
by the numerical code, so it cannot change an estimate.
"""

from __future__ import annotations

from copy import deepcopy


CAPABILITY_REGISTRY = {
    "ols": {
        "module": "tbci.empirical.ols",
        "entry_points": ["OLS", "WLS", "ols", "wls"],
        "supported": ["HC0-HC3", "one-way cluster", "two-way cluster"],
        "refused": ["kernel covariance", "Driscoll-Kraay covariance"],
    },
    "iv": {
        "module": "tbci.empirical.iv",
        "entry_points": ["IV2SLS"],
        "supported": ["2SLS", "pinv and qr solvers", "homoskedastic and robust covariance", "clustered covariance", "first-stage diagnostics"],
        "refused": ["kernel covariance", "Driscoll-Kraay covariance"],
    },
    "panel": {
        "module": "tbci.empirical.panel",
        "entry_points": ["PanelOLS"],
        "supported": ["balanced and unbalanced panels", "entity and time effects", "robust and clustered covariance", "Driscoll-Kraay covariance", "entity autocovariance"],
        "refused": ["unsupported covariance kernels"],
    },
    "did": {
        "module": "tbci.empirical.did_modern",
        "entry_points": [
            "twfe_did", "event_study", "pretrend_test",
            "did_imputation", "wooldridge_did", "did_multiplegt", "did_m",
            "stacked_did", "drdid", "drdid_panel",
        ],
        "supported": [
            "twfe did", "event-study dummies", "pretrend wald test",
            "Borusyak-Jaravel-Spiess imputation did",
            "Wooldridge extended twfe",
            "de Chaisemartin-D'Haultfoeuille DID_M",
            "Cengiz et al stacked did",
            "Sant'Anna-Zhao doubly robust 2x2 panel did",
        ],
        "refused": [
            "unsupported weighting schemes",
            "repeated cross-section drdid",
        ],
    },
    "staggered": {
        "module": "tbci.empirical.staggered",
        "entry_points": ["callaway_santanna", "sun_abraham", "goodman_bacon"],
        "supported": [
            "unconditional callaway-santanna",
            "nevertreated and notyettreated controls",
            "universal and varying base periods",
            "sun-abraham interaction-weighted event study",
            "goodman-bacon balanced-panel decomposition",
            "single-dimensional unit clustering",
        ],
        "refused": [
            "callaway_santanna covariates or sampling weights",
            "repeated cross sections",
            "multiplier bootstrap bands",
            "unbalanced-panel estimators",
            "sun_abraham covariates or not-yet-treated controls",
            "sun_abraham multi-way clustering and ref_p other than -1",
            "goodman_bacon unbalanced panels and drop_units",
        ],
    },
    "synthetic_control": {
        "module": "tbci.empirical.synth",
        "entry_points": ["synthetic_control"],
        "supported": [
            "abadie-diamond-hainmueller predictor weights",
            "equal, regression and nested v methods",
            "pure numpy simplex least squares",
            "pure numpy nelder-mead outer search",
            "in-space placebo inference",
            "leave-one-donor-out refits",
        ],
        "refused": [
            "perfect_fit other than legacy",
            "optimizers other than Nelder-Mead",
            "fewer than two pre periods or no post periods",
            "fewer than two donors for placebo or leave-one-out",
        ],
    },
    "causal_discovery": {
        "module": "tbci.empirical.discovery",
        "entry_points": ["pc_algorithm", "fisher_z_pvalue", "fisher_z_pvalues"],
        "supported": ["gaussian fisher-z conditional independence", "rust fisher-z batch kernel", "rust pc-stable skeleton search", "collider orientation", "meek r1-r4", "forbidden and required background edges"],
        "refused": ["non-fisherz ci tests", "collider conflict modes other than first", "singular or non-numeric inputs"],
    },
    "sem": {
        "module": "tbci.empirical.sem",
        "entry_points": ["cbsem", "plssem", "sem_cb", "sem_pls", "path_analysis"],
        "supported": [
            "lavaan-style latent and path syntax",
            "normal-theory maximum likelihood",
            "standard and sandwich standard errors",
            "mean structures and defined indirect effects",
            "fit indices, standardized estimates and factor scores",
            "PLS Mode A reflective and Mode B formative blocks",
            "path, centroid and factorial inner weighting",
            "AVE, composite reliability, Cronbach alpha, HTMT and cross-loadings",
            "bootstrap standard errors and percentile intervals",
        ],
        "refused": ["multiple groups", "categorical indicators", "FIML missing data"],
    },
    "measurement_error": {
        "module": "tbci.empirical.measurement_error",
        "entry_points": [
            "reliability_ratio", "attenuation_correct", "regression_calibration",
            "measurement_error_iv", "pool_rubin", "multiple_imputation",
            "validation_debias_mean", "validation_debias_ols",
            "measurement_error_sensitivity",
        ],
        "supported": [
            "repeated-measure reliability with one-way random effects ANOVA",
            "classical attenuation correction with delta-method covariance",
            "regression calibration against R mecor delta-method convention",
            "two-measure instrumental-variable correction",
            "Rubin pooling with Barnard-Rubin degrees of freedom",
            "parametric multiple imputation from a validation sample",
            "prediction-powered mean and OLS debiasing with PPI++ tuning",
            "sensitivity grid for unidentified reliability",
        ],
        "refused": [
            "reliability outside the interval (0, 1]",
            "validation samples with too few observations for the calibration model",
            "prediction-powered inference with non-finite inputs",
        ],
    },
    "causal_forest": {
        "module": "tbci.empirical.forest",
        "entry_points": ["CausalForest", "LinearMomentForest"],
        "supported": [
            "honest subsampled trees",
            "moment-loss gradient and hessian splitting",
            "cross-fitted linear local centering",
            "supplied orthogonalized residual scores",
            "binary or continuous treatment",
            "forest variance estimate",
        ],
        "refused": [
            "outcome models other than linear",
            "logistic propensity on non-binary treatment",
            "linear moment design with more than twenty covariates",
            "samples too small for the requested leaf size",
        ],
    },
    "metalearners": {
        "module": "tbci.empirical.metalearners",
        "entry_points": ["TLearner", "SLearner", "XLearner", "DRLearner"],
        "supported": ["binary treatment", "single-dimensional outcome", "repeated cross-fitting with mean or median nuisance aggregation", "propensity trimming"],
        "refused": ["multi-arm treatment", "continuous treatment", "multi-dimensional outcomes"],
    },
    "dml": {
        "module": "tbci.empirical.dml",
        "entry_points": ["DoubleMLPLR", "DoubleMLIRM", "DoubleMLPLIV", "DoubleMLIIVM"],
        "supported": ["folded cross-fitting", "linear, logistic and ensemble learners", "analytic scores"],
        "refused": ["unsupported scores and learners"],
    },
    "sensitivity": {
        "module": "tbci.empirical.sensitivity",
        "entry_points": [
            "partial_r2", "partial_f2", "robustness_value",
            "adjusted_estimate", "adjusted_se", "adjusted_t",
            "sensitivity_stats", "ovb_partial_r2_bound", "ovb_bounds",
            "sensitivity_analysis", "ovb_contour_grid",
            "dml_sensitivity", "dml_sensitivity_variation",
        ],
        "supported": [
            "cinelli-hazlett partial r2 sensitivity for classical OLS",
            "benchmark covariate bounds and contour grids",
            "double machine learning sensitivity bounds for PLR and IRM",
            "robustness values RV and RVa with multi-repetition aggregation",
        ],
        "refused": [
            "2SLS exclusion restriction sensitivity under the OVB label",
            "robust or clustered OLS covariance adjustments",
            "weighted least squares sensitivity bounds",
            "DML sensitivity for PLIV and IIVM",
        ],
    },
    "design_diagnostics": {
        "module": "tbci.empirical.design_diagnostics",
        "entry_points": [
            "did_pretrend_sensitivity", "did_placebo_time", "did_placebo_unit",
            "rd_density_test", "rd_balance_test", "rd_placebo_test",
            "rd_sensitivity", "matched_sample_data", "to_semopy_data",
            "to_lavaan_csv",
        ],
        "supported": [
            "TWFE event-study pre-trend tests, linear extrapolation and drop-one-period sensitivity",
            "DID pseudo-time and pseudo-unit placebo tests with clustered TWFE",
            "local binomial running-variable symmetry diagnostic",
            "RD covariate balance, placebo cutoffs, bandwidth and donut grids",
            "matching pair ids, control pair ids, matched mask and normalized ATT weights",
            "matched-sample export to semopy DataFrame and lavaan CSV",
        ],
        "refused": [
            "RD balance or placebo cutoffs equal to the true cutoff",
            "density diagnostic inside an empty bandwidth window",
            "matching export from a non-MatchResult object",
        ],
    },
    "iv_diagnostics": {
        "module": "tbci.empirical.iv_diagnostics",
        "entry_points": [
            "first_stage_f", "effective_f_test", "ar_test",
            "ar_confidence_set", "sargan_test", "direct_effect_sensitivity",
            "iv_diagnostics", "dml_iv_diagnostics", "dml_iv_sensitivity",
        ],
        "supported": [
            "classical and HC1 first-stage F tests",
            "Olea-Pflueger HC0, HC1 and classical effective F",
            "nonrobust F and HC1 chi-squared Anderson-Rubin tests",
            "analytic and grid-inverted weak-IV robust confidence sets",
            "classical and HC1 Sargan overidentification tests",
            "single-instrument direct-effect sensitivity",
            "DML-IV fold, leave-one-fold-out, nuisance and learner diagnostics",
        ],
        "refused": [
            "cluster-robust effective F",
            "Sargan test in exactly identified models",
            "direct-effect sensitivity with multiple instruments in scalar delta form",
        ],
    },
    "placebo": {
        "module": "tbci.empirical.placebo",
        "entry_points": [
            "placebo_test", "negative_control_test", "permutation_pvalue",
        ],
        "supported": [
            "unit permutation and exact binary permutation placebo tests",
            "cluster permutation preserving cluster treatment assignment",
            "pseudo-time rotation and pseudo-unit block reassignment",
            "negative control outcome tests with HC1 inference",
            "two-sided, greater and less permutation p-values",
        ],
        "refused": [
            "cluster permutation with treatment varying inside clusters",
            "pseudo-unit reassignment without equal-length entity blocks",
            "exact enumeration above max_exact",
        ],
    },
    "heterogeneity": {
        "module": "tbci.empirical.heterogeneity",
        "entry_points": [
            "interaction_test", "subgroup_effects", "cate_summary",
            "gates", "blp",
        ],
        "supported": [
            "treatment by moderator interaction tests with robust covariance",
            "subgroup treatment effects and joint homogeneity tests",
            "cate distribution summaries overall and by group",
            "gates from sorted cate predictions and aipw pseudo-outcomes",
            "best linear predictor calibration of cate predictions",
        ],
        "refused": [
            "subgroup estimates in groups without both treatment arms",
            "clustered covariance in interaction and subgroup regressions",
            "gates or blp without scores or covariates for pseudo-outcomes",
        ],
    },
    "rd": {
        "module": "tbci.empirical.rd",
        "entry_points": ["rdrobust", "rdbwselect"],
        "supported": ["sharp and fuzzy rd", "local polynomial", "bias-corrected inference", "robust bandwidth selection"],
        "refused": ["unsupported kernel and bandwidth configurations"],
    },
    "matching": {
        "module": "tbci.empirical.matching",
        "entry_points": ["propensity_score", "ipw", "aipw", "nearest_neighbor_match"],
        "supported": ["logit and probit propensity", "linear, logit, probit and poisson outcome models", "cross-fitting", "trimming"],
        "refused": ["unknown nuisance models"],
    },
    "experiment": {
        "module": "tbci.empirical.experiment",
        "entry_points": [
            "simple_randomization", "complete_randomization",
            "stratified_randomization", "block_randomization",
            "cluster_randomization", "randomization_balance",
            "randomization_test", "experiment_effect",
        ],
        "supported": [
            "simple, complete, stratified, block and cluster randomization",
            "stratified cluster randomization with clusters nested in strata",
            "normalized differences, Welch and pooled t tests and omnibus F balance diagnostics",
            "complete, stratified and cluster randomization inference",
            "difference-in-means effect with Welch standard error and t inference",
        ],
        "refused": [
            "exact enumeration outside complete randomization",
            "clusters spanning multiple strata",
            "nonbinary treatment in experimental designs and inference",
        ],
    },
    "interop": {
        "module": "tbci.empirical.interop",
        "entry_points": [
            "as_arrays", "to_dataframe", "to_result_dict",
            "from_statsmodels_result", "from_linearmodels_result",
            "from_statspai_result", "to_external_result", "to_statspai_result",
        ],
        "supported": ["duck-typed data conversion", "external result import", "scalar result export"],
        "refused": [],
    },
}

ALIASES = {
    "scm": "synthetic_control",
    "pc": "causal_discovery",
    "meta": "metalearners",
    "synth": "synthetic_control",
}


def list_capabilities():
    """Return a deep copy of the support registry keyed by capability."""
    return deepcopy(CAPABILITY_REGISTRY)


def get_capability(name):
    """Return one registry entry or raise KeyError for an unknown name."""
    key = ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    if key not in CAPABILITY_REGISTRY:
        raise KeyError("unknown capability %r" % name)
    return deepcopy(CAPABILITY_REGISTRY[key])


def capability_matrix():
    """Return registry rows as a list of dictionaries for reporting."""
    rows = []
    for name, entry in CAPABILITY_REGISTRY.items():
        rows.append({
            "capability": name,
            "module": entry["module"],
            "entry_points": list(entry["entry_points"]),
            "supported": list(entry["supported"]),
            "refused": list(entry["refused"]),
        })
    return rows


__all__ = [
    "CAPABILITY_REGISTRY",
    "ALIASES",
    "list_capabilities",
    "get_capability",
    "capability_matrix",
]