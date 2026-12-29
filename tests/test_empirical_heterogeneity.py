import numpy as np
import pytest

from tbci.empirical import (
    aipw,
    blp,
    cate_summary,
    gates,
    get_capability,
    interaction_test,
    is_unsupported,
    subgroup_effects,
)


def _data():
    rng = np.random.default_rng(20241229)
    n = 400
    m1 = rng.normal(size=n)
    m2 = rng.normal(size=n)
    z = rng.normal(size=n)
    propensity = 1.0 / (1.0 + np.exp(-(0.1 + 0.4 * m1 - 0.3 * m2 + 0.2 * z)))
    d = rng.binomial(1, propensity).astype(np.float64)
    y = (
        1.0 + 1.5 * d + 0.5 * m1 - 0.4 * m2 + 0.3 * z
        + 0.8 * d * m1 - 0.5 * d * m2 + rng.normal(scale=1.2, size=n)
    )
    groups = np.where(m1 < -0.4, "low", np.where(m1 > 0.4, "high", "mid"))
    effects = 0.4 * m1 - 0.7 * m2 + 0.8 * d + rng.normal(scale=0.5, size=n)
    scores = 0.8 + 0.5 * effects + rng.normal(scale=0.9, size=n)
    return y, d, m1, m2, z, groups, effects, scores


def test_interaction_test_matches_statsmodels_reference():
    y, d, m1, m2, z, _, _, _ = _data()
    result = interaction_test(
        y, d, np.column_stack([m1, m2]), z,
        moderator_names=["m1", "m2"], covariate_names=["z"],
        cov_type="HC1", use_t=True,
    )
    expected_params = np.array([
        1.0528307961685286, 1.434781465931187, 0.5439496884899144,
        -0.28053456304710306, 0.37452879432348646, 0.837928238865224,
        -0.7838401806869428,
    ])
    expected_bse = np.array([
        0.09144017737607092, 0.13406272886716902, 0.08328314902215161,
        0.09753172216773907, 0.06426136815648537, 0.11739070528295756,
        0.1279405349869676,
    ])
    expected_p = np.array([
        1.2436546120424854e-26, 1.2512271360198064e-23,
        2.0202006098988502e-10, 0.004242325513779811,
        1.168613662893431e-08, 4.606859716875153e-12,
        2.181974176969727e-09,
    ])
    np.testing.assert_allclose(result.model.params, expected_params, rtol=1e-12)
    np.testing.assert_allclose(result.model.std_errors, expected_bse, rtol=1e-12)
    np.testing.assert_allclose(result.model.pvalues, expected_p, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(result.joint.stat, 41.040195446311046, rtol=1e-12)
    np.testing.assert_allclose(result.joint.pvalue, 6.507287426067409e-17, rtol=1e-12)
    assert result.joint.df == 2
    assert result.joint.df_denom == 393
    assert result.interaction_terms == ["treat_x_m1", "treat_x_m2"]
    assert result.terms[0]["moderator"] == "m1"
    assert result.terms[0]["estimate"] == pytest.approx(0.837928238865224)
    assert result.terms[0]["std_error"] == pytest.approx(0.11739070528295756)
    assert result.terms[1]["t_stat"] == pytest.approx(-6.1265976476242425)
    assert result.terms[1]["ci_lower"] == pytest.approx(-1.035373654072741)
    payload = result.as_dict()
    assert payload["joint_df"] == 2
    assert payload["base_estimate"] == pytest.approx(1.434781465931187)


def test_interaction_test_validation_and_optional_covariates():
    y, d, m1, m2, z, _, _, _ = _data()
    result = interaction_test(y, d, m1)
    assert result.model.nobs == 400
    assert result.moderator_names == ["m1"]
    assert result.interaction_terms == ["treat_x_m1"]
    with pytest.raises(ValueError):
        interaction_test(y, d, np.column_stack([m1, m2]), moderator_names=["m1"])
    with pytest.raises(ValueError):
        interaction_test(y, d, np.column_stack([m1, m1]), moderator_names=["same", "same"])
    with pytest.raises(ValueError):
        interaction_test(y, d, m1, z, moderator_names=["treat_x_m1"], covariate_names=["treat_x_m1"])
    with pytest.raises(ValueError):
        interaction_test(y, d, m1, cov_type="cluster")
    with pytest.raises(ValueError):
        interaction_test(y[:-1], d, m1)


def test_subgroup_effects_match_statsmodels_reference():
    y, d, _, _, z, groups, _, _ = _data()
    result = subgroup_effects(y, d, groups, z, cov_type="HC1", use_t=True)
    assert result.groups == ["high", "low", "mid"]
    expected_estimates = np.array([
        2.555966230023987, 0.8484532277848409, 1.8521187877758782,
    ])
    expected_se = np.array([
        0.264059765418802, 0.28989501686967767, 0.2958007625662456,
    ])
    expected_p = np.array([
        5.2458736730459344e-20, 0.0036251629532769313,
        1.0055168636541447e-09,
    ])
    estimates = np.asarray([row["estimate"] for row in result.rows])
    se = np.asarray([row["std_error"] for row in result.rows])
    pvalues = np.asarray([row["p_value"] for row in result.rows])
    np.testing.assert_allclose(estimates, expected_estimates, rtol=1e-12)
    np.testing.assert_allclose(se, expected_se, rtol=1e-12)
    np.testing.assert_allclose(pvalues, expected_p, rtol=1e-12, atol=1e-24)
    assert [row["nobs"] for row in result.rows] == [152, 124, 124]
    assert [row["n_treated"] for row in result.rows] == [94, 51, 62]
    assert [row["n_control"] for row in result.rows] == [58, 73, 62]
    np.testing.assert_allclose(result.homogeneity.stat, 9.500354908971593, rtol=1e-12)
    np.testing.assert_allclose(result.homogeneity.pvalue, 9.357613213402772e-05, rtol=1e-12)
    assert result.homogeneity.df == 2
    assert result.homogeneity.df_denom == 391
    assert result.rows[0]["ci_lower"] == pytest.approx(2.0368116129129175)
    assert result.as_dict()["homogeneity_pvalue"] == pytest.approx(result.homogeneity.pvalue)


def test_subgroup_effects_single_group_and_numeric_labels():
    y, d, m1, _, _, _, _, _ = _data()
    numeric_groups = np.where(m1 > 0.0, 2, 1)
    result = subgroup_effects(y, d, numeric_groups)
    assert result.groups == ["1", "2"]
    assert result.homogeneity is not None
    assert all(row["n_treated"] > 0 and row["n_control"] > 0 for row in result.rows)
    single = subgroup_effects(y, d, np.ones(y.shape[0], dtype=int))
    assert single.groups == ["1"]
    assert single.homogeneity is None
    assert single.as_dict()["homogeneity_pvalue"] is None


def test_subgroup_effects_validation():
    y, d, m1, _, _, groups, _, _ = _data()
    with pytest.raises(ValueError):
        subgroup_effects(y, 2.0 * d, groups)
    no_control = np.where(d > 0.0, "treated_only", groups)
    with pytest.raises(ValueError):
        subgroup_effects(y, d, no_control)
    tiny_groups = np.where(np.arange(y.shape[0]) < 2, "tiny", groups)
    with pytest.raises(ValueError):
        subgroup_effects(y, d, tiny_groups)
    with pytest.raises(ValueError):
        subgroup_effects(y, d, groups, cov_type="cluster")
    with pytest.raises(ValueError):
        subgroup_effects(y[:-1], d, groups)


def test_cate_summary_matches_r_reference():
    _, _, _, _, _, groups, effects, _ = _data()
    result = cate_summary(effects, groups)
    expected = {
        "mean": 0.3866121423572423,
        "std": 1.084072648336771,
        "min": -2.4719802184682043,
        "q05": -1.4852244255592448,
        "q25": -0.3029592059247846,
        "median": 0.3766026706779469,
        "q75": 1.1076721786776678,
        "q95": 2.159159539203676,
        "max": 4.034687308865422,
        "share_positive": 0.64,
        "nobs": 400,
    }
    for key, value in expected.items():
        assert result.overall[key] == pytest.approx(value)
    assert [row["group"] for row in result.groups] == ["high", "low", "mid"]
    assert result.groups[0]["nobs"] == 152
    assert result.groups[0]["mean"] == pytest.approx(0.8563972528628414)
    assert result.groups[0]["median"] == pytest.approx(0.855016045407726)
    assert result.groups[1]["share_positive"] == pytest.approx(64.0 / 124.0)
    assert result.as_dict()["overall"]["mean"] == pytest.approx(expected["mean"])
    plain = cate_summary(effects)
    assert plain.groups == []
    assert plain.nobs == 400
    with pytest.raises(ValueError):
        cate_summary(effects, groups[:-1])


def test_gates_provided_scores_match_r_reference():
    _, _, _, _, _, _, effects, scores = _data()
    result = gates(None, None, effects, scores=scores, n_groups=4, use_t=True)
    expected_means = [0.30537189951965055, 0.7467980047304575,
                      1.3003766586653842, 1.7100174861851842]
    expected_se = [0.09421065820349234, 0.09518631726283037,
                   0.08118291004812882, 0.08955058238163478]
    expected_ci_lower = [0.11843751449216214, 0.5579277004584617,
                         1.1392921523687676, 1.5323297025991038]
    np.testing.assert_allclose([row["estimate"] for row in result.rows], expected_means, rtol=1e-12)
    np.testing.assert_allclose([row["std_error"] for row in result.rows], expected_se, rtol=1e-12)
    np.testing.assert_allclose([row["ci_lower"] for row in result.rows], expected_ci_lower, rtol=1e-12)
    assert [row["nobs"] for row in result.rows] == [100, 100, 100, 100]
    assert result.rows[0]["p_value"] == pytest.approx(0.001621071654481592)
    assert result.rows[2]["t_stat"] == pytest.approx(16.01786210785575)
    assert result.overall_ate == pytest.approx(1.0156410122751691)
    assert result.overall_se == pytest.approx(0.052279200786615035)
    assert result.homogeneity.stat == pytest.approx(46.70271539911187)
    assert result.homogeneity.pvalue == pytest.approx(7.32717677896011e-26)
    assert result.homogeneity.df == 3
    assert result.homogeneity.df_denom == 396
    assert result.score_source == "provided"
    assert result.as_dict()["n_groups"] == 4


def test_gates_unequal_groups_and_validation():
    effects = np.arange(10, dtype=np.float64)
    scores = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 100], dtype=np.float64)
    result = gates(None, None, effects, scores=scores, n_groups=3)
    assert [row["nobs"] for row in result.rows] == [4, 3, 3]
    np.testing.assert_allclose([row["estimate"] for row in result.rows],
                               [1.5, 5.0, 115.0 / 3.0])
    with pytest.raises(ValueError):
        gates(None, None, effects, scores=scores[:-1])
    with pytest.raises(ValueError):
        gates(None, None, effects)
    with pytest.raises(ValueError):
        gates(None, None, effects, scores=scores, n_groups=1)
    with pytest.raises(ValueError):
        gates(None, None, effects[:5], scores=scores[:5], n_groups=3)
    with pytest.raises(ValueError):
        gates(None, None, effects, scores=scores, n_groups=6)


def test_gates_aipw_pipeline_and_unsupported():
    y, d, m1, m2, z, _, effects, _ = _data()
    covariates = np.column_stack([m1, m2, z])
    score_result = aipw(
        y, d, covariates, estimand="ATE", cross_fit=True, n_folds=5,
        seed=42, trim=0.01, outcome_model="linear", ps_model="logit",
    )
    result = gates(
        y, d, effects, covariates=covariates, n_groups=4, cross_fit=True,
        n_folds=5, seed=42, trim=0.01, outcome_model="linear",
        ps_model="logit", use_t=True,
    )
    assert result.score_source == "aipw"
    assert result.overall_ate == pytest.approx(score_result.estimate)
    assert result.overall_se == pytest.approx(score_result.se)
    assert sum(row["nobs"] for row in result.rows) == 400
    assert result.rows[0]["estimate"] < result.rows[-1]["estimate"]
    refused = gates(
        y, d, effects, covariates=covariates, outcome_model="unknown_model",
    )
    assert is_unsupported(refused)


def test_blp_matches_r_reference():
    _, _, _, _, _, _, effects, scores = _data()
    result = blp(None, None, effects, scores=scores, cov_type="HC1", use_t=True)
    assert result.intercept == pytest.approx(1.0156410122751693)
    assert result.slope == pytest.approx(0.520977484045337)
    assert result.intercept_se == pytest.approx(0.04405161132805283)
    assert result.slope_se == pytest.approx(0.03825803269218545)
    assert result.intercept_t == pytest.approx(23.055706287601595)
    assert result.slope_t == pytest.approx(13.617466643854671)
    assert result.intercept_pvalue == pytest.approx(2.577991659364705e-75)
    assert result.slope_pvalue == pytest.approx(6.201473962853727e-35)
    assert result.intercept_ci_lower == pytest.approx(0.9290380851259985)
    assert result.slope_ci_upper == pytest.approx(0.5961905697469715)
    assert result.slope_one_test.stat == pytest.approx(-12.520835031136029)
    assert result.slope_one_test.pvalue == pytest.approx(1.484163997048741e-30)
    assert result.nobs == 400
    assert result.cov_type == "hc1"
    assert result.as_dict()["slope"] == pytest.approx(result.slope)


def test_blp_aipw_pipeline_and_validation():
    y, d, m1, m2, z, _, effects, _ = _data()
    covariates = np.column_stack([m1, m2, z])
    score_result = aipw(
        y, d, covariates, estimand="ATE", cross_fit=True, n_folds=5,
        seed=42, trim=0.01, outcome_model="linear", ps_model="logit",
    )
    result = blp(
        y, d, effects, covariates=covariates, cross_fit=True, n_folds=5,
        seed=42, trim=0.01, outcome_model="linear", ps_model="logit",
    )
    ref = blp(None, None, effects, scores=score_result.psi, cov_type="HC1", use_t=True)
    assert result.score_source == "aipw"
    assert result.intercept == pytest.approx(score_result.estimate)
    assert result.slope == pytest.approx(ref.slope)
    assert result.slope_se == pytest.approx(ref.slope_se)
    with pytest.raises(ValueError):
        blp(None, None, np.ones(effects.shape[0]), scores=score_result.psi)
    with pytest.raises(ValueError):
        blp(None, None, effects)
    with pytest.raises(ValueError):
        blp(None, None, effects[:2], scores=score_result.psi[:2])
    with pytest.raises(ValueError):
        blp(None, None, effects, scores=score_result.psi, cov_type="cluster")
    refused = blp(
        y, d, effects, covariates=covariates, outcome_model="unknown_model",
    )
    assert is_unsupported(refused)
    normal = blp(None, None, effects, scores=score_result.psi, use_t=False)
    assert normal.slope_zero_test.dist == "normal"
    assert normal.slope_pvalue == pytest.approx(normal.slope_zero_test.pvalue)
    assert normal.intercept_ci_lower < normal.intercept < normal.intercept_ci_upper


def test_heterogeneity_capability_registered():
    capability = get_capability("heterogeneity")
    assert capability["module"] == "tbci.empirical.heterogeneity"
    assert "gates" in capability["entry_points"]
    assert "blp" in capability["entry_points"]
    assert "subgroup_effects" in capability["entry_points"]
    assert "interaction_test" in capability["entry_points"]
    assert "cate_summary" in capability["entry_points"]
