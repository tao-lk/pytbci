"""Tests for measurement-error correction, validation debiasing and Rubin pooling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tbci.empirical import (
    CAPABILITY_REGISTRY,
    OLS,
    MeasurementErrorResult,
    MeasurementErrorSensitivityResult,
    ReliabilityResult,
    RubinResult,
    UnsupportedOperation,
    attenuation_correct,
    capability_matrix,
    measurement_error_iv,
    measurement_error_sensitivity,
    multiple_imputation,
    pool_rubin,
    regression_calibration,
    reliability_ratio,
    validation_debias_mean,
    validation_debias_ols,
)

ROOT = Path(__file__).resolve().parents[1]


def _fixture():
    return np.genfromtxt(
        ROOT / "parity" / "data" / "measurement_error_fixture.csv",
        delimiter=",",
        names=True,
        dtype=np.float64,
    )


def _ppi_fixture(n_labeled=90):
    raw = np.genfromtxt(
        ROOT / "parity" / "data" / "measurement_error_ppi_fixture.csv",
        delimiter=",",
        names=True,
        dtype=np.float64,
    )
    return (
        raw["x"][:n_labeled],
        raw["y"][:n_labeled],
        raw["yhat"][:n_labeled],
        raw["x"][n_labeled:],
        raw["yhat"][n_labeled:],
    )


def _r_reference():
    with (ROOT / "parity" / "measurement_error_reference.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def _ppi_reference():
    path = ROOT / "parity" / "measurement_error_statspai_reference.json"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def test_measurement_error_exports_and_capability():
    assert "measurement_error" in CAPABILITY_REGISTRY
    matrix = capability_matrix()
    assert any(entry["capability"] == "measurement_error" for entry in matrix)
    assert MeasurementErrorResult is not None
    assert ReliabilityResult is not None
    assert RubinResult is not None
    assert MeasurementErrorSensitivityResult is not None


def test_reliability_ratio_matches_psych_icc():
    data = _fixture()
    reps = np.column_stack([data["rep1"], data["rep2"], data["rep3"], data["rep4"]])
    result = reliability_ratio(reps)
    ref = _r_reference()["reliability"]["icc"]
    assert isinstance(result, ReliabilityResult)
    assert np.isclose(result.reliability_single, ref["Single_raters_absolute"]["ICC"],
                      atol=1e-12, rtol=1e-12)
    assert np.isclose(result.reliability_average, ref["Average_raters_absolute"]["ICC"],
                      atol=1e-12, rtol=1e-12)
    assert result.n_obs == 260
    assert result.n_replicates == 4
    assert result.single == result.reliability_single
    assert result.average == result.reliability_average
    payload = result.as_dict()
    assert payload["method"] == "anova"
    assert payload["variance_true"] > 0


def test_reliability_ratio_two_replicates_and_errors():
    rng = np.random.default_rng(5)
    latent = rng.normal(size=80)
    pair = (latent + rng.normal(scale=0.2, size=80),
            latent + rng.normal(scale=0.3, size=80))
    result = reliability_ratio(pair)
    assert 0.0 < result.reliability_single <= 1.0
    assert 0.0 < result.reliability_average <= 1.0
    with pytest.raises(ValueError):
        reliability_ratio(np.ones((5, 1)))
    with pytest.raises(ValueError):
        reliability_ratio(np.ones((1, 3)))
    with pytest.raises(ValueError):
        reliability_ratio(np.ones((3, 2)), method="correlation")
    with pytest.raises(ValueError):
        reliability_ratio(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_attenuation_correct_scalar_and_result_paths():
    x = np.array([100.0, 105.0, 110.0])
    corr = attenuation_correct(np.array([1.2]), 0.75, se=np.array([0.1]), names=["x"])
    assert isinstance(corr, MeasurementErrorResult)
    assert np.isclose(corr.params[0], 1.6)
    assert np.isclose(corr.std_errors[0], 0.1 / 0.75)
    ci = corr.conf_int(0.95)
    assert ci.shape == (1, 2)
    assert "ATTENUATION" in corr.summary()

    rng = np.random.default_rng(3)
    w = rng.normal(size=120)
    y = 2.0 * w + rng.normal(size=120)
    base = OLS(y, np.column_stack([np.ones(120), w]),
               add_constant=False, missing="raise").fit(cov_type="nonrobust")
    corrected = attenuation_correct(base, 0.8)
    assert corrected.names == base.names
    assert np.allclose(corrected.params, base.params / 0.8)
    assert corrected.df_resid == base.df_resid
    assert corrected.reliability[0] == pytest.approx(0.8)

    with_rel_se = attenuation_correct(
        base, 0.8, reliability_se=0.04
    )
    expected_var = (base.std_errors[0] ** 2) / 0.8 ** 2
    added = (base.params[0] ** 2) * (0.04 ** 2) / (0.8 ** 4)
    assert with_rel_se.cov[0, 0] == pytest.approx(expected_var + added)

    with pytest.raises(ValueError):
        attenuation_correct(np.array([1.0]), 0.0, se=np.array([0.1]))
    with pytest.raises(ValueError):
        attenuation_correct(np.array([1.0]), 1.1, se=np.array([0.1]))
    with pytest.raises(ValueError):
        attenuation_correct(np.array([1.0]), 0.8)
    with pytest.raises(ValueError):
        attenuation_correct(base, 0.8, names=["a"])


def test_regression_calibration_internal_and_external_match_mecor():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    x = np.column_stack([data["x1"], data["x2"]])
    t = data["t"]
    valid = np.isfinite(t)
    internal = regression_calibration(y, w, x, true_exposure=t)
    external = regression_calibration(
        y, w, x,
        validation_proxy=w[valid],
        validation_true=t[valid],
        validation_covariates=x[valid],
    )
    ref = _r_reference()["regression_calibration"]["internal"]
    assert internal.params == pytest.approx(list(ref["coef"].values()), abs=1e-10)
    assert internal.std_errors == pytest.approx(list(ref["se"].values()), abs=3e-5)
    assert external.params == pytest.approx(internal.params, abs=1e-12)
    assert external.std_errors == pytest.approx(internal.std_errors, abs=1e-12)
    assert internal.uncorrected["params"] == pytest.approx(
        list(ref["uncorrected_coef"].values()), abs=1e-10
    )
    assert internal.uncorrected["std_errors"] == pytest.approx(
        list(ref["uncorrected_se"].values()), abs=1e-10
    )
    assert internal.names == ["const", "x", "c1", "c2"]
    assert internal.diagnostics["validation_mode"] == "internal"
    assert external.diagnostics["validation_mode"] == "external"
    assert internal.calibration["n_validation"] == 80
    assert "REGRESSION" in internal.summary()


def test_regression_calibration_simple_and_attenuation_match_mecor():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    t = data["t"]
    valid = np.isfinite(t)
    simple = regression_calibration(y, w, true_exposure=t)
    ref = _r_reference()["regression_calibration"]["simple"]
    assert simple.params == pytest.approx(list(ref["corrected_coef"].values()), abs=1e-10)
    assert simple.std_errors == pytest.approx(list(ref["corrected_se"].values()), abs=3e-5)
    assert simple.calibration["params"] == pytest.approx(
        list(ref["calibration_coef"].values()), abs=1e-12
    )
    att = attenuation_correct(
        np.array([simple.uncorrected["params"][1]]),
        float(simple.calibration["params"][1]),
        se=np.array([simple.uncorrected["std_errors"][1]]),
        reliability_se=np.array([simple.calibration["std_errors"][1]]),
        names=["x"],
    )
    assert att.params[0] == pytest.approx(ref["corrected_coef"]["t"], abs=1e-10)
    assert att.std_errors[0] == pytest.approx(ref["corrected_se"]["t"], abs=3e-5)


def test_regression_calibration_bootstrap_and_validation_errors():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    x = np.column_stack([data["x1"], data["x2"]])
    t = data["t"]
    delta = regression_calibration(y, w, x, true_exposure=t)
    boot = regression_calibration(
        y, w, x, true_exposure=t, cov_type="bootstrap", n_boot=20, random_state=11
    )
    assert boot.params == pytest.approx(delta.params, abs=1e-12)
    assert boot.cov.shape == (4, 4)
    assert np.all(np.isfinite(boot.cov))
    assert np.all(boot.std_errors > 0)
    assert boot.diagnostics["bootstrap_replications"] == 20
    assert boot.cov_type == "bootstrap"
    with pytest.raises(ValueError):
        regression_calibration(y, w, x, true_exposure=t, cov_type="wild")
    with pytest.raises(ValueError):
        regression_calibration(y, w, x, true_exposure=t, cov_type="bootstrap", n_boot=1)
    with pytest.raises(ValueError):
        regression_calibration(y, w, x)
    with pytest.raises(ValueError):
        regression_calibration(y, w, x, validation_proxy=w[:10])
    with pytest.raises(ValueError):
        regression_calibration(y, w, x, true_exposure=None, validation_mask=np.ones(len(y), dtype=bool))
    with pytest.raises(ValueError):
        regression_calibration(y, w, x, true_exposure=t, names=["bad"])


def test_regression_calibration_zero_slope_rejected():
    rng = np.random.default_rng(7)
    y = rng.normal(size=60)
    w = rng.normal(size=60)
    t = rng.normal(size=60)
    t[10:] = np.nan
    val = np.arange(10)
    w[val] = w[val] - w[val].mean()
    t[val] = 2.0
    with pytest.raises(ValueError):
        regression_calibration(y, w, true_exposure=t)


def test_measurement_error_iv_matches_ivreg_and_diagnostics():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    w2 = data["w2"]
    x = np.column_stack([data["x1"], data["x2"]])
    result = measurement_error_iv(y, w, w2, x, cov_type="robust")
    ref = _r_reference()["measurement_error_iv"]
    order = [0, 3, 1, 2]
    assert result.params[order] == pytest.approx(list(ref["coef"].values()), abs=1e-10)
    assert result.std_errors[order] == pytest.approx(list(ref["se_hc0"].values()), abs=1e-10)
    assert result.names == ["const", "c1", "c2", "x"]
    idx = result.names.index("x")
    assert np.isfinite(result.implied_attenuation)
    assert result.naive_ols.params[1] < result.params[idx]
    assert result.diagnostics["measurement_error"]["implied_attenuation"] == pytest.approx(
        result.implied_attenuation
    )
    assert "measurement_error_iv".upper() in result.summary()
    clustered = measurement_error_iv(
        y, w, w2, x, cov_type="clustered", clusters=np.arange(len(y)) % 13
    )
    assert np.all(clustered.std_errors > 0)
    with pytest.raises(ValueError):
        measurement_error_iv(y, w, w2, x, names=["const"])
    with pytest.raises(ValueError):
        measurement_error_iv(y, w, w2[:10], x)


def test_pool_rubin_matches_mice_finite_and_unlimited_df():
    q = np.array([1.0, 1.1, 0.95, 1.05, 0.98])
    u = np.array([0.04, 0.045, 0.038, 0.042, 0.041])
    ref = _r_reference()["rubin"]
    finite = pool_rubin(q, variances=u, complete_df=98, names=["q"])
    unlimited = pool_rubin(q, std_errors=np.sqrt(u), names=["q"])
    for result, key in ((finite, "finite_df"), (unlimited, "unlimited_df")):
        expected = ref[key]
        assert isinstance(result, RubinResult)
        assert result.params[0] == pytest.approx(expected["qbar"], abs=1e-12)
        assert result.within_var[0] == pytest.approx(expected["ubar"], abs=1e-12)
        assert result.between_var[0] == pytest.approx(expected["b"], abs=1e-12)
        assert result.total_var[0] == pytest.approx(expected["t"], abs=1e-12)
        assert result.df[0] == pytest.approx(expected["df"], abs=1e-10)
        assert result.relative_increase[0] == pytest.approx(expected["r"], abs=1e-12)
        assert result.fraction_missing[0] == pytest.approx(expected["fmi"], abs=1e-12)
        assert result.std_errors[0] == pytest.approx(np.sqrt(expected["t"]), abs=1e-12)
        assert np.all(np.isfinite(result.pvalues))
        ci = result.conf_int(0.95)
        assert ci.shape == (1, 2)
        assert ci[0, 0] < result.params[0] < ci[0, 1]
        assert "RUBIN" in result.summary()
    assert finite.complete_df == 98
    assert unlimited.complete_df is None

    rng = np.random.default_rng(12)
    estimates = np.column_stack([rng.normal(1.0, 0.1, size=5),
                                 rng.normal(-0.5, 0.1, size=5)])
    variances = np.full((5, 2), 0.04)
    pooled = pool_rubin(estimates, variances=variances, names=["a", "b"], nobs=100)
    assert pooled.nobs == 100
    assert pooled.params.shape == (2,)
    with pytest.raises(ValueError):
        pool_rubin(q[:1], variances=u[:1])
    with pytest.raises(ValueError):
        pool_rubin(q, variances=u, std_errors=np.sqrt(u))
    with pytest.raises(ValueError):
        pool_rubin(q, variances=u[:-1])
    with pytest.raises(ValueError):
        pool_rubin(q, variances=-u)


def test_pool_rubin_accepts_result_objects():
    rng = np.random.default_rng(8)
    results = []
    for _ in range(4):
        x = rng.normal(size=80)
        y = 1.0 + 0.5 * x + rng.normal(size=80)
        fit = OLS(y, np.column_stack([np.ones(80), x]),
                  add_constant=False, missing="raise").fit(cov_type="nonrobust")
        results.append(fit)
    pooled = pool_rubin(results, names=["const", "x"])
    assert pooled.params.shape == (2,)
    assert pooled.nobs == 80
    assert pooled.complete_df == 78


def test_multiple_imputation_recovers_effect_and_reports_pooled_inference():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    x = np.column_stack([data["x1"], data["x2"]])
    t = data["t"]
    result = multiple_imputation(
        y, w, true_exposure=t, covariates=x, m=30, random_state=2026
    )
    assert isinstance(result, RubinResult)
    assert result.method == "multiple_imputation"
    assert result.params[1] == pytest.approx(1.8, abs=0.35)
    ci = result.conf_int(0.95)[1]
    assert ci[0] < 1.8 < ci[1]
    assert result.imputation_estimates.shape == (30, 4)
    assert result.imputation_variances.shape == (30, 4)
    assert result.diagnostics["m"] == 30
    assert result.diagnostics["validation_mode"] == "internal"

    valid = np.isfinite(t)
    external = multiple_imputation(
        y, w,
        validation_proxy=w[valid], validation_true=t[valid],
        validation_covariates=x[valid], covariates=x,
        m=20, random_state=4,
    )
    assert external.params[1] == pytest.approx(1.8, abs=0.4)
    assert external.diagnostics["validation_mode"] == "external"

    repeat = multiple_imputation(
        y, w, true_exposure=t, covariates=x, m=30, random_state=2026
    )
    assert np.allclose(repeat.params, result.params)
    assert np.allclose(repeat.std_errors, result.std_errors)
    with pytest.raises(ValueError):
        multiple_imputation(y, w, true_exposure=t, covariates=x, m=1)


def test_validation_debias_mean_matches_statspai():
    x_lab, y_lab, f_lab, x_unl, f_unl = _ppi_fixture()
    ref = _ppi_reference()["ppi_mean"]
    for tune, key in ((True, "tuned"), (False, "fixed")):
        result = validation_debias_mean(y_lab, f_lab, f_unl, tune=tune)
        assert result.params[0] == pytest.approx(ref[key]["estimate"], abs=1e-12)
        assert result.std_errors[0] == pytest.approx(ref[key]["se"], abs=1e-12)
        assert result.conf_int(0.95)[0] == pytest.approx(ref[key]["ci"], abs=1e-12)
        assert result.diagnostics["lambda"] == pytest.approx(ref[key]["lambda"], abs=1e-12)
        assert result.use_t is False
    with pytest.raises(ValueError):
        validation_debias_mean(y_lab[:3], f_lab[:3], f_unl)
    with pytest.raises(ValueError):
        validation_debias_mean(y_lab, f_lab[:-1], f_unl)
    with pytest.raises(ValueError):
        validation_debias_mean(y_lab, f_lab, f_unl[:3])
    constant = np.ones_like(f_unl)
    with pytest.raises(ValueError):
        validation_debias_mean(np.ones_like(y_lab), np.ones_like(f_lab), constant)


def test_validation_debias_ols_matches_statspai():
    x_lab, y_lab, f_lab, x_unl, f_unl = _ppi_fixture()
    ref = _ppi_reference()["ppi_ols"]
    for tune, key in ((True, "tuned"), (False, "fixed")):
        result = validation_debias_ols(
            x_lab, y_lab, f_lab, x_unl, f_unl, tune=tune, add_intercept=True
        )
        assert result.params == pytest.approx(ref[key]["estimate"], abs=1e-12)
        assert result.std_errors == pytest.approx(ref[key]["se"], abs=1e-12)
        assert result.diagnostics["lambda"] == pytest.approx(ref[key]["lambda"], abs=1e-12)
        assert result.names == ["const", "x1"]
        assert result.detail["term"] == ["const", "x1"]
    with_const = validation_debias_ols(
        np.column_stack([np.ones_like(x_lab), x_lab]),
        y_lab, f_lab,
        np.column_stack([np.ones_like(x_unl), x_unl]),
        f_unl, add_intercept=False, names=["const", "x"],
        target="x",
    )
    assert with_const.names == ["const", "x"]
    assert with_const.diagnostics["target"] == "x"
    with pytest.raises(ValueError):
        validation_debias_ols(x_lab, y_lab, f_lab, x_unl[:-1], f_unl)
    with pytest.raises(ValueError):
        validation_debias_ols(
            np.column_stack([x_lab, x_lab]), y_lab, f_lab,
            np.column_stack([x_unl, x_unl]), f_unl, add_intercept=True
        )
    with pytest.raises(ValueError):
        validation_debias_ols(x_lab, y_lab, f_lab, x_unl, f_unl, target="missing")


def test_measurement_error_sensitivity_grid_and_inputs():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    x = np.column_stack([data["x1"], data["x2"]])
    t = data["t"]
    calibrated = regression_calibration(y, w, x, true_exposure=t)
    sens = measurement_error_sensitivity(
        calibrated, reliability_bounds=(0.5, 1.0), n_grid=6
    )
    assert isinstance(sens, MeasurementErrorSensitivityResult)
    assert sens.params.shape == (6, 1)
    assert sens.names == ["x"]
    assert np.all(np.diff(sens.params[:, 0]) < 0.0)
    assert np.all(sens.lower < sens.upper)
    payload = sens.as_dict()
    assert len(payload["grid"]) == 6

    array_sens = measurement_error_sensitivity(
        np.array([2.0, 1.0]), reliability_bounds=(0.5, 1.0),
        se=np.array([0.2, 0.1]), n_grid=3
    )
    assert array_sens.params.shape == (3, 2)
    assert array_sens.params[0, 0] == pytest.approx(4.0)
    assert array_sens.params[-1, 1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        measurement_error_sensitivity(calibrated, reliability_bounds=(0.0, 1.0))
    with pytest.raises(ValueError):
        measurement_error_sensitivity(calibrated, reliability_bounds=(0.9, 0.5))
    with pytest.raises(ValueError):
        measurement_error_sensitivity(calibrated, term="missing")
    with pytest.raises(ValueError):
        measurement_error_sensitivity(np.array([1.0]), reliability_bounds=(0.5, 1.0))


def test_measurement_error_result_can_be_summarized_and_serialized():
    data = _fixture()
    y = data["y"]
    w = data["w"]
    x = np.column_stack([data["x1"], data["x2"]])
    t = data["t"]
    result = regression_calibration(y, w, x, true_exposure=t)
    summary = result.summary()
    payload = result.to_dict()
    assert "Variable" in summary
    assert payload["method"] == "regression_calibration"
    assert len(payload["names"]) == 4
    assert result.conf_int(0.9).shape == (4, 2)
    with pytest.raises(ValueError):
        result.conf_int(1.5)


def test_measurement_error_rejects_nonfinite_inputs():
    data = _fixture()
    y = data["y"].copy()
    y[0] = np.nan
    with pytest.raises(ValueError):
        regression_calibration(y, data["w"], true_exposure=data["t"])
    with pytest.raises(ValueError):
        measurement_error_iv(data["y"], data["w"], data["w2"] + np.inf)
    with pytest.raises(ValueError):
        reliability_ratio(np.array([[1.0, 2.0], [np.inf, 3.0]]))