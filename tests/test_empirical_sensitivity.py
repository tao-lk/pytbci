"""Sensitivity analysis tests against R sensemakr and DoubleML-Python."""

from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from tbci.empirical import IV2SLS, OLS, DoubleMLIRM, DoubleMLPLR
from tbci.empirical.sensitivity import (
    adjusted_estimate,
    adjusted_se,
    adjusted_t,
    dml_sensitivity,
    dml_sensitivity_variation,
    ovb_bounds,
    ovb_contour_grid,
    partial_f2,
    partial_r2,
    robustness_value,
    sensitivity_analysis,
    sensitivity_stats,
)


def _fold_list(n, k, shift=0):
    ids = (np.arange(n) + shift) % k
    return [
        (np.where(ids != fold)[0], np.where(ids == fold)[0])
        for fold in range(k)
    ]


def _darfur_design():
    root = Path(__file__).resolve().parent.parent
    path = root / ".upstream_deps" / "sensemakr" / "data" / "darfur.csv"
    if not path.exists():
        pytest.skip("darfur reference data is not available")
    columns = [
        "directlyharmed",
        "age",
        "farmer_dar",
        "herder_dar",
        "pastvoted",
        "hhsize_darfur",
        "female",
        "peacefactor",
    ]
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    array = np.asarray(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=np.float64,
    )
    return array[:, :7], array[:, 7], columns[:7]


def test_cinelli_hazlett_numeric_matches_r_reference():
    assert partial_r2(3.0, 100) == pytest.approx(0.09 / 1.09, abs=1e-14)
    assert partial_f2(3.0, 100) == pytest.approx(0.09, abs=1e-14)
    assert robustness_value(3.0, 100, q=1.0, alpha=1.0) == pytest.approx(
        0.2583562, abs=1e-6
    )
    assert robustness_value(3.0, 100, q=1.0, alpha=0.05) == pytest.approx(
        0.09564776, abs=1e-7
    )
    stats = sensitivity_stats(1.5, 0.5, 100)
    assert stats.t_statistic == pytest.approx(3.0, abs=1e-14)
    assert stats.r2yd_x == pytest.approx(0.08256881, abs=1e-8)
    assert stats.rv_q == pytest.approx(0.2583562, abs=1e-6)
    assert stats.rv_qa == pytest.approx(0.09564776, abs=1e-7)
    assert stats.f2yd_x == pytest.approx(0.09, abs=1e-14)
    assert adjusted_estimate(1.5, 0.5, 100, 0.1, 0.2) == pytest.approx(
        0.754644, abs=1e-6
    )
    assert adjusted_se(0.5, 100, 0.1, 0.2) == pytest.approx(0.4737794, abs=1e-6)
    assert adjusted_t(1.5, 0.5, 100, 0.1, 0.2) == pytest.approx(
        1.592817, abs=1e-6
    )


def test_sensitivity_stats_q_and_increase_behavior():
    reduced = sensitivity_stats(2.0, 0.5, 80, q=0.5, alpha=0.05, reduce=True)
    increased = sensitivity_stats(2.0, 0.5, 80, q=0.5, alpha=0.05, reduce=False)
    assert reduced.h0 == pytest.approx(1.0, abs=1e-14)
    assert increased.h0 == pytest.approx(3.0, abs=1e-14)
    assert reduced.t_statistic == pytest.approx(2.0, abs=1e-14)
    assert increased.t_statistic == pytest.approx(-2.0, abs=1e-14)
    assert reduced.original_t == pytest.approx(4.0, abs=1e-14)


def test_darfur_sensitivity_matches_r_sensemakr_reference():
    x, y, columns = _darfur_design()
    fitted = OLS(y, x, columns=columns, add_constant=True).fit(cov_type="nonrobust")
    result = sensitivity_analysis(
        fitted,
        "directlyharmed",
        benchmark_covariates="female",
        kd=[1.0, 2.0, 3.0],
        alpha=0.05,
        h0=0.0,
    )
    assert not hasattr(result, "status")
    assert fitted.params[1] == pytest.approx(0.0488854959793436, abs=1e-13)
    stats = result.stats
    assert stats.dof == 1268
    assert stats.estimate == pytest.approx(0.0488854959793436, abs=1e-13)
    assert stats.se == pytest.approx(0.0183918580084423, abs=1e-13)
    assert stats.r2yd_x == pytest.approx(0.00554085180264172, abs=1e-12)
    assert stats.rv_q == pytest.approx(0.0719100879129227, abs=1e-12)
    assert stats.rv_qa == pytest.approx(0.0193385936260107, abs=1e-12)
    assert stats.f2yd_x == pytest.approx(0.0055717238990516, abs=1e-12)
    expected = [
        (0.00258157837458726, 0.131207131238584, 0.0368165896440909,
         0.0171718211257524, 2.144011946926082, 0.00312828216808984,
         0.0705048971200919),
        (0.00516315674917451, 0.262417768194149, 0.0247162236273658,
         0.0158425912546484, 1.560112435528104, -0.00636435201424748,
         0.0557967992689790),
        (0.00774473512376177, 0.393631934830047, 0.0125842130987600,
         0.0143831291170058, 0.874928744391312, -0.01563313627917233,
         0.0408015624766924),
    ]
    assert len(result.bounds) == 3
    for row, values in zip(result.bounds, expected):
        assert row["r2dz_x"] == pytest.approx(values[0], abs=1e-12)
        assert row["r2yz_dx"] == pytest.approx(values[1], abs=1e-12)
        assert row["adjusted_estimate"] == pytest.approx(values[2], abs=1e-12)
        assert row["adjusted_se"] == pytest.approx(values[3], abs=1e-12)
        assert row["adjusted_t"] == pytest.approx(values[4], abs=1e-10)
        assert row["adjusted_lower_CI"] == pytest.approx(values[5], abs=1e-12)
        assert row["adjusted_upper_CI"] == pytest.approx(values[6], abs=1e-12)


def test_iv_result_is_refused_for_ols_sensitivity():
    rng = np.random.RandomState(5)
    n = 200
    z = rng.normal(size=n)
    x = rng.normal(size=(n, 1))
    endog = 0.7 * z + 0.4 * x[:, 0] + rng.normal(size=n)
    exog = np.column_stack([np.ones(n), x])
    y = 1.2 * endog + 0.3 * x[:, 0] + rng.normal(size=n)
    iv_result = IV2SLS(y, exog, endog, z.reshape(-1, 1)).fit(cov_type="unadjusted")
    refusal = sensitivity_analysis(iv_result, "endog")
    assert refusal.status == "unsupported"
    assert "exclusion restriction" in refusal.reason


def test_robust_covariance_ols_is_refused_with_guidance():
    x, y, columns = _darfur_design()
    fitted = OLS(y, x, columns=columns, add_constant=True).fit(cov_type="HC1")
    refusal = sensitivity_analysis(fitted, "directlyharmed")
    assert refusal.status == "unsupported"
    assert "classical" in refusal.reason


def test_ovb_bounds_benchmark_validation_and_dict_groups():
    x, y, columns = _darfur_design()
    fitted = OLS(y, x, columns=columns, add_constant=True).fit(cov_type="nonrobust")
    rows = ovb_bounds(
        fitted,
        "directlyharmed",
        {"gender": "female", "controls": ["age", "pastvoted"]},
        kd=[1.0, 2.0],
        ky=1.0,
    )
    assert len(rows) == 4
    assert rows[0]["bound_label"].startswith("1")
    with pytest.raises(ValueError):
        ovb_bounds(fitted, "directlyharmed", "female", kd=1e6)


def test_contour_grid_shapes_and_critical_curves():
    grid = ovb_contour_grid(1.5, 0.5, 100, grid_size=25, max_r2=0.9)
    assert grid.adjusted_estimate.shape == (25, 25)
    assert grid.adjusted_t.shape == (25, 25)
    assert grid.r2dz_x.shape == (25,)
    assert np.all(np.isfinite(grid.adjusted_estimate))
    assert np.all(np.isfinite(grid.adjusted_t))
    assert np.isnan(grid.critical_estimate_zero[0])
    assert np.isfinite(grid.critical_estimate_zero[10])
    assert np.all((grid.critical_estimate_zero >= 0.0) | np.isnan(grid.critical_estimate_zero))
    payload = grid.to_dict()
    assert payload["t_critical"] == pytest.approx(grid.t_critical, abs=1e-14)


def test_dml_sensitivity_matches_doubleml_plr_reference():
    rng = np.random.RandomState(101)
    n = 240
    x = rng.normal(size=(n, 3))
    d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(size=n)
    y = 1.5 * d + 0.4 * x[:, 2] + rng.normal(size=n)
    folds = _fold_list(n, 4)
    fitted = DoubleMLPLR(
        y, d, x, ml_l="linear", ml_m="linear",
        n_folds=4, n_rep=1, score="partialling out", smpls=folds,
    ).fit()
    result = dml_sensitivity(
        fitted, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95, null_hypothesis=0.0
    )
    assert result.theta == pytest.approx(1.5849014349092283, abs=1e-11)
    assert result.theta_lower == pytest.approx(1.5585755122023859, abs=2e-7)
    assert result.theta_upper == pytest.approx(1.6112273576160707, abs=2e-7)
    assert result.se_lower == pytest.approx(0.05009845609849307, abs=2e-7)
    assert result.se_upper == pytest.approx(0.050141912552334335, abs=2e-7)
    assert result.ci_lower == pytest.approx(1.4761708849841104, abs=2e-7)
    assert result.ci_upper == pytest.approx(1.6937034643400615, abs=2e-7)
    assert result.rv == pytest.approx(0.80655517, abs=5e-5)
    assert result.rva == pytest.approx(0.77595879, abs=5e-5)


def test_dml_sensitivity_matches_doubleml_irm_multirep_reference():
    rng = np.random.RandomState(102)
    n = 320
    x = rng.normal(size=(n, 3))
    propensity = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.4 * x[:, 1])))
    d = (rng.uniform(size=n) < propensity).astype(np.float64)
    y = 1.4 * d + 0.6 * x[:, 0] + rng.normal(size=n)
    all_smpls = [_fold_list(n, 4, shift=0), _fold_list(n, 4, shift=1)]
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception:
        pytest.skip("scikit-learn is required for the logistic nuisance reference")
    for score, normalize, expected in [
        (
            "ATE", True,
            (1.3981991905431852, 1.3321071199141652, 1.4642912611722052,
             0.13433684308355137, 0.1348949875951397,
             1.1111426763349748, 1.6861737707756448,
             0.46939806, 0.40963984),
        ),
        (
            "ATTE", False,
            (1.3549048342535694, 1.294785553204028, 1.415024115303111,
             0.16349718843004513, 0.16696359151698642,
             1.0258566098184998, 1.6896547843786702,
             0.49016787, 0.38674556),
        ),
    ]:
        fitted = DoubleMLIRM(
            y, d, x, ml_g="linear", ml_m=LogisticRegression(max_iter=1000),
            n_folds=4, n_rep=2, score=score, normalize_ipw=normalize,
            trimming_threshold=0.01, smpls=all_smpls,
        ).fit()
        result = dml_sensitivity(
            fitted, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95, null_hypothesis=0.0
        )
        assert result.theta == pytest.approx(expected[0], abs=1e-10)
        assert result.theta_lower == pytest.approx(expected[1], abs=2e-7)
        assert result.theta_upper == pytest.approx(expected[2], abs=2e-7)
        assert result.se_lower == pytest.approx(expected[3], abs=2e-7)
        assert result.se_upper == pytest.approx(expected[4], abs=2e-7)
        assert result.ci_lower == pytest.approx(expected[5], abs=2e-7)
        assert result.ci_upper == pytest.approx(expected[6], abs=2e-7)
        assert result.rv == pytest.approx(expected[7], abs=5e-5)
        assert result.rva == pytest.approx(expected[8], abs=5e-5)


def test_dml_sensitivity_variation_and_unsupported_model():
    rng = np.random.RandomState(101)
    n = 240
    x = rng.normal(size=(n, 3))
    d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(size=n)
    y = 1.5 * d + 0.4 * x[:, 2] + rng.normal(size=n)
    folds = _fold_list(n, 4)
    fitted = DoubleMLPLR(
        y, d, x, ml_l="linear", ml_m="linear",
        n_folds=4, n_rep=1, score="partialling out", smpls=folds,
    ).fit()
    rows = dml_sensitivity_variation(fitted, cf_y=[0.01, 0.05], rho=[1.0, -1.0])
    assert len(rows) == 2
    assert rows[0].confounding_strength < rows[1].confounding_strength
    assert rows[0].theta_upper < rows[1].theta_upper


def test_irm_nonpositive_nu2_uses_riesz_fallback():
    from tbci.empirical import sensitivity as sensitivity_module

    n = 20
    y = np.zeros(n)
    d = np.array([0.0] * 19 + [1.0])
    m_adj = np.array([0.999] * 19 + [0.999])
    dummy = type("DummyResult", (), {})()
    dummy.method = "irm"
    dummy.nobs = n
    dummy.all_coef = np.array([0.0])
    dummy.nuisance_predictions = [{
        "ml_g0": np.zeros(n),
        "ml_g1": np.zeros(n),
        "ml_m": m_adj,
    }]
    dummy.extra = {
        "sensitivity_y": y,
        "sensitivity_d": d,
        "irm_weights": [{
            "weights": np.ones(n),
            "weights_bar": np.ones(n),
        }],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        elements = sensitivity_module._dml_rep_sensitivity_elements(dummy, 0)
    assert any("nu2" in str(item.message) for item in caught)
    assert elements["nu2"] > 0.0
    assert elements["max_bias"] >= 0.0
    assert np.all(np.isfinite(elements["psi_max_bias"]))