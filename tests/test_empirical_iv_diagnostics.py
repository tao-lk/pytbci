import math

import numpy as np
import pytest

from tbci import empirical as emp
from tbci.empirical import (
    DoubleMLPLIV,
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


def _iv_data(seed=20241230, n=260, weak=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    z = rng.normal(size=(n, 2))
    strength = 0.01 if weak else 0.8
    d = strength * z[:, 0] + (0.5 * strength) * z[:, 1] + 0.3 * x[:, 0] + rng.normal(size=n)
    y = 1.0 + 1.5 * d + 0.4 * x[:, 1] + rng.normal(scale=0.8, size=n)
    return y, d, z, x


def test_first_stage_and_effective_f():
    y, d, z, x = _iv_data()
    classic = first_stage_f(y, d, z, x, cov_type="classic")
    robust = first_stage_f(y, d, z, x, cov_type="HC1")
    assert classic.df1 == 2 and classic.df2 == 260 - 3 - 2
    assert classic.pvalue < 1e-6
    assert classic.weak is False
    assert 0.0 < classic.partial_r2 < 1.0
    assert robust.cov_type == "HC1"
    assert math.isfinite(robust.f_stat)
    classic_eff = effective_f_test(y, d, z, x, vcov="classic")
    robust_eff = effective_f_test(y, d, z, x, vcov="HC1")
    assert classic_eff.f_eff == pytest.approx(classic.f_stat, rel=1e-12)
    assert robust_eff.first_stage_f == pytest.approx(classic.f_stat, rel=1e-12)
    assert robust_eff.f_eff > 0.0
    weak = first_stage_f(*_iv_data(weak=True)[:3], cov_type="classic", threshold=10.0)
    assert weak.f_stat < 10.0
    assert weak.weak is True
    with pytest.raises(ValueError):
        first_stage_f(y, d, z, x, cov_type="cluster")
    with pytest.raises(ValueError):
        effective_f_test(y, d, z, x, vcov="cluster")


def test_ar_test_and_analytic_confidence_set():
    y, d, z, x = _iv_data()
    fit = emp.IV2SLS(y, np.column_stack([np.ones(y.size), x]), d, z).fit(cov_type="robust")
    estimate = float(fit.params[-1])
    fit_single = emp.IV2SLS(
        y, np.column_stack([np.ones(y.size), x]), d, z[:, :1]
    ).fit(cov_type="robust")
    estimate_single = float(fit_single.params[-1])
    at_estimate = ar_test(y, d, z[:, :1], x, beta0=estimate_single,
                          cov_type="nonrobust")
    assert at_estimate.statistic < 1e-12
    assert at_estimate.pvalue == pytest.approx(1.0)
    far = ar_test(y, d, z, x, beta0=estimate + 5.0, cov_type="nonrobust")
    assert far.pvalue < 1e-6
    ci = ar_confidence_set(y, d, z, x, alpha=0.05, cov_type="nonrobust")
    assert ci.bounded is True
    assert len(ci.intervals) == 1
    lo, hi = ci.intervals[0]
    assert lo < estimate < hi
    assert ar_test(y, d, z, x, beta0=lo + 1e-3, cov_type="nonrobust").pvalue > 0.05
    assert ar_test(y, d, z, x, beta0=hi - 1e-3, cov_type="nonrobust").pvalue > 0.05
    assert ar_test(y, d, z, x, beta0=lo - 0.5, cov_type="nonrobust").pvalue < 0.05
    robust_test = ar_test(y, d, z, x, beta0=0.0, cov_type="HC1")
    assert robust_test.dist == "chi2" and robust_test.df == 2
    robust_ci = ar_confidence_set(
        y, d, z, x, alpha=0.05, cov_type="HC1",
        estimate=estimate, se=float(fit.std_errors[-1]),
        grid_points=101,
    )
    assert robust_ci.cov_type == "HC1"
    assert robust_ci.bounded is True
    assert robust_ci.intervals[0][0] < estimate < robust_ci.intervals[0][1]
    assert robust_ci.as_dict()["bounded"] is True
    with pytest.raises(ValueError):
        ar_test(y, d, z, x, beta0=float("nan"))
    with pytest.raises(ValueError):
        ar_confidence_set(y, d, z, x, alpha=1.2)


def test_ar_confidence_set_weak_instrument_can_be_unbounded():
    rng = np.random.default_rng(44)
    n = 160
    x = rng.normal(size=n)
    z = rng.normal(size=(n, 1))
    d = 0.005 * z[:, 0] + rng.normal(size=n)
    y = 0.05 * d + rng.normal(size=n)
    ci = ar_confidence_set(y, d, z, x, alpha=0.05, cov_type="nonrobust")
    assert ci.as_dict()["bounded"] is False or len(ci.intervals) != 1
    if ci.intervals:
        for lo, hi in ci.intervals:
            assert math.isfinite(lo) is False or math.isfinite(hi) is False or lo <= hi


def test_sargan_and_direct_effect_sensitivity():
    y, d, z, x = _iv_data()
    y_exact, d_exact, z_exact, x_exact = _iv_data()
    exact = sargan_test(y_exact, d_exact, z_exact[:, :1], x_exact)
    assert emp.is_unsupported(exact)
    overid = sargan_test(y, d, z, x, cov_type="classic")
    assert overid.df == 1
    assert 0.0 <= overid.pvalue <= 1.0
    assert 0.0 <= overid.r2 <= 1.0
    robust = sargan_test(y, d, z, x, cov_type="HC1")
    assert robust.df == 1 and math.isfinite(robust.statistic)
    assert overid.as_dict()["statistic"] == pytest.approx(overid.statistic)
    multi = direct_effect_sensitivity(y, d, z, x, deltas=[0.0, 0.2])
    assert emp.is_unsupported(multi)
    one_z = z[:, :1]
    rows = direct_effect_sensitivity(y, d, one_z, x, deltas=[-0.5, 0.0, 0.5],
                                     cov_type="nonrobust")
    assert [row["delta"] for row in rows.rows] == [-0.5, 0.0, 0.5]
    assert all(math.isfinite(row["estimate"]) for row in rows.rows)
    assert rows.as_dict()["cov_type"] == "unadjusted"
    with pytest.raises(ValueError):
        direct_effect_sensitivity(y, d, one_z, x, deltas=[])


def test_iv_diagnostics_combined_result():
    y, d, z, x = _iv_data()
    result = iv_diagnostics(y, d, z, x, beta0=0.0, f_threshold=10.0,
                            ar_grid_points=81)
    assert isinstance(result, emp.IVDiagnosticsResult)
    assert result.first_stage.weak is False
    assert result.first_stage_robust.df1 == 2
    assert result.effective_f.n_instruments == 2
    assert result.ar_test.beta0 == 0.0
    assert result.ar_ci.bounded is True
    assert result.ar_robust_ci is not None
    assert result.overid.df == 1
    payload = result.as_dict()
    assert payload["estimate"] == pytest.approx(result.estimate)
    assert payload["effective_f"]["f_eff"] == pytest.approx(result.effective_f.f_eff)


def test_dml_iv_diagnostics_and_sensitivity():
    y, d, z, x = _iv_data(seed=99, n=180)
    fit = DoubleMLPLIV(
        y, d, x, z[:, :1], ml_l="linear", ml_m="linear", ml_r="linear",
        n_folds=3, random_state=7,
    ).fit()
    diag = dml_iv_diagnostics(fit, y=y, d=d, z=z[:, :1], covariates=x)
    assert isinstance(diag, emp.DMLIVDiagnostics)
    assert diag.coefficient == pytest.approx(fit.theta)
    assert len(diag.fold_estimates[0]) == 3
    assert len(diag.leave_one_fold_out) == 3
    assert diag.fold_min <= diag.fold_max
    assert set(diag.nuisance_r2) >= {"ml_l", "ml_m", "ml_r"}
    assert diag.iv_diagnostics is not None
    assert diag.iv_diagnostics.first_stage.df1 == 1
    assert diag.as_dict()["coefficient"] == pytest.approx(fit.theta)
    only_folds = dml_iv_diagnostics(fit)
    assert only_folds.iv_diagnostics is None
    assert only_folds.nuisance_r2 == {}
    plr = emp.DoubleMLPLR(y, d, x, n_folds=3, random_state=7).fit()
    rejected = dml_iv_diagnostics(plr)
    assert emp.is_unsupported(rejected)
    sensitivity = dml_iv_sensitivity(
        y, d, z[:, :1], x, learners=("linear", "ridge"), folds=(3,),
        random_state=5,
    )
    assert len(sensitivity.rows) == 2
    assert all(row["status"] == "ok" for row in sensitivity.rows)
    assert all(math.isfinite(row["estimate"]) for row in sensitivity.rows)