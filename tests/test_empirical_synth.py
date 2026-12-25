"""Unit tests for the pure NumPy synthetic control estimator."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tbci.empirical import UnsupportedOperation, is_unsupported, synthetic_control


def _exact_panel():
    times = np.arange(8, dtype=np.float64)
    a = 1.0 + 0.5 * times
    b = 4.0 + 0.2 * times + 0.05 * times ** 2
    c = 2.0 + 0.8 * times
    treated = 0.5 * a + 0.5 * b
    treated = treated + np.where(times >= 5.0, 2.0, 0.0)
    units = np.concatenate([
        np.repeat("treated", times.size),
        np.repeat("a", times.size),
        np.repeat("b", times.size),
        np.repeat("c", times.size),
    ])
    time = np.tile(times, 4)
    y = np.concatenate([treated, a, b, c])
    return y, units, time, times


def test_synthetic_control_exact_combination_weights_and_gap():
    y, units, time, times = _exact_panel()
    res = synthetic_control(
        y, units, time, treated_unit="treated", treatment_time=5.0,
        v_method="equal", placebo=False,
    )
    assert not is_unsupported(res)
    weights = np.array([res.weights[str(u)] for u in res.donor_units])
    assert np.all(weights >= -1e-10)
    assert weights.sum() == pytest.approx(1.0, abs=1e-9)
    assert weights[0] == pytest.approx(0.5, abs=1e-5)
    assert weights[1] == pytest.approx(0.5, abs=1e-5)
    assert weights[2] == pytest.approx(0.0, abs=1e-5)
    assert res.pre_mspe == pytest.approx(0.0, abs=1e-10)
    assert res.att == pytest.approx(2.0, abs=1e-5)
    assert res.v_method == "equal"
    assert res.ci_method == "placebo_sd"
    assert np.isnan(res.pvalue)
    assert res.n_obs == y.size
    assert res.predictor_names[0].startswith("y[0")
    assert len(res.predictor_balance) == 5
    assert res.synthetic.shape == (times.size,)
    assert res.to_dict()["att"] == pytest.approx(res.att)
    assert "Synthetic control" in res.summary()


def test_synthetic_control_placebo_and_leave_one_out():
    y, units, time, times = _exact_panel()
    # Add a small deterministic perturbation so placebos have nonzero gaps.
    noise = 0.01 * np.sin(np.arange(y.size))
    res = synthetic_control(
        y + noise, units, time, treated_unit="treated", treatment_time=5.0,
        v_method="equal", placebo=True, leave_one_out=True,
    )
    assert not is_unsupported(res)
    p = res.placebo
    assert len(p["units"]) == 3
    assert len(p["atts"]) == 3
    assert len(p["ratios"]) == len(p["units"])
    j = len(res.donor_units)
    expected_min = 1.0 / (j + 1.0)
    assert res.pvalue >= expected_min - 1e-9
    assert res.pvalue <= 1.0
    assert res.ci_method in ("placebo_inversion", "placebo_sd")
    assert res.ci[0] <= res.ci[1]
    assert len(res.leave_one_out["fits"]) == j
    for row in res.leave_one_out["fits"]:
        assert "error" not in row
        assert row["omitted_donor"] in res.donor_units
        assert math.isfinite(row["att"])
        assert row["weight_l1_change"] >= 0.0
        assert row["max_weight"] >= 0.0
    payload = res.to_dict()
    assert len(payload["leave_one_out"]) == j
    assert len(payload["placebo"]["ratios"]) == j


def test_synthetic_control_covariate_v_methods_and_dropped_donor():
    times = np.arange(10, dtype=np.float64)
    n_units = 6
    x1 = np.array([1.5, 0.0, 1.0, 2.0, 3.0, 4.0])
    x2 = np.array([0.5, 1.0, 0.0, 1.0, 0.0, 1.0])
    base = np.array([0.0, 2.0, -1.0, 4.0, 0.5, 3.0])
    slope = np.array([0.0, 0.5, 1.2, 0.3, 0.8, -0.2])
    path = np.zeros((n_units, times.size))
    for i in range(1, n_units):
        path[i] = base[i] + slope[i] * times + 0.4 * x1[i] + 0.2 * x2[i]
    path[0] = 0.5 * path[1] + 0.5 * path[2]
    path[0, times >= 7.0] += 1.5
    y = path.reshape(-1)
    units = np.array([("u%d" % i) for i in range(n_units) for _ in times], dtype=object)
    time = np.tile(times, n_units)
    cov = pd.DataFrame({
        "x1": np.repeat(x1, times.size),
        "x2": np.repeat(x2, times.size),
    })

    auto = synthetic_control(
        y, units, time, treated_unit="u0", treatment_time=7.0,
        covariates=cov, v_method="auto", placebo=False,
    )
    assert not is_unsupported(auto)
    assert auto.v_method == "nested"
    assert auto.v_method != "equal"
    assert auto.covariates_used is True
    assert auto.predictor_names == ["x1[mean]", "x2[mean]"]
    assert len(auto.v_weights) == 2
    assert all(w >= 0.0 for w in auto.v_weights)
    donor_matrix = path[1:]
    w_auto = np.array([auto.weights["u%d" % i] for i in range(1, 6)])
    manual_gap = path[0] - donor_matrix.T @ w_auto
    assert auto.att == pytest.approx(float(np.mean(manual_gap[time[:10] >= 7.0])), abs=1e-10)
    assert auto.att == pytest.approx(1.68, abs=1e-8)
    assert auto.predictor_balance[0]["predictor"] == "x1[mean]"
    assert auto.predictor_balance[0]["treated"] == pytest.approx(1.5)
    assert auto.predictor_balance[0]["synthetic"] == pytest.approx(1.5, abs=1e-8)

    equal = synthetic_control(
        y, units, time, treated_unit="u0", treatment_time=7.0,
        covariates=cov, v_method="equal", placebo=False,
    )
    assert not is_unsupported(equal)
    assert np.allclose(equal.v_weights, 1.0)
    assert equal.att == pytest.approx(auto.att, abs=1e-8)

    regression = synthetic_control(
        y, units, time, treated_unit="u0", treatment_time=7.0,
        covariates=cov, v_method="regression", placebo=False,
    )
    assert not is_unsupported(regression)
    assert regression.v_method == "regression"
    assert len(regression.v_weights) == 2
    assert regression.v_weights != pytest.approx(equal.v_weights, abs=1e-3)
    assert regression.att == pytest.approx(auto.att, abs=1e-8)

    y_missing = y.copy()
    donor3_rows = np.where(units == "u3")[0]
    y_missing[donor3_rows[2]] = np.nan
    dropped = synthetic_control(
        y_missing, units, time, treated_unit="u0", treatment_time=7.0,
        covariates=cov, v_method="equal", placebo=False,
        leave_one_out=True,
    )
    assert not is_unsupported(dropped)
    assert dropped.dropped_donors == ["u3"]
    assert "u3" not in dropped.donor_units
    assert len(dropped.leave_one_out["fits"]) == len(dropped.donor_units)

    cov_missing = cov.copy()
    donor1_rows = np.where(units == "u1")[0]
    cov_missing.iloc[donor1_rows[0], 0] = np.nan
    refused = synthetic_control(
        y, units, time, treated_unit="u0", treatment_time=7.0,
        covariates=cov_missing, v_method="equal", placebo=False,
    )
    assert is_unsupported(refused)


def test_synthetic_control_unary_donor_and_impossible_requests():
    y, units, time, times = _exact_panel()
    y = y.copy()
    drop_b_rows = np.where(units == "b")[0]
    y[drop_b_rows[:1]] = np.nan
    y[drop_b_rows[1:2]] = np.nan
    # Only a and c stay complete, giving two donors; drop c as well to test
    # the single-donor boundary.
    c_rows = np.where(units == "c")[0]
    y[c_rows[0]] = np.nan
    y[c_rows[1:]] = np.nan
    refused = synthetic_control(
        y, units, time, treated_unit="treated", treatment_time=5.0,
        v_method="equal", placebo=True,
    )
    assert isinstance(refused, UnsupportedOperation)
    one = synthetic_control(
        y, units, time, treated_unit="treated", treatment_time=5.0,
        v_method="equal", placebo=False, leave_one_out=False,
    )
    assert not is_unsupported(one)
    assert one.donor_units == ["a"]
    assert one.weights["a"] == pytest.approx(1.0)

    y2, units2, time2, _ = _exact_panel()
    assert is_unsupported(
        synthetic_control(
            y2, units2, time2, treated_unit="missing", treatment_time=5.0,
            v_method="equal", placebo=False,
        )
    )
    assert is_unsupported(
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=1.0,
            v_method="equal", placebo=False,
        )
    )
    assert is_unsupported(
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=99.0,
            v_method="equal", placebo=False,
        )
    )
    assert is_unsupported(
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            v_method="equal", perfect_fit="exact_balance", placebo=False,
        )
    )
    assert is_unsupported(
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            v_method="equal", optimizer="L-BFGS-B", placebo=False,
        )
    )
    assert is_unsupported(
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            v_method="regression", placebo=False,
        )
    )

    y_bad = y2.copy()
    y_bad[units2 == "treated"] = np.nan
    assert is_unsupported(
        synthetic_control(
            y_bad, units2, time2, treated_unit="treated", treatment_time=5.0,
            v_method="equal", placebo=False,
        )
    )
    y_all_missing = y2.copy()
    y_all_missing[units2 != "treated"] = np.nan
    assert is_unsupported(
        synthetic_control(
            y_all_missing, units2, time2, treated_unit="treated",
            treatment_time=5.0, v_method="equal", placebo=False,
        )
    )

    with pytest.raises(ValueError):
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            alpha=1.5, v_method="equal", placebo=False,
        )
    with pytest.raises(ValueError):
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            penalization=-1.0, v_method="equal", placebo=False,
        )
    with pytest.raises(ValueError):
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            v_method="unknown", placebo=False,
        )
    with pytest.raises(ValueError):
        synthetic_control(
            np.concatenate([y2, y2[:1]]),
            np.concatenate([units2, units2[:1]]),
            np.concatenate([time2, time2[:1]]),
            treated_unit="treated", treatment_time=5.0,
            v_method="equal", placebo=False,
        )
    with pytest.raises(ValueError):
        synthetic_control(
            y2, units2, time2, treated_unit="treated", treatment_time=5.0,
            covariates=np.ones((y2.size - 1, 1)), v_method="equal", placebo=False,
        )