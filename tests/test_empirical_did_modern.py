"""Tests for modern staggered and panel difference-in-differences estimators."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tbci.empirical import (
    ModernDIDResult,
    UnsupportedOperation,
    did_imputation,
    did_m,
    did_multiplegt,
    drdid,
    drdid_panel,
    stacked_did,
    wooldridge_did,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_did_fixture():
    data = np.genfromtxt(
        ROOT / "parity" / "data" / "did_fixture.csv",
        delimiter=",",
        names=True,
        dtype=np.float64,
    )
    return {
        "unit": data["unit"].astype(np.int64),
        "time": data["time"].astype(np.int64),
        "y": data["y"],
        "treat": data["treat"],
        "x": np.column_stack([data["x1"], data["x2"]]),
        "first_treat": data["first_treat"],
    }


def _load_drdid_fixture():
    return np.genfromtxt(
        ROOT / "parity" / "data" / "drdid_fixture.csv",
        delimiter=",",
        names=True,
        dtype=np.float64,
    )


def _reference():
    with open(ROOT / "parity" / "modern_did_reference.json", encoding="utf-8") as fh:
        return json.load(fh)


def _close(actual, expected, tol):
    return abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))


def _two_way_fe_residual(y, unit, time, mask):
    """Two-way fixed-effects residual using unit dummies and time dummies."""
    units = np.unique(unit)
    times = np.unique(time)
    u_sel = unit[mask]
    t_sel = time[mask]
    design = [
        (u_sel == value).astype(np.float64) for value in units
    ] + [
        (t_sel == value).astype(np.float64) for value in times[1:]
    ]
    X = np.column_stack(design)
    coef = np.linalg.lstsq(X, y[mask], rcond=None)[0]
    all_design = [
        (unit == value).astype(np.float64) for value in units
    ] + [
        (time == value).astype(np.float64) for value in times[1:]
    ]
    fitted = np.column_stack(all_design) @ coef
    return y - fitted


def test_bjs_parity_with_stats_pai_reference():
    data = _load_did_fixture()
    ref = _reference()
    plain = did_imputation(
        data["y"], data["unit"], data["time"], data["first_treat"],
        horizon=[0, 1],
    )
    assert isinstance(plain, ModernDIDResult)
    assert _close(plain.att, ref["bjs_plain"]["att"], 1e-12)
    assert _close(plain.se, ref["bjs_plain"]["se"], 1e-12)
    horizon = {int(row["relative_time"]): row for row in plain.event_study}
    for expected in ref["bjs_plain"]["horizon"]:
        row = horizon[expected["e"]]
        assert _close(row["att"], expected["att"], 1e-12)
        assert _close(row["se"], expected["se"], 1e-12)
    assert plain.nobs == data["y"].size
    assert plain.metadata["treated_observations"] == 160
    assert plain.metadata["autosample"] is False

    cov = did_imputation(
        data["y"], data["unit"], data["time"], data["first_treat"],
        covariates=data["x"], covariate_names=["x1", "x2"], horizon=[0, 1],
    )
    assert _close(cov.att, ref["bjs_cov"]["att"], 1e-12)
    assert _close(cov.se, ref["bjs_cov"]["se"], 1e-12)
    cov_horizon = {int(row["relative_time"]): row for row in cov.event_study}
    for expected in ref["bjs_cov"]["horizon"]:
        row = cov_horizon[expected["e"]]
        assert _close(row["att"], expected["att"], 1e-12)
        assert _close(row["se"], expected["se"], 1e-12)
    assert cov.metadata["covariates"] == ["x1", "x2"]
    assert set(cov.metadata["covariate_coefficients"]) == {"x1", "x2"}
    payload = cov.to_dict()
    assert payload["att"] == cov.att
    assert payload["event_study"] == cov.event_study
    assert "imputation" in cov.summary().lower()
    assert cov.estimate == cov.att


def test_bjs_matches_direct_two_way_regression_and_unbalanced_panel():
    data = _load_did_fixture()
    y = data["y"]
    unit = data["unit"]
    time = data["time"]
    cohort = data["first_treat"]
    treated = (cohort > 0) & (time >= cohort)
    resid = _two_way_fe_residual(y, unit, time, ~treated)
    direct = float(np.mean(resid[treated]))
    result = did_imputation(y, unit, time, cohort)
    np.testing.assert_allclose(result.att, direct, rtol=1e-11, atol=1e-12)

    # Drop a connected set of untreated observations to create an unbalanced
    # panel and verify the fixed-effect projection still coincides with OLS.
    rng = np.random.default_rng(19)
    drop = np.zeros(y.size, dtype=bool)
    candidates = np.where((~treated) & (time < 4))[0]
    drop[rng.choice(candidates, size=40, replace=False)] = True
    keep = ~drop
    resid_unb = _two_way_fe_residual(
        y[keep], unit[keep], time[keep], ~treated[keep]
    )
    direct_unb = float(np.mean(resid_unb[treated[keep]]))
    result_unb = did_imputation(
        y[keep], unit[keep], time[keep], cohort[keep]
    )
    np.testing.assert_allclose(
        result_unb.att, direct_unb, rtol=1e-10, atol=1e-11
    )
    assert result_unb.nobs == int(keep.sum())


def test_bjs_autosample_and_errors():
    data = _load_did_fixture()
    y = data["y"].copy()
    unit = data["unit"].copy()
    time = data["time"].copy()
    cohort = data["first_treat"].copy()
    # A unit always treated from the first period has no untreated outcome;
    # the default raises, while autosample drops its treated observations.
    always = unit == 0
    cohort[always] = 1
    with pytest.raises(ValueError):
        did_imputation(y, unit, time, cohort)
    trimmed = did_imputation(y, unit, time, cohort, autosample=True)
    assert trimmed.nobs < y.size
    assert np.isfinite(trimmed.att) and np.isfinite(trimmed.se)

    with pytest.raises(ValueError):
        did_imputation(y, unit, time, np.zeros_like(cohort))
    with pytest.raises(ValueError):
        did_imputation(y, unit, time, cohort, alpha=1.0)
    with pytest.raises(ValueError):
        did_imputation(y, unit, time, cohort, horizon=[10])
    with pytest.raises(ValueError):
        did_imputation(y[:10], unit, time, cohort)


def test_wooldridge_parity_and_cohort_details():
    data = _load_did_fixture()
    ref = _reference()
    result = wooldridge_did(
        data["y"], data["unit"], data["time"], data["first_treat"],
        covariates=data["x"],
    )
    assert _close(result.att, ref["wooldridge_cov"]["att"], 1e-12)
    assert _close(result.se, ref["wooldridge_cov"]["se"], 1e-12)
    detail = {int(row["cohort"]): row for row in result.detail}
    for expected in ref["wooldridge_cov"]["cohorts"]:
        row = detail[expected["cohort"]]
        assert _close(row["att"], expected["att"], 1e-12)
        assert _close(row["se"], expected["se"], 1e-12)

    no_never = data["first_treat"].copy()
    no_never[no_never == 0] = 8
    with pytest.raises(ValueError):
        wooldridge_did(
            data["y"], data["unit"], data["time"], no_never,
            covariates=data["x"],
        )
    with pytest.raises(ValueError):
        wooldridge_did(
            data["y"], data["unit"], data["time"], data["first_treat"],
            covariates=data["x"][:10],
        )


def test_stacked_parity_variants_and_window_errors():
    data = _load_did_fixture()
    ref = _reference()
    y = data["y"]
    unit = data["unit"]
    time = data["time"]
    cohort = data["first_treat"]
    x = data["x"]

    event = stacked_did(
        y, unit, time, cohort, window=(-2, 2), covariates=x
    )
    assert _close(event.att, ref["stacked_cov"]["att"], 1e-12)
    assert _close(event.se, ref["stacked_cov"]["se"], 1e-12)
    reference_rows = [
        row["relative_time"] for row in event.event_study
        if row["relative_time"] == -1 and row["att"] == 0.0 and row["se"] == 0.0
    ]
    assert reference_rows == [-1]

    pooled = stacked_did(
        y, unit, time, cohort, window=(-2, 2), spec="pooled", covariates=x
    )
    assert _close(pooled.att, ref["stacked_pooled_cov"]["att"], 1e-12)
    assert _close(pooled.se, ref["stacked_pooled_cov"]["se"], 1e-12)

    weighted = stacked_did(
        y, unit, time, cohort, window=(-2, 2), aggregation="treated_obs"
    )
    assert _close(
        weighted.att, ref["stacked_treated_obs"]["att"], 1e-12
    )
    assert _close(
        weighted.se, ref["stacked_treated_obs"]["se"], 1e-12
    )

    with pytest.raises(ValueError):
        stacked_did(y, unit, time, cohort, window=(2, 2))
    with pytest.raises(ValueError):
        stacked_did(y, unit, time, cohort, spec="dynamic")
    with pytest.raises(ValueError):
        stacked_did(y, unit, time, cohort, aggregation="unit")
    with pytest.raises(ValueError):
        stacked_did(y, unit, time, cohort, window=(-2, 2), alpha=0.0)


def test_did_multiplegt_parity_hand_calculation_and_reproducibility():
    data = _load_did_fixture()
    ref = _reference()
    y = data["y"]
    treat = data["treat"]
    unit = data["unit"]
    time = data["time"]

    result = did_multiplegt(y, treat, unit, time, n_boot=20, seed=1)
    assert _close(result.att, ref["did_multiplegt"]["att"], 1e-12)
    assert _close(result.se, ref["did_multiplegt"]["se"], 1e-12)
    assert len(result.detail) == ref["did_multiplegt"]["n_cells"]

    repeated = did_multiplegt(y, treat, unit, time, n_boot=20, seed=1)
    assert repeated.att == result.att
    assert repeated.se == result.se
    alias = did_m(y, treat, unit, time, n_boot=20, seed=1)
    assert alias.att == result.att and alias.se == result.se

    # Independent hand calculation for both switching cells.
    cells = []
    for event_time in (4, 6):
        prev = {int(u): i for i, u in enumerate(unit) if time[i] == event_time - 1}
        curr = {int(u): i for i, u in enumerate(unit) if time[i] == event_time}
        switch = []
        stay = []
        for u, i0 in prev.items():
            i1 = curr[u]
            if treat[i0] != 0.0:
                continue
            delta = treat[i1] - treat[i0]
            dy = y[i1] - y[i0]
            if delta != 0.0:
                switch.append((dy, delta))
            else:
                stay.append(dy)
        cell_att = (
            float(np.mean([dy / d for dy, d in switch]))
            - float(np.mean(stay))
        )
        cells.append((len(switch), cell_att, len(stay)))
    manual_att = float(
        sum(n * a for n, a, _ in cells) / sum(n for n, _, _ in cells)
    )
    np.testing.assert_allclose(result.att, manual_att, rtol=1e-12, atol=1e-13)
    for row, (n_sw, cell_att, n_st) in zip(result.detail, cells):
        assert row["n_switchers"] == n_sw
        assert row["n_stayers"] == n_st
        assert _close(row["did_gt"], cell_att, 1e-12)

    with pytest.raises(ValueError):
        did_multiplegt(y, treat, unit, time, seed=1, n_boot=-1)
    duplicate = np.r_[y, y[0]]
    with pytest.raises(ValueError):
        did_multiplegt(
            duplicate, np.r_[treat, treat[0]],
            np.r_[unit, unit[0]], np.r_[time, time[0]],
        )


def test_did_multiplegt_switching_off():
    rng = np.random.default_rng(29)
    n_units, n_time = 30, 5
    unit = np.repeat(np.arange(n_units), n_time)
    time = np.tile(np.arange(n_time), n_units)
    treat = np.zeros(unit.size)
    # Units 0-4 switch on at t=2 and remain treated; units 5-9 switch on at
    # t=1 and switch off at t=3; remaining units are never treated.
    for j in range(5):
        treat[(unit == j) & (time >= 2)] = 1.0
    for j in range(5, 10):
        on = (unit == j) & (time >= 1) & (time < 3)
        treat[on] = 1.0
    effect = 1.5 * treat
    y = (
        0.8 * unit / n_units
        + 0.3 * time
        + effect
        + rng.normal(scale=0.2, size=unit.size)
    )
    result = did_multiplegt(y, treat, unit, time, n_boot=12, seed=3)
    directions = {row["direction"] for row in result.detail}
    assert "on" in directions and "off" in directions
    assert np.isfinite(result.att) and result.se > 0.0
    assert result.metadata["seed"] == 3
    assert len(result.metadata["bootstrap_draws"]) == 12


def test_drdid_parity_and_panel_alias():
    fixture = _load_drdid_fixture()
    ref = _reference()
    n = fixture["unit"].size
    y = np.concatenate([fixture["y1"], fixture["y0"]])
    treat = np.concatenate([fixture["treatgrp"], fixture["treatgrp"]])
    time = np.concatenate([np.ones(n), np.zeros(n)])
    entity = np.concatenate([fixture["unit"], fixture["unit"]])
    covariates = np.vstack([
        np.column_stack([fixture["x1"], fixture["x2"]]),
        np.column_stack([fixture["x1"], fixture["x2"]]),
    ])
    for method in ("imp", "trad"):
        result = drdid(
            y, treat, time, entity, covariates, method=method
        )
        expected = ref["drdid_" + method]
        assert _close(result.att, expected["att"], 1e-10)
        assert _close(result.se, expected["se"], 1e-9)
        alias = drdid_panel(
            y, treat, time, entity, covariates, method=method
        )
        assert alias.att == result.att and alias.se == result.se
        assert result.metadata["estimator"] == (
            "drdid_panel_imp" if method == "imp" else "drdid_panel"
        )
    clustered = drdid(
        y, treat, time, entity, covariates, method="imp", cluster=entity
    )
    assert np.isfinite(clustered.se) and clustered.se > 0.0

    unsupported = drdid(y, treat, time, entity=None, covariates=covariates)
    assert isinstance(unsupported, UnsupportedOperation)
    assert "repeated cross-section" in unsupported.reason

    with pytest.raises(ValueError):
        drdid(y, treat, time, entity, covariates, method="unknown")
    with pytest.raises(ValueError):
        drdid(y, treat, time, entity, covariates, alpha=0.0)
    with pytest.raises(ValueError):
        drdid(y, treat, time, entity, covariates, pscore_trim=0.0)
    with pytest.raises(ValueError):
        drdid(y[:10], treat, time, entity, covariates)
    bad_time = time.copy()
    bad_time[-1] = 2.0
    with pytest.raises(ValueError):
        drdid(y, treat, bad_time, entity, covariates)
    missing_post = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError):
        drdid(
            np.ones(4), missing_post, missing_post, np.arange(4), None
        )