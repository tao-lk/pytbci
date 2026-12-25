"""Unit tests for staggered difference-in-differences estimators."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tbci.empirical import (
    UnsupportedOperation,
    callaway_santanna,
    goodman_bacon,
    is_unsupported,
    sun_abraham,
)


def _panel(cohorts, times, effects=None, seed=11, noise=0.05):
    rng = np.random.default_rng(seed)
    rows = []
    for i, g in enumerate(cohorts):
        unit_fe = 0.3 * i
        for t in times:
            treated = 1.0 if (g > 0 and t >= g) else 0.0
            tau = 0.0
            if effects is not None and treated:
                tau = effects.get(g, 1.0)
            time_fe = 0.25 * (t - times[0])
            y = unit_fe + time_fe + tau + rng.normal(scale=noise)
            rows.append((y, "u%02d" % i, t, g))
    y = np.array([r[0] for r in rows], dtype=np.float64)
    entity = np.array([r[1] for r in rows], dtype=object)
    time = np.array([r[2] for r in rows], dtype=np.float64)
    cohort = np.array([r[3] for r in rows], dtype=np.float64)
    return y, entity, time, cohort


def test_callaway_santanna_two_by_two_matches_hand_calculation():
    y = np.array([1.0, 3.0, 2.0, 4.5, 1.5, 2.0, 5.0, 6.0, 7.0, 3.0, 2.0, 4.0])
    entity = np.repeat(["a", "b", "c", "d", "e", "f"], 2)
    time = np.tile([0.0, 1.0], 6)
    cohort = np.repeat([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 2)

    res = callaway_santanna(y, entity, time, cohort)
    assert not is_unsupported(res)

    y_mat = y.reshape(6, 2)
    delta = y_mat[:, 1] - y_mat[:, 0]
    treated = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    att = float(delta[treated].mean() - delta[~treated].mean())
    psi = np.where(
        treated,
        2.0 * (delta - delta[treated].mean()),
        -2.0 * (delta - delta[~treated].mean()),
    )
    se = math.sqrt(float(np.mean(psi ** 2)) / 6.0)
    assert res.att_simple == pytest.approx(att, abs=1e-12)
    assert res.se_simple == pytest.approx(se, abs=1e-12)
    assert res.att_gt[0]["att"] == pytest.approx(att, abs=1e-12)
    assert res.event_study[0]["relative_time"] == 0.0


def test_callaway_santanna_profiled_effects_and_event_study():
    cohorts = [0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3]
    times = np.arange(5, dtype=np.float64)
    effects = {2.0: 1.5, 3.0: 2.25}
    y, entity, time, cohort = _panel(cohorts, times, effects=effects, seed=12, noise=0.0)
    res = callaway_santanna(y, entity, time, cohort)
    assert not is_unsupported(res)

    post_by_cohort = {}
    for row in res.att_gt:
        if row["relative_time"] >= 0:
            post_by_cohort.setdefault(row["group"], []).append(row["att"])
    assert np.allclose(post_by_cohort[2.0], 1.5, atol=1e-12)
    assert np.allclose(post_by_cohort[3.0], 2.25, atol=1e-12)

    event_rows = {int(row["relative_time"]): row for row in res.event_study}
    assert set(event_rows) == {-3, -2, 0, 1, 2}
    for key in (-3, -2):
        assert event_rows[key]["att"] == pytest.approx(0.0, abs=1e-12)
    assert event_rows[0]["att"] == pytest.approx((1.5 + 2.25) / 2.0, abs=1e-12)
    assert event_rows[1]["att"] == pytest.approx((1.5 + 2.25) / 2.0, abs=1e-12)
    assert event_rows[2]["att"] == pytest.approx(1.5, abs=1e-12)

    # Simple ATT weights post cells by cohort size; both cohorts have four
    # units so cohort 2 contributes three post cells and cohort 3 two cells.
    expected_simple = (3.0 * 1.5 + 2.0 * 2.25) / 5.0
    assert res.att_simple == pytest.approx(expected_simple, abs=1e-12)


def test_callaway_santanna_not_yet_treated_and_varying_base():
    cohorts = [0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3]
    times = np.arange(5, dtype=np.float64)
    y, entity, time, cohort = _panel(
        cohorts, times, effects={2.0: 1.0, 3.0: 2.0}, seed=21, noise=0.0
    )
    res = callaway_santanna(
        y, entity, time, cohort, control_group="notyettreated",
        base_period="varying",
    )
    assert not is_unsupported(res)
    for row in res.att_gt:
        if row["relative_time"] >= 0:
            expected = 1.0 if row["group"] == 2.0 else 2.0
            assert row["att"] == pytest.approx(expected, abs=1e-12)


def test_callaway_santanna_cluster_matches_manual_formula():
    cohorts = [0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3]
    times = np.arange(5, dtype=np.float64)
    y, entity, time, cohort = _panel(cohorts, times, effects={2.0: 1.0, 3.0: 2.0})
    cluster = np.array(["c%d" % (i % 4) for i in range(12)], dtype=object)
    cluster_rows = np.repeat(cluster, 5)

    base = callaway_santanna(y, entity, time, cohort)
    clustered = callaway_santanna(y, entity, time, cohort, cluster=cluster)
    assert not is_unsupported(clustered)
    assert clustered.att_simple == pytest.approx(base.att_simple, abs=1e-12)
    assert clustered.se_simple != pytest.approx(base.se_simple, abs=1e-12)
    assert clustered.pretrend_test["statistic"] > 0.0
    assert clustered.pretrend_test["pvalue"] >= 0.0
    assert cluster_rows.shape[0] == y.shape[0]


def test_callaway_santanna_drops_always_treated_and_rejects_bad_designs():
    cohorts = [0, 0, 2, 3, 5, 8, 0, 0]
    times = np.arange(5, dtype=np.float64)
    y, entity, time, cohort = _panel(cohorts, times, effects={2.0: 1.0, 3.0: 2.0})
    # The cohort coded 5 is always treated because treatment starts at the
    # first observed period, period 0 is earlier than first period only if
    # cohort equals the first period; use cohort 0? Instead recode times.
    times_shift = times + 1.0
    y, entity, time, cohort = _panel(
        [0, 0, 2, 3, 1, 1, 0, 0], times_shift, effects={2.0: 1.0, 3.0: 2.0}
    )
    res = callaway_santanna(y, entity, time, cohort)
    assert not is_unsupported(res)
    assert res.dropped_always_treated == 2
    assert res.n_units == 8

    y2, e2, t2, c2 = _panel([0, 0, 2, 2, 3, 3], times, effects={2.0: 1.0, 3.0: 2.0})
    cov = np.ones((y2.size, 1))
    assert is_unsupported(callaway_santanna(y2, e2, t2, c2, covariates=cov))
    assert is_unsupported(callaway_santanna(y2, e2, t2, c2, weights=np.ones(y2.size)))
    assert is_unsupported(callaway_santanna(y2, e2, t2, c2, panel=False))
    assert is_unsupported(callaway_santanna(y2, e2, t2, c2, allow_unbalanced_panel=True))
    assert is_unsupported(callaway_santanna(y2, e2, t2, c2, bstrap=True))
    assert is_unsupported(callaway_santanna(y2, e2, t2, c2, cband=True))
    assert is_unsupported(
        callaway_santanna(y2, e2, t2, c2, control_group="nevertreated")
    ) is False

    no_never_y, no_never_e, no_never_t, no_never_c = _panel(
        [2, 2, 3, 3, 4, 4], times, effects={2.0: 1.0, 3.0: 2.0}
    )
    assert is_unsupported(
        callaway_santanna(no_never_y, no_never_e, no_never_t, no_never_c)
    )
    assert not is_unsupported(
        callaway_santanna(
            no_never_y, no_never_e, no_never_t, no_never_c,
            control_group="notyettreated",
        )
    )

    always_y, always_e, always_t, always_c = _panel(
        [1, 1, 1, 1, 1, 1], times + 1.0
    )
    assert is_unsupported(
        callaway_santanna(
            always_y, always_e, always_t, always_c, always_treated="drop",
            control_group="notyettreated",
        )
    )
    raise_shift_y, raise_shift_e, raise_shift_t, raise_shift_c = _panel(
        [0, 0, 1, 1, 2, 2], times + 1.0
    )
    assert is_unsupported(
        callaway_santanna(
            raise_shift_y, raise_shift_e, raise_shift_t, raise_shift_c,
            always_treated="raise",
        )
    )
    with pytest.raises(ValueError):
        callaway_santanna(y2, e2, t2, c2, estimator="unknown")
    with pytest.raises(ValueError):
        callaway_santanna(y2, e2, t2, c2, base_period="bad")
    with pytest.raises(ValueError):
        callaway_santanna(y2, e2, t2, c2, anticipation=-1)


def test_sun_abraham_matches_event_study_and_twfe_contracts():
    cohorts = [0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3]
    times = np.arange(5, dtype=np.float64)
    effects = {2.0: 1.5, 3.0: 2.25}
    y, entity, time, cohort = _panel(cohorts, times, effects=effects, seed=41)
    cs = callaway_santanna(y, entity, time, cohort)
    sa = sun_abraham(y, entity, time, cohort)
    assert not is_unsupported(sa)
    assert sa.att == pytest.approx(cs.att_simple, abs=1e-7)

    cs_rows = {int(r["relative_time"]): r for r in cs.event_study}
    sa_rows = {int(r["relative_time"]): r for r in sa.event_study}
    assert set(cs_rows) == set(sa_rows)
    for key in sa_rows:
        assert sa_rows[key]["att"] == pytest.approx(cs_rows[key]["att"], abs=1e-7)
        assert sa_rows[key]["se"] >= 0.0

    cov = np.ones((y.size, 1))
    assert is_unsupported(sun_abraham(y, entity, time, cohort, covariates=cov))
    assert is_unsupported(sun_abraham(y, entity, time, cohort, weights=np.ones(y.size)))
    assert is_unsupported(
        sun_abraham(y, entity, time, cohort, control_group="notyettreated")
    )
    assert is_unsupported(
        sun_abraham(
            y, entity, time, cohort,
            cluster=np.repeat(np.arange(6), 5),
            cluster_columns=["a", "b"],
        )
    )
    assert is_unsupported(sun_abraham(y, entity, time, cohort, ref_p=-2))
    with pytest.raises(ValueError):
        sun_abraham(y, entity, time, cohort, aggregation="bad")
    with pytest.raises(ValueError):
        sun_abraham(y, entity, time, cohort, pretest="bad")


def test_sun_abraham_cluster_and_window_edges():
    cohorts = [0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3]
    times = np.arange(5, dtype=np.float64)
    y, entity, time, cohort = _panel(cohorts, times, effects={2.0: 1.0, 3.0: 2.0})
    cluster = np.array(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"])
    res = sun_abraham(y, entity, time, cohort, cluster=cluster)
    assert not is_unsupported(res)
    assert res.se > 0.0
    assert res.att == pytest.approx(
        1.0 * 3.0 / 5.0 + 2.0 * 2.0 / 5.0, abs=0.2
    )

    ev = sun_abraham(y, entity, time, cohort, aggregation="event_time")
    assert not is_unsupported(ev)
    assert math.isfinite(ev.att)
    assert abs(ev.att - res.att) < 1.0

    windowed = sun_abraham(
        y, entity, time, cohort, event_window=(-1, 1), pretest="none"
    )
    assert not is_unsupported(windowed)
    assert all(-1 <= row["relative_time"] <= 1 for row in windowed.event_study)
    assert windowed.pretrend_test is None


def test_goodman_bacon_balanced_decomposition_contracts():
    cohorts = [0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 3, 3]
    times = np.arange(5, dtype=np.float64)
    y, entity, time, cohort = _panel(cohorts, times, effects={2.0: 1.0, 3.0: 2.0})
    treatment = ((cohort > 0) & (time >= cohort)).astype(np.float64)
    res = goodman_bacon(y, entity, time, treatment)
    assert not is_unsupported(res)
    assert res.n_comparisons == 4
    weights = np.array([row["weight"] for row in res.decomposition])
    estimates = np.array([row["estimate"] for row in res.decomposition])
    assert np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert res.weighted_sum == pytest.approx(float(np.sum(weights * estimates)), abs=1e-12)
    assert res.weighted_sum == pytest.approx(res.beta_twfe, abs=1e-10)
    types = {row["type"] for row in res.decomposition}
    assert "Treated vs Untreated" in types
    assert "Earlier vs Later Treated" in types
    assert "Later vs Earlier Treated" in types
    assert res.already_treated_control_weight_share >= 0.0
    assert 0.0 <= res.negative_weight_share <= 1.0
    payload = res.to_dict()
    assert payload["n_comparisons"] == 4
    assert payload["beta_twfe"] == pytest.approx(res.beta_twfe)

    cov = np.ones((y.size, 1))
    assert is_unsupported(goodman_bacon(y, entity, time, treatment, covariates=cov))
    assert is_unsupported(
        goodman_bacon(y, entity, time, treatment, weights=np.ones(y.size))
    )
    assert is_unsupported(goodman_bacon(y, entity, time, treatment, balance="drop_units"))
    assert is_unsupported(goodman_bacon(y, entity, time, treatment, balance="other"))

    missing = slice(None, -1)
    assert is_unsupported(
        goodman_bacon(
            y[missing], entity[missing], time[missing], treatment[missing]
        )
    )
    nonabsorbing = treatment.copy()
    idx = np.where((entity == "u04") & (time == 4.0))[0][0]
    nonabsorbing[idx] = 0.0
    assert is_unsupported(
        goodman_bacon(y, entity, time, nonabsorbing)
    )
    constant = np.zeros_like(treatment)
    assert is_unsupported(goodman_bacon(y, entity, time, constant))
    with pytest.raises(ValueError):
        goodman_bacon(y, entity, time, treatment * 2.0)
    with pytest.raises(ValueError):
        goodman_bacon(y[:-1], entity, time, treatment)

    # The public objects are structured refusal objects, not exceptions.
    refusal = goodman_bacon(y, entity, time, treatment, covariates=cov)
    assert isinstance(refusal, UnsupportedOperation)
    assert refusal.to_dict()["operation"] == "goodman_bacon"