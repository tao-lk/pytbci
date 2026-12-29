import math

import numpy as np
import pytest

from tbci import empirical as emp
from tbci.empirical import (
    MatchResult,
    did_placebo_time,
    did_placebo_unit,
    did_pretrend_sensitivity,
    matched_sample_data,
    nearest_neighbor_match,
    rd_balance_test,
    rd_density_test,
    rd_placebo_test,
    rd_sensitivity,
    to_lavaan_csv,
    to_semopy_data,
)


def _did_panel(seed=20241231, n_entities=40, n_periods=6, pre_trend=0.0):
    rng = np.random.default_rng(seed)
    entity = np.repeat(np.arange(n_entities), n_periods)
    time = np.tile(np.arange(n_periods, dtype=float), n_entities)
    treated_entity = np.arange(n_entities) % 2 == 0
    first_time = np.where(treated_entity, 4.0, np.nan)
    event_time = np.repeat(first_time, n_periods)
    treat_post = ((time >= 4.0) & treated_entity.repeat(n_periods)).astype(float)
    entity_effect = np.repeat(rng.normal(scale=0.8, size=n_entities), n_periods)
    time_effect = 0.3 * time
    trend = np.where(
        treated_entity.repeat(n_periods) & (time < 4.0),
        pre_trend * (time - 4.0), 0.0,
    )
    y = entity_effect + time_effect + trend + 1.5 * treat_post + rng.normal(
        scale=0.3, size=entity.size
    )
    return y, entity, time, event_time, treat_post


def test_did_pretrend_sensitivity_structure_and_linear_trend():
    y, entity, time, event_time, _ = _did_panel()
    result = did_pretrend_sensitivity(
        y, entity, time, event_time, window=(-3, 2), reference=-1,
        cov_type="nonrobust", clusters=None, cluster_entity=False,
        cluster_time=False, group_debias=False, debiased=False,
    )
    assert isinstance(result, emp.DIDPretrendSensitivity)
    assert len(result.relative_times) == len(result.coefficients)
    assert -1.0 not in result.relative_times
    assert result.pretrend_stat is not None and result.pretrend_pvalue is not None
    assert math.isfinite(result.pre_slope)
    assert math.isfinite(result.raw_post_average)
    assert math.isfinite(result.adjusted_post_average)
    assert result.adjusted_post_average != result.raw_post_average
    assert len(result.drop_one) == 2
    assert {row["dropped_relative_time"] for row in result.drop_one} == {-3.0, -2.0}
    assert all(row["status"] == "ok" for row in result.drop_one)
    payload = result.as_dict()
    assert payload["pre_slope"] == pytest.approx(result.pre_slope)

    y2, entity2, time2, event2, _ = _did_panel(pre_trend=0.4)
    trended = did_pretrend_sensitivity(
        y2, entity2, time2, event2, window=(-3, 2), reference=-1,
        cov_type="nonrobust", clusters=None, cluster_entity=False,
        cluster_time=False, group_debias=False, debiased=False,
    )
    assert trended.pre_slope != pytest.approx(result.pre_slope)
    assert trended.pretrend_pvalue < 0.05


def test_did_placebo_time_and_unit_run():
    y, entity, time, event_time, treatment = _did_panel(n_entities=24)
    time_res = did_placebo_time(
        y, entity, time, treatment, n_rep=9, seed=5,
    )
    assert isinstance(time_res, emp.PlaceboResult)
    assert time_res.scheme == "pseudo_time"
    assert time_res.n_success > 0
    assert time_res.n_success + time_res.n_fail == 9
    unit_res = did_placebo_unit(y, entity, time, treatment, n_rep=9, seed=5)
    assert isinstance(unit_res, emp.PlaceboResult)
    assert unit_res.scheme == "pseudo_unit"
    assert unit_res.n_success > 0
    assert unit_res.n_success + unit_res.n_fail == 9


def test_rd_density_test_exact_binomial_and_flags():
    rng = np.random.default_rng(11)
    x = rng.uniform(-1.0, 1.0, 400)
    res = rd_density_test(x, cutoff=0.0, bandwidth=0.25)
    assert res.n_total == res.n_left + res.n_right
    assert res.n_total > 0
    manual_k = int(np.sum((x >= 0.0) & (x <= 0.25)))
    assert res.n_right == manual_k
    log_terms = [
        math.lgamma(res.n_total + 1) - math.lgamma(i + 1)
        - math.lgamma(res.n_total - i + 1) - res.n_total * math.log(2.0)
        for i in range(res.n_total + 1)
    ]
    obs_log = log_terms[manual_k]
    expected = sum(
        math.exp(v) for v in log_terms if v <= obs_log + math.log1p(1e-7)
    )
    assert res.pvalue == pytest.approx(min(1.0, expected), abs=1e-12)
    concentrated = np.concatenate([
        rng.uniform(-1.0, -0.05, 50),
        rng.uniform(0.0, 0.2, 300),
    ])
    asym = rd_density_test(concentrated, bandwidth=0.3)
    assert asym.pvalue < 1e-6
    assert asym.share_right > 0.8
    with pytest.raises(ValueError):
        rd_density_test(x, bandwidth=0.0)
    with pytest.raises(ValueError):
        rd_density_test(x, bandwidth=1e-9)


def test_rd_balance_placebo_and_sensitivity():
    rng = np.random.default_rng(17)
    n = 260
    x = rng.uniform(-1.0, 1.0, n)
    cov = np.column_stack([
        0.5 * x + rng.normal(scale=0.6, size=n),
        x ** 2 + rng.normal(scale=0.3, size=n),
    ])
    y = 1.0 + 2.0 * x + 1.5 * (x >= 0.0) + rng.normal(scale=0.4, size=n)
    balance = rd_balance_test(cov, x, cutoff=0.0, bandwidth=0.6, covariate_names=["c1", "c2"])
    assert len(balance.rows) == 2
    assert [row.label for row in balance.rows] == ["c1", "c2"]
    assert all(row.h_left == pytest.approx(0.6) for row in balance.rows)
    placebo = rd_placebo_test(y, x, [-0.4, 0.4], cutoff=0.0, bandwidth=0.4)
    assert [row.cutoff for row in placebo.rows] == [-0.4, 0.4]
    with pytest.raises(ValueError):
        rd_placebo_test(y, x, [0.0])
    sens = rd_sensitivity(
        y, x, cutoff=0.0, base_bandwidth=(0.6, 0.8),
        bandwidth_multipliers=(0.75, 1.0), donuts=(0.0, 0.05),
    )
    assert len(sens.rows) == 4
    first = sens.rows[0]
    assert first.h_left == pytest.approx(0.45)
    assert first.h_right == pytest.approx(0.6)
    assert first.extra["multiplier"] == pytest.approx(0.75)
    payload = sens.as_dict()
    assert payload["kind"] == "sensitivity"
    assert len(payload["rows"]) == 4


def test_match_result_ids_weights_mask_and_balance():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    treat = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    score = np.array([0.1, 0.2, 0.25, 0.7, 0.8, 0.9, 0.95])
    cov = np.column_stack([np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
                           np.array([2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0])])
    res = nearest_neighbor_match(
        y, treat, score, k=2, replace=True, covariates=cov,
        columns=["c1", "c2"],
    )
    assert isinstance(res, MatchResult)
    assert res.n_obs == 7
    assert res.pair_id.tolist() == [1, 2]
    assert res.control_pair_id.size == res.matched_control.size
    assert res.matched_mask.dtype == bool and res.matched_mask.shape == (7,)
    assert res.matched_mask[res.matched_treated].all()
    assert np.isclose(res.weights[treat == 1.0].sum(), 1.0)
    assert np.isclose(res.weights[treat == 0.0].sum(), 1.0)
    assert np.isclose(res.weights[treat == 1.0][res.matched_treated[:1]].item(), 0.5)
    pairs = res.match_pairs
    assert len(pairs["pair_id"]) == res.matched_control.size
    assert pairs["treated_index"].tolist() == res.matched_treated.repeat(2).tolist()
    assert pairs["control_index"].tolist() == res.matched_control.tolist()
    table = res.balance_table(cov, columns=["c1", "c2"])
    assert set(table) == {"c1", "c2"}
    assert all("smd" in row for row in table.values())
    indices = res.matched_indices()
    assert np.array_equal(indices, np.unique(np.concatenate([res.matched_treated,
                                                             res.matched_control])))


def test_matched_sample_export():
    rng = np.random.default_rng(3)
    n = 30
    treat = (rng.uniform(size=n) < 0.5).astype(float)
    treat[:3] = [0.0, 1.0, 0.0]
    score = np.clip(0.2 + 0.5 * treat + rng.normal(scale=0.1, size=n), 0.01, 0.99)
    y = 1.0 + 2.0 * treat + rng.normal(size=n)
    cov = rng.normal(size=(n, 2))
    res = nearest_neighbor_match(y, treat, score, k=2, replace=True, covariates=cov,
                                 columns=["c1", "c2"])
    data = matched_sample_data(
        res, y, treat, cov, covariates_names=["c1", "c2"],
        outcome_name="outcome", treat_name="treatment",
    )
    assert len(data["row_index"]) == len(res.matched_indices())
    assert np.allclose(data["psm_weight"].sum(),
                       res.weights[res.matched_indices()].sum())
    df = to_semopy_data(
        res, y, treat, cov, covariates_names=["c1", "c2"],
        outcome_name="outcome", treat_name="treatment",
    )
    assert list(df.columns) == [
        "row_index", "outcome", "treatment", "psm_weight", "c1", "c2",
    ]
    assert len(df) == len(data["row_index"])
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "matched.csv"
        info = to_lavaan_csv(
            res, y, treat, cov, str(path), covariates_names=["c1", "c2"],
            outcome_name="outcome", treat_name="treatment",
        )
        assert path.exists()
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == info["nobs"] + 1
        assert lines[0].split(",")[:4] == ["row_index", "outcome", "treatment", "psm_weight"]
        assert info["weights_column"] == "psm_weight"
    with pytest.raises(TypeError):
        matched_sample_data(object(), y, treat)