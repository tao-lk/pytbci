import numpy as np
import pytest

from tbci.empirical.did import event_study, pretrend_test, twfe_did
from tbci.empirical.panel import PanelOLS


def _did_data(seed=21, staggered=True):
    rng = np.random.default_rng(seed)
    n_entity = 30
    n_time = 8
    entity = np.repeat(np.arange(n_entity), n_time)
    time = np.tile(np.arange(n_time), n_entity)
    if staggered:
        event_time_units = np.where(
            np.arange(n_entity) < 8, 3,
            np.where(np.arange(n_entity) < 14, 5, np.nan),
        )
    else:
        event_time_units = np.where(np.arange(n_entity) < 12, 4, np.nan)
    event_time = event_time_units[entity]
    treat = np.zeros(entity.shape[0], dtype=np.float64)
    treated = np.isfinite(event_time)
    treat[treated] = (time[treated] >= event_time[treated]).astype(np.float64)
    fe_e = rng.normal(size=n_entity)[entity] * 0.4
    fe_t = rng.normal(size=n_time)[time] * 0.3
    effect = np.where(
        treated,
        0.8 * (time - event_time + 1.0) * (time >= event_time),
        0.0,
    )
    y = 1.0 + fe_e + fe_t + 0.5 * treat + effect + rng.normal(scale=0.2, size=entity.shape[0])
    return y, treat, entity, time, event_time


def test_twfe_did_matches_direct_panel_ols():
    y, treat, entity, time, _ = _did_data()
    ours = twfe_did(y, treat, entity, time)
    direct = PanelOLS(
        y, treat.reshape(-1, 1), entity, time,
        entity_effects=True, time_effects=True, columns=["treat"],
    ).fit(cov_type="clustered", cluster_entity=True, group_debias=True)
    np.testing.assert_allclose(ours.params, direct.params, rtol=1e-12)
    np.testing.assert_allclose(ours.cov, direct.cov, rtol=1e-12)
    assert ours.att == pytest.approx(direct.params[0])
    assert ours.att_se == pytest.approx(direct.std_errors[0])
    assert ours.att_conf_int[0] == pytest.approx(direct.conf_int()[0, 0])
    assert ours.metadata["design"] == "twfe_did"


def test_twfe_did_with_covariates_and_robust_matches_reference():
    linearmodels = pytest.importorskip("linearmodels")
    pandas = pytest.importorskip("pandas")
    y, treat, entity, time, _ = _did_data(seed=22)
    rng = np.random.default_rng(23)
    cov = rng.normal(size=(y.shape[0], 2))
    ours = twfe_did(
        y, treat, entity, time, covariates=cov,
        cov_type="robust", cluster_entity=False,
    )
    index = pandas.MultiIndex.from_arrays([entity, time], names=["entity", "time"])
    exog = np.column_stack([treat, cov])
    ref = linearmodels.PanelOLS(
        pandas.Series(y, index=index),
        pandas.DataFrame(exog, index=index, columns=["treat", "cov1", "cov2"]),
        entity_effects=True, time_effects=True,
    ).fit(cov_type="robust", debiased=True)
    np.testing.assert_allclose(ours.params, ref.params.values, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ours.cov, ref.cov.values, rtol=1e-8, atol=1e-10)
    assert ours.att == pytest.approx(float(ref.params.iloc[0]))


def test_event_study_matches_dummy_panel_regression_and_pretrend():
    y, treat, entity, time, event_time = _did_data(seed=24)
    result = event_study(
        y, entity, time, event_time, window=(-4, 4), reference=-1,
    )
    rel = time - event_time
    treated = np.isfinite(event_time)
    rel_bin = np.clip(rel, -4, 4)
    times = [value for value in np.unique(rel_bin[treated]) if value != -1]
    dummies = np.zeros((y.shape[0], len(times)))
    for j, value in enumerate(times):
        dummies[treated & (rel_bin == value), j] = 1.0
    direct = PanelOLS(
        y, dummies, entity, time,
        entity_effects=True, time_effects=True,
        columns=[
            ("rel_m%d" % abs(int(value))) if value < 0 else ("rel_%d" % int(value))
            for value in times
        ],
    ).fit(cov_type="clustered", cluster_entity=True, group_debias=True)
    assert result.names == direct.names
    np.testing.assert_allclose(result.params, direct.params, rtol=1e-11)
    np.testing.assert_allclose(result.cov, direct.cov, rtol=1e-11)
    assert result.event_study["window"] == (-4.0, 4.0)
    assert result.event_study["reference"] == -1
    assert result.event_study["pretrend"] is not None
    assert result.pretrend is result.event_study["pretrend"]
    assert result.pretrend.dist == "F"
    assert result.pretrend.df == len(result.event_study["pre_terms"])
    assert 0.0 <= result.pretrend.pvalue <= 1.0
    # Manual quadratic form check for the joint pre-trend test.
    pre = result.event_study["pre_terms"]
    idx = [result.names.index(term) for term in pre]
    beta = result.params[idx]
    cov = result.cov[np.ix_(idx, idx)]
    stat = float(beta @ np.linalg.inv(cov) @ beta) / len(pre)
    assert result.pretrend.stat == pytest.approx(stat, rel=1e-10)
    assert pretrend_test(result).stat == pytest.approx(stat, rel=1e-10)


def test_event_study_binning_and_validation():
    y, treat, entity, time, event_time = _did_data(seed=25)
    result = event_study(
        y, entity, time, event_time, window=(-2, 2), bin_ends=True,
    )
    assert result.event_study["relative_times"] == [-2.0, 0.0, 1.0, 2.0]
    assert result.event_study["dropped"] == 0
    with pytest.raises(ValueError):
        event_study(y, entity, time, event_time, window=(2, -2))
    with pytest.raises(ValueError):
        event_study(y, entity, time, event_time, window=(-4, 4), reference=-9)
    with pytest.raises(ValueError):
        event_study(y, entity, time, np.full_like(y, np.nan), window=(-4, 4))