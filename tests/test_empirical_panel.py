import numpy as np
import pytest

from tbci.empirical.panel import PanelOLS


def _panel_data(seed=1, n_entity=12, n_time=6, unbalanced=False, with_constant=True):
    rng = np.random.default_rng(seed)
    entities = []
    times = []
    for i in range(n_entity):
        for t in range(n_time):
            if unbalanced and (i + t) % 5 == 0:
                continue
            entities.append(i)
            times.append(t)
    entity = np.asarray(entities)
    time = np.asarray(times)
    n = entity.shape[0]
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    fe = rng.normal(size=n_entity)[entity]
    te = rng.normal(size=n_time)[time]
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + fe + 0.7 * te + rng.normal(size=n)
    if with_constant:
        x = np.column_stack([np.ones(n), x1, x2])
        names = ["const", "x1", "x2"]
    else:
        x = np.column_stack([x1, x2])
        names = ["x1", "x2"]
    return y, x, entity, time, names


def _reference_panel(y, x, entity, time, names, **model_options):
    pandas = pytest.importorskip("pandas")
    linearmodels = pytest.importorskip("linearmodels")
    index = pandas.MultiIndex.from_arrays([entity, time], names=["entity", "time"])
    dep = pandas.Series(y, index=index, name="y")
    exog = pandas.DataFrame(x, index=index, columns=names)
    mod = linearmodels.PanelOLS(dep, exog, **model_options)
    return mod


@pytest.mark.parametrize("unbalanced", [False, True])
@pytest.mark.parametrize("with_constant", [False, True])
@pytest.mark.parametrize("entity_effects,time_effects", [(True, False), (False, True), (True, True)])
def test_panel_ols_matches_linearmodels_unadjusted(unbalanced, with_constant, entity_effects, time_effects):
    y, x, entity, time, names = _panel_data(
        seed=10, unbalanced=unbalanced, with_constant=with_constant,
    )
    mod = _reference_panel(
        y, x, entity, time, names,
        entity_effects=entity_effects, time_effects=time_effects,
    )
    for debiased in (True, False):
        ref = mod.fit(cov_type="unadjusted", debiased=debiased)
        ours = PanelOLS(
            y, x, entity, time,
            entity_effects=entity_effects, time_effects=time_effects, columns=names,
        ).fit(cov_type="unadjusted", debiased=debiased)
        assert ours.names == names
        np.testing.assert_allclose(ours.params, ref.params.values, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(ours.cov, ref.cov.values, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(ours.std_errors, ref.std_errors.values, rtol=1e-9, atol=1e-10)
        assert ours.rsquared == pytest.approx(float(ref.rsquared), rel=1e-9, abs=1e-10)
        assert ours.rsquared_inclusive == pytest.approx(float(ref.rsquared_inclusive), rel=1e-9, abs=1e-10)
        assert ours.df_resid == int(ref.df_resid)
        assert ours.df_model == int(ref.df_model)
        if ours.f_pooled is not None:
            assert ours.f_pooled.stat == pytest.approx(float(ref.f_pooled.stat), rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("unbalanced", [False, True])
def test_panel_robust_and_cluster_match_linearmodels(unbalanced):
    y, x, entity, time, names = _panel_data(
        seed=11, unbalanced=unbalanced, with_constant=True,
    )
    mod = _reference_panel(
        y, x, entity, time, names, entity_effects=True, time_effects=True,
    )
    ours_model = PanelOLS(
        y, x, entity, time, entity_effects=True, time_effects=True, columns=names,
    )
    for cov_type in ("robust", "clustered"):
        kwargs = dict(cov_type=cov_type)
        if cov_type == "clustered":
            kwargs.update(cluster_entity=True, group_debias=True)
        ref = mod.fit(debiased=True, **kwargs)
        ours = ours_model.fit(debiased=True, **kwargs)
        np.testing.assert_allclose(ours.params, ref.params.values, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(ours.cov, ref.cov.values, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ours.std_errors, ref.std_errors.values, rtol=1e-8, atol=1e-10)


def test_panel_one_way_cluster_and_auto_df_match_linearmodels():
    y, x, entity, time, names = _panel_data(seed=12, unbalanced=False)
    mod = _reference_panel(
        y, x, entity, time, names, entity_effects=True, time_effects=False,
    )
    for auto_df in (True, False):
        for count_effects in (True, False):
            for group_debias in (False, True):
                kwargs = dict(
                    cov_type="clustered", cluster_entity=True,
                    auto_df=auto_df, count_effects=count_effects,
                    group_debias=group_debias, debiased=True,
                )
                ref = mod.fit(**kwargs)
                ours = PanelOLS(
                    y, x, entity, time, entity_effects=True, time_effects=False, columns=names,
                ).fit(**kwargs)
                np.testing.assert_allclose(ours.params, ref.params.values, rtol=1e-9, atol=1e-10)
                np.testing.assert_allclose(ours.cov, ref.cov.values, rtol=1e-8, atol=1e-10)
                expected_extra = 0 if (auto_df or not count_effects) else 11
                assert ours.metadata["extra_df"] == expected_extra


def test_panel_explicit_two_way_clusters_match_linearmodels():
    y, x, entity, time, names = _panel_data(seed=13, unbalanced=True)
    cluster1 = (entity * 3 + time) % 7
    cluster2 = entity % 4
    clusters = np.column_stack([cluster1, cluster2])
    pandas = pytest.importorskip("pandas")
    linearmodels = pytest.importorskip("linearmodels")
    index = pandas.MultiIndex.from_arrays([entity, time], names=["entity", "time"])
    dep = pandas.Series(y, index=index, name="y")
    exog = pandas.DataFrame(x, index=index, columns=names)
    cluster_frame = pandas.DataFrame(
        {"c1": cluster1, "c2": cluster2}, index=index,
    )
    ref = linearmodels.PanelOLS(dep, exog, entity_effects=True, time_effects=True).fit(
        cov_type="clustered", clusters=cluster_frame, group_debias=True,
    )
    ours = PanelOLS(
        y, x, entity, time, entity_effects=True, time_effects=True, columns=names,
    ).fit(cov_type="clustered", clusters=clusters, group_debias=True)
    np.testing.assert_allclose(ours.params, ref.params.values, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ours.cov, ref.cov.values, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(ours.std_errors, ref.std_errors.values, rtol=1e-8, atol=1e-10)


def test_panel_validation_and_absorbed_columns():
    y, x, entity, time, names = _panel_data(seed=14)
    with pytest.raises(ValueError):
        PanelOLS(y, x, entity, time, entity_effects=False, time_effects=False)
    with pytest.raises(ValueError):
        PanelOLS(y[:-1], x, entity, time)
    absorbed = np.column_stack([x, entity.astype(float)])
    with pytest.raises(ValueError):
        PanelOLS(y, absorbed, entity, time, entity_effects=True).fit()
    with pytest.raises(ValueError):
        PanelOLS(y, x, entity, time).fit(cov_type="clustered")


def _linearmodels_version():
    linearmodels = pytest.importorskip("linearmodels")
    parts = linearmodels.__version__.split(".")
    return tuple(int(part) for part in parts[:2])


def _ac_kernel_weights(name, bandwidth, nlags):
    lags = np.arange(nlags + 1, dtype=np.float64)
    if name in ("bartlett", "parzen"):
        m = min(nlags, int(bandwidth))
        lags = lags[: m + 1]
        if name == "bartlett":
            weights = 1.0 - lags / (bandwidth + 1.0)
        else:
            z = lags / (bandwidth + 1.0)
            weights = 1.0 - 6.0 * z ** 2 + 6.0 * z ** 3
            weights[z > 0.5] = 2.0 * (1.0 - z[z > 0.5]) ** 3
        out = np.zeros(nlags + 1, dtype=np.float64)
        out[: m + 1] = weights
        return out
    if bandwidth == 0:
        out = np.zeros(nlags + 1, dtype=np.float64)
        out[0] = 1.0
        return out
    z = lags / float(bandwidth)
    weights = 6.0 * np.pi * z / 5.0
    weights[0] = 1.0
    weights[1:] = 3.0 / weights[1:] ** 2 * (
        np.sin(weights[1:]) / weights[1:] - np.cos(weights[1:])
    )
    return weights


def _manual_ac_cov(y, x, entity, time, params, kernel, bandwidth):
    """Independent two-way within AC covariance following linearmodels 7.1 semantics."""
    entities = np.unique(entity)
    times = np.unique(time)
    columns = [(entity == value).astype(np.float64) for value in entities]
    columns += [(time == value).astype(np.float64) for value in times[1:]]
    dummies = np.column_stack(columns)
    dummies_rank = np.linalg.matrix_rank(dummies)

    def within(values):
        return values - dummies @ np.linalg.lstsq(dummies, values, rcond=None)[0] + values.mean()

    xt = np.column_stack([within(x[:, j]) for j in range(x.shape[1])])
    yt = within(y)
    eps = yt - xt @ params
    scores = xt * eps[:, None]
    n = scores.shape[0]
    if bandwidth is None:
        bandwidth = float(np.floor(4.0 * (len(times) / 100.0) ** (2.0 / 9.0)))
    total = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    for value in entities:
        mask = entity == value
        entity_scores = scores[mask][np.argsort(time[mask], kind="stable")]
        weights = _ac_kernel_weights(kernel, bandwidth, entity_scores.shape[0] - 1)
        acc = entity_scores.T @ entity_scores
        for lag in range(1, entity_scores.shape[0]):
            product = entity_scores[lag:].T @ entity_scores[:-lag]
            acc = acc + weights[lag] * (product + product.T)
        total += acc
    meat = total / float(n)
    n_eff = n - (dummies_rank - 1) - x.shape[1]
    scale = float(n) / float(n_eff)
    xpxi = np.linalg.inv(xt.T @ xt / float(n))
    cov = (xpxi @ (meat * scale) @ xpxi) / float(n)
    return (cov + cov.T) / 2.0


@pytest.mark.parametrize("unbalanced", [False, True])
def test_panel_kernel_and_ac_match_linearmodels(unbalanced):
    y, x, entity, time, names = _panel_data(seed=15, unbalanced=unbalanced)
    mod = _reference_panel(
        y, x, entity, time, names, entity_effects=True, time_effects=True,
    )
    ours_model = PanelOLS(
        y, x, entity, time, entity_effects=True, time_effects=True, columns=names,
    )
    for cov_type in ("kernel", "ac"):
        for kernel in ("bartlett", "parzen", "qs"):
            for bandwidth in (None, 2, 3):
                kwargs = dict(cov_type=cov_type, kernel=kernel)
                if bandwidth is not None:
                    kwargs["bandwidth"] = bandwidth
                ref = mod.fit(**kwargs)
                ours = ours_model.fit(**kwargs)
                np.testing.assert_allclose(ours.params, ref.params.values, rtol=1e-9, atol=1e-10)
                ref_cov = ref.cov.values
                # linearmodels 7.1 changed unbalanced AC from entity averages to score sums.
                if cov_type == "ac" and unbalanced and _linearmodels_version() < (7, 1):
                    ref_cov = _manual_ac_cov(
                        y, x, entity, time, ref.params.values, kernel, bandwidth,
                    )
                np.testing.assert_allclose(ours.cov, ref_cov, rtol=1e-8, atol=1e-10)
                np.testing.assert_allclose(
                    ours.std_errors, np.sqrt(np.diag(ref_cov)), rtol=1e-8, atol=1e-10,
                )


def test_panel_kernel_aliases_and_validation():
    y, x, entity, time = _panel_data(seed=16, with_constant=False)[:4]
    result = PanelOLS(y, x, entity, time, entity_effects=True).fit(cov_type="dk")
    alias = PanelOLS(y, x, entity, time, entity_effects=True).fit(cov_type="driscoll-kraay")
    np.testing.assert_allclose(result.cov, alias.cov, rtol=1e-12, atol=1e-12)
    ac = PanelOLS(y, x, entity, time, entity_effects=True).fit(cov_type="autocorrelated")
    assert ac.cov.shape == (2, 2)
    with pytest.raises(ValueError):
        PanelOLS(y, x, entity, time, entity_effects=True).fit(cov_type="kernel", kernel="unknown")
    with pytest.raises(ValueError):
        PanelOLS(y, x, entity, time, entity_effects=True).fit(cov_type="kernel", bandwidth=6)
    with pytest.raises(ValueError):
        PanelOLS(y, x, entity, time, entity_effects=True).fit(cov_type="robust", bandwidth=2)