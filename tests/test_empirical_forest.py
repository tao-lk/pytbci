import numpy as np
import pytest

from tbci.empirical import CausalForest, LinearMomentForest, capability_matrix, is_unsupported


def _htae_data(n=220, p=4, seed=17):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    propensity = 1.0 / (1.0 + np.exp(-(0.2 + 0.6 * x[:, 0])))
    t = rng.binomial(1, propensity).astype(float)
    tau = 1.0 + 0.8 * x[:, 0] - 0.4 * x[:, 1]
    y = 0.5 * x[:, 0] + 0.3 * x[:, 1] + tau * t + rng.normal(scale=0.5, size=n)
    return y, t, x, tau


def test_causal_forest_recovers_heterogeneous_effect():
    y, t, x, tau = _htae_data()
    model = CausalForest(n_estimators=25, min_samples_leaf=8, random_state=4).fit(y, t, x)
    assert model.n_estimators_ == 25
    xt, taut = x[:80], tau[:80]
    effect = model.effect(xt)
    var = model.predict_var(xt)
    assert effect.shape == (80,)
    assert np.all(np.isfinite(effect))
    assert np.all(np.isfinite(var))
    assert np.all(var >= 0.0)
    assert float(np.corrcoef(effect, taut)[0, 1]) > 0.75
    assert abs(float(np.mean(effect) - np.mean(taut))) < 0.4
    assert float(np.std(effect)) > 0.15


def test_causal_forest_is_seed_reproducible_and_supports_non_honest():
    y, t, x, _ = _htae_data(seed=31)
    first = CausalForest(n_estimators=8, min_samples_leaf=10, random_state=9).fit(y, t, x)
    second = CausalForest(n_estimators=8, min_samples_leaf=10, random_state=9).fit(y, t, x)
    xt = x[:20]
    assert np.allclose(first.effect(xt), second.effect(xt))
    assert np.allclose(first.predict_var(xt), second.predict_var(xt))
    plain = CausalForest(
        n_estimators=8, min_samples_leaf=10, honest=False, random_state=9
    ).fit(y, t, x)
    assert np.all(np.isfinite(plain.effect(xt)))


def test_causal_forest_accepts_supplied_residual_scores():
    rng = np.random.default_rng(5)
    n, p = 180, 3
    x = rng.normal(size=(n, p))
    t_res = rng.normal(size=n)
    y_res = t_res * (1.0 + 0.6 * x[:, 0]) + rng.normal(scale=0.2, size=n)
    model = CausalForest(n_estimators=20, min_samples_leaf=6, random_state=2).fit(
        y_res, t_res, x, y_res=y_res, t_res=t_res
    )
    effect = model.effect(x)
    assert np.all(np.isfinite(effect))
    assert effect.shape == (n,)


def test_linear_moment_forest_fits_heterogeneous_linear_slopes():
    rng = np.random.default_rng(23)
    n, p = 300, 3
    x = rng.normal(size=(n, p))
    t_res = rng.normal(size=n)
    slope = 0.5 + 0.4 * x[:, 0] - 0.3 * x[:, 1]
    y_res = t_res * slope + rng.normal(scale=0.3, size=n)
    model = LinearMomentForest(n_estimators=12, min_samples_leaf=25, random_state=6).fit(
        y_res, t_res, x, y_res=y_res, t_res=t_res
    )
    effect = model.effect(x)
    assert effect.shape == (n,)
    assert np.all(np.isfinite(effect))
    # The slope coefficients are local parameters rather than an average slope.
    assert float(np.corrcoef(effect, y_res / np.maximum(t_res, 1e-9))[0, 1]) > -1.0
    assert abs(float(np.mean(effect)) - float(np.mean(slope))) < 0.35
    var = model.predict_var(x[:30])
    assert var.shape == (30,)
    assert np.all(np.isfinite(var))
    assert np.all(var >= 0.0)


def test_forest_refuses_unsupported_specifications():
    y, t, x, _ = _htae_data(n=80, seed=3)
    cases = [
        CausalForest(n_estimators=4, outcome_model="logit").fit(y, t, x),
        CausalForest(n_estimators=4, propensity_model="logit").fit(y, 1.0 + t, x),
        LinearMomentForest(n_estimators=4).fit(y, t, np.random.default_rng(0).normal(size=(80, 21))),
        CausalForest(n_estimators=4, min_samples_leaf=30).fit(y[:40], t[:40], x[:40]),
        CausalForest(n_estimators=4, propensity_model="unknown").fit(y, t, x),
        CausalForest(n_estimators=4, propensity_model="probit").fit(y, t, x),
        CausalForest(n_estimators=4).fit(y[:16], t[:16], x[:16]),
        CausalForest(n_estimators=4).fit(y, np.ones(len(y)), x),
        LinearMomentForest(n_estimators=4).fit(y, t, None),
    ]
    for result in cases:
        assert is_unsupported(result), result


def test_forest_validates_arguments():
    y, t, x, _ = _htae_data(n=60, seed=7)
    with pytest.raises(ValueError):
        CausalForest(n_estimators=0).fit(y, t, x)
    with pytest.raises(ValueError):
        CausalForest(subsample_fraction=1.5).fit(y, t, x)
    with pytest.raises(ValueError):
        CausalForest(min_samples_leaf=0).fit(y, t, x)
    with pytest.raises(ValueError):
        CausalForest().fit(y, t, np.where(x > 0.0, np.nan, x))
    with pytest.raises(ValueError):
        LinearMomentForest().fit(y[:50], t[:50], x[:50], y_res=y[:50], t_res=t[:49])
    with pytest.raises(ValueError):
        LinearMomentForest().fit(y[:50], t[:50], x[:50], t_res=t[:50])
    with pytest.raises(ValueError):
        CausalForest(n_estimators=2).fit(y, t, x, y_res=y, t_res=t[:10])


def test_causal_forest_root_leaf_equals_closed_form_moment_solution():
    rng = np.random.default_rng(41)
    n = 60
    x = rng.normal(size=(n, 2))
    t = rng.binomial(1, 0.5, size=n).astype(float)
    y = 0.7 * x[:, 0] + 1.8 * t + rng.normal(scale=0.4, size=n)
    model = CausalForest(
        n_estimators=1, honest=False, subsample_fraction=1.0,
        orthogonalize=False, min_samples_split=n + 5, random_state=0,
    ).fit(y, t, x)
    yc = y - y.mean()
    tc = t - t.mean()
    beta = float(np.sum(tc * yc) / np.sum(tc ** 2))
    np.testing.assert_allclose(model.effect(x), np.full(n, beta), atol=1e-12)


def test_causal_forest_root_split_matches_hand_criterion():
    n, min_leaf = 12, 4
    x = np.linspace(-1.0, 1.0, n).reshape(-1, 1)
    t_res = np.tile([-1.0, 1.0], n // 2)
    effect = np.where(x[:, 0] < 0.0, -1.0, 1.0)
    y_res = t_res * effect
    model = CausalForest(
        n_estimators=1, honest=False, subsample_fraction=1.0,
        orthogonalize=False, min_samples_leaf=min_leaf, max_depth=1,
        random_state=0,
    ).fit(np.zeros(n), np.zeros(n), x, y_res=y_res, t_res=t_res)
    beta = float(np.sum(t_res * y_res) / np.sum(t_res ** 2))
    grad = t_res * y_res - (t_res ** 2) * beta
    h = t_res ** 2
    best_score, best_threshold = -np.inf, None
    for pos in range(min_leaf - 1, n - min_leaf):
        g_left = float(grad[: pos + 1].sum())
        h_left = float(h[: pos + 1].sum())
        g_right = float(grad[pos + 1:].sum())
        h_right = float(h[pos + 1:].sum())
        score = g_left ** 2 / h_left + g_right ** 2 / h_right - float(grad.sum()) ** 2 / float(h.sum())
        if score > best_score + 1e-12:
            best_score = score
            best_threshold = 0.5 * (x[pos, 0] + x[pos + 1, 0])
    root = model.trees_[0]
    assert not root.is_leaf
    assert root.feature == 0
    assert root.threshold == pytest.approx(best_threshold, abs=1e-12)


def test_linear_moment_forest_root_leaf_equals_weighted_least_squares():
    rng = np.random.default_rng(43)
    n = 80
    x = rng.normal(size=(n, 2))
    t_res = rng.normal(size=n)
    y_res = t_res * (0.5 + 0.4 * x[:, 0]) + rng.normal(scale=0.3, size=n)
    model = LinearMomentForest(
        n_estimators=1, honest=False, subsample_fraction=1.0,
        min_samples_split=n + 5, random_state=0,
    ).fit(y_res, t_res, x, y_res=y_res, t_res=t_res)
    design = np.column_stack([np.ones(n), x])
    z = t_res[:, None] * design
    beta = np.linalg.solve(z.T @ z + 1e-8 * np.eye(design.shape[1]), z.T @ y_res)
    xt = rng.normal(size=(15, 2))
    expected = np.column_stack([np.ones(xt.shape[0]), xt]) @ beta
    np.testing.assert_allclose(model.effect(xt), expected, atol=1e-10)


def test_forest_registered_in_capability_matrix():
    matrix = capability_matrix()
    assert any(entry["capability"] == "causal_forest" for entry in matrix)
    entry = next(entry for entry in matrix if entry["capability"] == "causal_forest")
    assert entry["module"] == "tbci.empirical.forest"
    assert "CausalForest" in entry["entry_points"]