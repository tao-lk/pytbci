"""Graceful refusal contract for theoretically unsupported empirical requests."""

from __future__ import annotations

import numpy as np
import pytest

from tbci.empirical import (
    DRLearner,
    DoubleMLPLIV,
    DoubleMLPLR,
    IV2SLS,
    TLearner,
    UnsupportedOperation,
    aipw,
    is_unsupported,
)


def _folds(n, k=4):
    ids = np.arange(n)
    return [
        (np.where(ids % k != fold)[0], np.where(ids % k == fold)[0])
        for fold in range(k)
    ]


def test_unsupported_operation_value_contract():
    refusal = UnsupportedOperation(
        "estimator.fit",
        "requested capability is unavailable",
        alternatives=["use the supported option"],
        supported_options=["option_a", "option_b"],
    )
    assert not refusal
    assert refusal.supported is False
    assert refusal.is_supported is False
    assert is_unsupported(refusal)
    assert refusal.to_dict()["status"] == "unsupported"
    assert "option_a" in refusal.summary()
    for method in ("effect", "predict", "ate", "score", "fit"):
        assert getattr(refusal, method)(np.zeros((2, 2))) is refusal
    assert not is_unsupported(None)


def test_iv_unsupported_covariance_returns_refusal():
    rng = np.random.default_rng(401)
    n = 120
    z = rng.normal(size=(n, 2))
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    endog = z @ np.array([0.7, 0.2]) + rng.normal(size=n)
    y = 0.4 * endog + x @ np.array([1.0, 0.3]) + rng.normal(size=n)
    refusal = IV2SLS(y, x, endog, z).fit(cov_type="kernel")
    assert isinstance(refusal, UnsupportedOperation)
    assert refusal.operation == "IV2SLS.fit"
    assert "robust" in " ".join(refusal.alternatives)
    with pytest.raises(ValueError):
        IV2SLS(y, x, endog, z).fit(cov_type="not-a-covariance")


def test_meta_learner_refusal_does_not_mutate_valid_state():
    rng = np.random.default_rng(402)
    n = 180
    x = rng.normal(size=(n, 3))
    t = rng.binomial(1, 0.5, size=n).astype(np.float64)
    y = 1.0 + 0.5 * x[:, 0] + 0.8 * t + rng.normal(size=n)
    learner = TLearner().fit(y, t, x)
    expected = learner.effect(x[:6])
    refusal = learner.score(y, np.zeros_like(t), x)
    assert isinstance(refusal, UnsupportedOperation)
    assert refusal.operation == "t_learner.score"
    np.testing.assert_allclose(learner.effect(x[:6]), expected)

    refused_fit = TLearner().fit(y, np.arange(n) % 3, x)
    assert isinstance(refused_fit, UnsupportedOperation)
    assert isinstance(TLearner().fit(y, np.ones_like(t), x), UnsupportedOperation)

    dr = DRLearner(smpls=_folds(n), n_folds=4)
    refused_dr = dr.fit(y, np.arange(n) % 3, x)
    assert isinstance(refused_dr, UnsupportedOperation)
    assert isinstance(dr.effect(x[:5]), UnsupportedOperation)
    assert isinstance(dr.ate(x[:5]), UnsupportedOperation)
    recovered = dr.fit(y, t, x)
    assert recovered is dr
    assert len(dr.effect(x[:5])) == 5


def test_dml_variant_refusals_short_circuit_before_numerics():
    rng = np.random.default_rng(403)
    n = 160
    x = rng.normal(size=(n, 3))
    z = rng.normal(size=(n, 2))
    d = z[:, 0] + 0.5 * z[:, 1] + x[:, 0] + rng.normal(size=n)
    y = 0.6 * d - 0.2 * x[:, 1] + rng.normal(size=n)
    folds = _folds(n)
    binary_y = (y > np.median(y)).astype(np.float64)
    plr = DoubleMLPLR(
        binary_y, d, x, ml_g="linear", score="IV-type", smpls=folds,
    ).fit()
    assert isinstance(plr, UnsupportedOperation)
    assert "partialling out" in plr.supported_options

    pliv_multi = DoubleMLPLIV(
        y, d, x, z, score="IV-type", smpls=folds,
    ).fit()
    assert isinstance(pliv_multi, UnsupportedOperation)
    assert "single instrument" in pliv_multi.reason

    pliv_partial_z = DoubleMLPLIV(
        y, d, x, z[:, :1], ml_r="linear", partial_x=False,
        partial_z=True, score="IV-type", smpls=folds,
    ).fit()
    assert isinstance(pliv_partial_z, UnsupportedOperation)
    assert "partial-Z" in pliv_partial_z.reason


def test_aipw_refuses_unknown_nuisance_models():
    rng = np.random.default_rng(404)
    n = 120
    x = rng.normal(size=(n, 2))
    d = rng.binomial(1, 0.5, size=n).astype(np.float64)
    y = 1.0 + d + x[:, 0] + rng.normal(size=n)
    refused_outcome = aipw(y, d, x, outcome_model="gamma")
    assert isinstance(refused_outcome, UnsupportedOperation)
    assert refused_outcome.operation == "aipw"
    assert set(refused_outcome.supported_options) == {
        "linear", "logit", "probit", "poisson",
    }
    refused_ps = aipw(y, d, x, ps_model="cloglog")
    assert isinstance(refused_ps, UnsupportedOperation)
    assert set(refused_ps.supported_options) == {"logit", "probit"}