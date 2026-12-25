"""Tests for external causal-estimator adapters and registry."""

from __future__ import annotations

import numpy as np
import pytest

import tbci.empirical as emp
from tbci.empirical._unsupported import UnsupportedOperation
from tbci.empirical.adapters import (
    CAUSAL_ESTIMATOR_REGISTRY,
    CallableEstimator,
    adapt_external_estimator,
    describe_causal_estimator,
    fit_causal_estimator,
    get_causal_estimator,
    list_causal_estimators,
    normalize_external_output,
    register_causal_estimator,
    unregister_causal_estimator,
)
from tbci.empirical.interop import ExternalResult


def _clear_registry():
    for name in list(CAUSAL_ESTIMATOR_REGISTRY):
        unregister_causal_estimator(name)


def test_normalize_external_output_dicts_and_passthrough():
    result = normalize_external_output({
        "estimate": 1.5,
        "se": 0.25,
        "nobs": 40,
        "method": "plain_diff",
        "ci": (1.0, 2.0),
        "params": {"x": 1.5},
    })
    assert isinstance(result, ExternalResult)
    assert result.estimate == 1.5
    assert result.se == 0.25
    assert result.n_obs == 40
    assert result.method == "plain_diff"
    assert result.ci == (1.0, 2.0)
    assert result.params == {"x": 1.5}

    multi = normalize_external_output({"alpha": 1.0, "beta": 2.0})
    assert multi == {"alpha": 1.0, "beta": 2.0}

    refusal = UnsupportedOperation(operation="iv", reason="not identified")
    assert normalize_external_output(refusal) is refusal

    y = np.arange(6.0)
    X = np.column_stack([np.ones(6), np.arange(6.0) ** 2])
    native = emp.OLS(y, X, add_constant=False, columns=["const", "q"]).fit()
    assert normalize_external_output(native) is native

    mapped = normalize_external_output(
        {"raw": 2.5}, adapter=lambda raw: {"estimate": raw["raw"], "se": 0.1},
    )
    assert isinstance(mapped, ExternalResult) and mapped.estimate == 2.5

    with pytest.raises(TypeError):
        normalize_external_output(object())
    with pytest.raises(TypeError):
        normalize_external_output({"estimate": 1.0}, adapter=42)
    with pytest.raises(TypeError):
        normalize_external_output({"raw": 1.0}, adapter=lambda raw: 42)
    passthrough_mapping = normalize_external_output(
        {"raw": 1.0}, adapter=lambda raw: {"alpha": 2.0},
    )
    assert passthrough_mapping == {"alpha": 2.0}


def test_normalize_external_output_duck_typed_packages():
    class FakeEstimate(object):
        estimate = 0.8
        se = 0.2
        pvalue = 0.01
        ci = (0.4, 1.2)
        alpha = 0.05
        n_obs = 25
        estimand = "ATT"
        method = "foreign"

    wrapped = normalize_external_output(FakeEstimate())
    assert isinstance(wrapped, ExternalResult)
    assert wrapped.estimate == 0.8 and wrapped.estimand == "ATT"

    class FakeLinearModel(object):
        params = np.array([1.0, 2.0])
        cov = np.array([[0.04, 0.0], [0.0, 0.09]])
        nobs = 12

    linear = normalize_external_output(FakeLinearModel())
    assert isinstance(linear, emp.EmpiricalResult)
    assert np.allclose(linear.params, [1.0, 2.0])
    assert np.allclose(linear.std_errors, [0.2, 0.3])

    class FakeStatsmodels(object):
        params = np.array([3.0, -1.0])
        cov_params = np.array([[0.25, 0.0], [0.0, 0.16]])
        nobs = 30

    stats = normalize_external_output(FakeStatsmodels())
    assert isinstance(stats, emp.EmpiricalResult)
    assert np.allclose(stats.params, [3.0, -1.0])

    class DictResult(object):
        def to_dict(self):
            return {"params": [1.0], "nobs": 4}

    converted = normalize_external_output(DictResult())
    assert converted == {"params": [1.0], "nobs": 4}


def test_statsmodels_like_result_with_a_statsmodels_like_attribute_order():
    # Objects exposing both estimate and params must keep scalar semantics.
    class Scalar(object):
        estimate = 0.5
        se = 0.1
        params = np.array([0.5])
        cov_params = np.array([[0.01]])

    result = normalize_external_output(Scalar())
    assert isinstance(result, ExternalResult) and result.estimate == 0.5
    assert result.params == {"param_1": 0.5}


def test_callable_estimator_describe_fit_and_raw():
    calls = []

    def diff_in_means(y, d):
        calls.append((len(y), len(d)))
        y = np.asarray(y, dtype=float)
        d = np.asarray(d, dtype=float)
        return {"estimate": float(y[d == 1].mean() - y[d == 0].mean()), "se": 0.2, "nobs": len(y)}

    wrapped = adapt_external_estimator(
        diff_in_means, name="diff", description="difference in means", metadata={"level": "ATE"},
    )
    assert isinstance(wrapped, CallableEstimator)
    assert "diff" in repr(wrapped)
    described = wrapped.describe()
    assert described["name"] == "diff"
    assert described["description"] == "difference in means"
    assert described["metadata"] == {"level": "ATE"}
    assert described["has_result_adapter"] is False

    y = np.array([1.0, 2.0, 5.0, 7.0])
    d = np.array([0.0, 0.0, 1.0, 1.0])
    out = wrapped.fit(y, d)
    assert isinstance(out, ExternalResult)
    assert abs(out.estimate - 4.5) < 1e-12
    assert wrapped.fit_raw(y, d)["nobs"] == 4
    assert wrapped(y, d).estimate == out.estimate
    assert calls == [(4, 4), (4, 4), (4, 4)]

    adapted = adapt_external_estimator(
        lambda y, d: {"raw": 3.0, "n": len(y)},
        result_adapter=lambda raw: {"estimate": raw["raw"], "se": 0.1, "nobs": raw["n"]},
    )
    assert adapted.fit(y, d).estimate == 3.0
    assert adapted.describe()["has_result_adapter"] is True

    existing = adapt_external_estimator(diff_in_means)
    assert adapt_external_estimator(existing) is existing

    with pytest.raises(TypeError):
        adapt_external_estimator(42)


def test_estimator_registry_register_decorator_overwrite_and_fit():
    _clear_registry()
    try:
        def mean_diff(y, d):
            y = np.asarray(y, dtype=float)
            d = np.asarray(d, dtype=float)
            return {"estimate": float(y[d == 1].mean() - y[d == 0].mean()), "se": 0.5, "nobs": len(y)}

        wrapped = register_causal_estimator(
            "mean_diff", mean_diff, description="builtin callable",
        )
        assert isinstance(wrapped, CallableEstimator)
        assert list_causal_estimators() == ["mean_diff"]
        assert get_causal_estimator("mean_diff") is wrapped
        assert describe_causal_estimator("mean_diff")["description"] == "builtin callable"

        y = np.array([0.0, 1.0, 4.0, 6.0])
        d = np.array([0.0, 0.0, 1.0, 1.0])
        fitted = fit_causal_estimator("mean_diff", y, d)
        assert isinstance(fitted, ExternalResult)
        assert abs(fitted.estimate - 4.5) < 1e-12

        @register_causal_estimator("decorated")
        def decorated(y):
            return {"estimate": float(np.mean(y)), "se": 0.0, "nobs": len(y)}

        assert isinstance(decorated, CallableEstimator)
        assert list_causal_estimators() == ["decorated", "mean_diff"]
        assert fit_causal_estimator("decorated", y).estimate == 2.75

        with pytest.raises(ValueError):
            register_causal_estimator("mean_diff", mean_diff)
        register_causal_estimator(
            "mean_diff", lambda y, d: {"estimate": 99.0, "se": 0.0, "nobs": len(y)},
            overwrite=True,
        )
        assert fit_causal_estimator("mean_diff", y, d).estimate == 99.0

        with pytest.raises(ValueError):
            register_causal_estimator("", mean_diff)
        with pytest.raises(KeyError):
            get_causal_estimator("missing")
        with pytest.raises(KeyError):
            describe_causal_estimator("missing")

        assert unregister_causal_estimator("decorated") is True
        assert unregister_causal_estimator("decorated") is False
        assert list_causal_estimators() == ["mean_diff"]
    finally:
        _clear_registry()


def test_registry_entry_keeps_result_adapter_and_unsupported_refusal():
    _clear_registry()
    try:
        def raw_refusal(y):
            return UnsupportedOperation(operation="iv", reason="instrument is weak")

        def raw_dict(y):
            return {"value": float(np.mean(y))}

        register_causal_estimator("refusal", raw_refusal)
        register_causal_estimator(
            "adapted", raw_dict,
            result_adapter=lambda raw: {"estimate": raw["value"], "se": 0.0, "nobs": 2},
        )
        refusal = fit_causal_estimator("refusal", np.array([1.0, 2.0]))
        assert isinstance(refusal, UnsupportedOperation)
        assert refusal.reason == "instrument is weak"
        adapted = fit_causal_estimator("adapted", np.array([2.0, 4.0]))
        assert isinstance(adapted, ExternalResult) and adapted.estimate == 3.0
    finally:
        _clear_registry()


def test_empirical_adapters_exported_from_package():
    for name in (
        "CallableEstimator",
        "normalize_external_output",
        "adapt_external_estimator",
        "register_causal_estimator",
        "unregister_causal_estimator",
        "list_causal_estimators",
        "describe_causal_estimator",
        "get_causal_estimator",
        "fit_causal_estimator",
    ):
        assert name in emp.__all__
        assert hasattr(emp, name)