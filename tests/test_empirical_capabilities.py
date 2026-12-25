"""Capability registry and bidirectional interop conversion tests."""

from __future__ import annotations

import numpy as np
import pytest

from tbci.empirical import (
    CAPABILITY_REGISTRY,
    ExternalResult,
    UnsupportedOperation,
    capability_matrix,
    get_capability,
    list_capabilities,
    synthetic_control,
    to_external_result,
    to_result_dict,
)
from tbci.empirical import pc_algorithm
from tbci.empirical.interop import to_statspai_result


def test_registry_lists_p3_capabilities_and_is_immutable_by_copy():
    names = {"staggered", "synthetic_control", "causal_discovery", "metalearners"}
    assert names <= set(CAPABILITY_REGISTRY)
    snapshot = list_capabilities()
    snapshot["staggered"]["supported"].append("mutated")
    assert "mutated" not in get_capability("staggered")["supported"]
    assert get_capability("scm")["module"] == "tbci.empirical.synth"
    assert get_capability("pc")["entry_points"][0] == "pc_algorithm"
    rows = capability_matrix()
    assert len(rows) == len(CAPABILITY_REGISTRY)
    assert all(set(row) == {"capability", "module", "entry_points", "supported", "refused"} for row in rows)
    with pytest.raises(KeyError):
        get_capability("does_not_exist")
    for entry in CAPABILITY_REGISTRY.values():
        assert entry["supported"]
        assert entry["module"].startswith("tbci.empirical.")
        assert entry["entry_points"]


def test_to_external_result_accepts_dict_and_scalar_objects():
    from_dict = to_external_result({
        "estimate": 1.2,
        "se": 0.3,
        "pvalue": 0.01,
        "ci": (0.6, 1.8),
        "method": "manual",
        "n_obs": 10,
    })
    assert isinstance(from_dict, ExternalResult)
    assert from_dict.estimate == 1.2
    assert from_dict.n_obs == 10
    payload = to_result_dict(from_dict)
    assert payload["estimate"] == 1.2
    assert payload["n_obs"] == 10
    assert payload["estimand"] == "ATE"

    copied = to_external_result(from_dict)
    assert copied is not from_dict
    assert copied.estimate == from_dict.estimate

    refusal = UnsupportedOperation("demo", "unavailable")
    assert to_external_result(refusal) is refusal
    with pytest.raises(TypeError):
        to_external_result(object())
    with pytest.raises(TypeError):
        to_external_result({"se": 1.0})


def test_to_result_dict_handles_structured_p3_results():
    rng = np.random.default_rng(91)
    times = np.arange(8, dtype=np.float64)
    path = np.vstack([
        1.0 + 0.5 * times + np.where(times >= 5, 2.0, 0.0),
        1.0 + 0.5 * times + rng.normal(scale=0.01, size=times.size),
        2.0 + 0.3 * times + rng.normal(scale=0.01, size=times.size),
        0.5 + 0.8 * times + rng.normal(scale=0.01, size=times.size),
    ])
    y = path.reshape(-1)
    units = np.array([u for u in ["treated", "a", "b", "c"] for _ in times], dtype=object)
    time = np.tile(times, 4)
    scm = synthetic_control(
        y, units, time, treated_unit="treated", treatment_time=5.0,
        v_method="equal", placebo=False,
    )
    payload = to_result_dict(scm)
    assert payload["att"] == scm.att
    assert payload["weights"] == scm.weights
    exported = to_external_result(scm)
    assert exported.estimate == pytest.approx(scm.att)
    assert exported.se == pytest.approx(scm.se)
    assert exported.n_obs == scm.n_obs
    assert exported.method == "synthetic_control"

    data = rng.normal(size=(160, 3))
    pc = pc_algorithm(data)
    pc_payload = to_result_dict(pc)
    assert pc_payload["n_obs"] == 160
    with pytest.raises(TypeError):
        to_external_result(pc)


def test_to_statspai_result_round_trips_scalar_when_available():
    pytest.importorskip("statspai")
    source = ExternalResult(
        estimate=0.75, se=0.1, pvalue=0.02, ci=(0.55, 0.95),
        alpha=0.05, method="demo", n_obs=120, estimand="ATT",
        model_info={"source": "tbci"},
    )
    try:
        ref = to_statspai_result(source)
    except (ImportError, TypeError) as exc:
        pytest.skip("installed StatsPAI CausalResult signature is incompatible: %s" % exc)
    assert float(ref.estimate) == pytest.approx(0.75)
    assert float(ref.se) == pytest.approx(0.1)
    assert int(ref.n_obs) == 120
    refusal = UnsupportedOperation("demo", "unavailable")
    assert to_statspai_result(refusal) is refusal