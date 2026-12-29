"""Tests for covariance-based and partial least squares SEM."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tbci.empirical import (
    PLSSEMResult,
    SEMResult,
    cbsem,
    path_analysis,
    plssem,
    sem_cb,
    sem_pls,
)

ROOT = Path(__file__).resolve().parents[1]

CB_MODEL = """skill =~ t1 + t2 + t3
m ~ a*skill + b*x
y ~ c*m + d*skill + e*x
indirect := a*c"""

PLS_MODEL = """m ~ x + skill
y ~ m + skill + x
skill =~ t1 + t2 + t3
x =~ x
m =~ m
y =~ y"""


def _load_sem_fixture():
    return np.genfromtxt(
        ROOT / "parity" / "data" / "sem_fixture.csv",
        delimiter=",",
        names=True,
        dtype=np.float64,
    )


def _frame(data):
    return {
        name: np.asarray(data[name], dtype=np.float64)
        for name in data.dtype.names
    }


def _reference():
    with open(ROOT / "parity" / "sem_reference.json", encoding="utf-8") as fh:
        return json.load(fh)


def _params(result):
    return {(p["lhs"], p["op"], p["rhs"]): p for p in result.params}


def test_cbsem_parity_with_lavaan_standard_and_robust():
    data = _frame(_load_sem_fixture())
    ref = _reference()["lavaan"]

    standard = cbsem(CB_MODEL, data)
    assert isinstance(standard, SEMResult)
    table = _params(standard)
    assert len(standard.params) == len(ref["params"])
    for expected in ref["params"]:
        key = (expected["lhs"], expected["op"], expected["rhs"])
        row = table[key]
        assert row["est"] == pytest.approx(expected["est"], rel=1e-6, abs=1e-7)
        assert row["se"] == pytest.approx(expected["se"], rel=1e-5, abs=1e-7)
        assert row["std_all"] == pytest.approx(
            expected["std_all"], rel=1e-5, abs=1e-7
        )
    indirect = table[("indirect", ":=", "a*c")]
    assert indirect["est"] == pytest.approx(
        0.23926790453248775, rel=1e-6
    )
    assert indirect["se"] == pytest.approx(
        0.0380615391484115, rel=1e-5
    )
    assert indirect["z"] == pytest.approx(6.2863433766964105, rel=1e-5)
    assert indirect["std_all"] == pytest.approx(
        0.1461963752457061, rel=1e-5
    )
    assert indirect["ci_lower"] < indirect["est"] < indirect["ci_upper"]

    fit_key = {
        "rmsea.ci.lower": "rmsea_ci_lower",
        "rmsea.ci.upper": "rmsea_ci_upper",
    }
    for key, value in ref["fit"].items():
        mapped = fit_key.get(key, key)
        if mapped in ("df", "npar"):
            assert standard.fit[mapped] == int(value)
        else:
            assert standard.fit[mapped] == pytest.approx(
                float(value), rel=1e-5, abs=1e-7
            )
    assert isinstance(standard.fit["iterations"], int)
    assert 1 <= standard.fit["iterations"] <= 2000
    for name, value in ref["r2"].items():
        assert standard.r2[name] == pytest.approx(value, rel=1e-5, abs=1e-7)

    robust = cbsem(CB_MODEL, data, se="robust")
    robust_table = _params(robust)
    assert len(robust.params) == len(ref["robust_params"])
    for expected in ref["robust_params"]:
        key = (expected["lhs"], expected["op"], expected["rhs"])
        row = robust_table[key]
        assert row["est"] == pytest.approx(expected["est"], rel=1e-6, abs=1e-7)
        assert row["se"] == pytest.approx(expected["se"], rel=1e-5, abs=1e-7)
    assert standard.params[1]["se"] != robust.params[1]["se"]
    assert np.isfinite(robust.fit["scaling_factor"])
    assert np.isfinite(robust.fit["chisq_scaled"])

    assert standard.estimates[("m", "~", "skill")] == pytest.approx(
        table[("m", "~", "skill")]["est"]
    )
    payload = standard.to_dict()
    assert payload["method"] == "cbsem"
    assert len(payload["params"]) == len(standard.params)
    assert "Covariance-based SEM" in standard.summary()
    assert standard.n_obs == data["t1"].size
    assert standard.n_dropped == 0
    assert set(standard.factor_scores) == {"skill"}
    for scores in standard.factor_scores.values():
        assert np.all(np.isfinite(scores))
        assert scores.size == standard.n_obs
    assert standard.implied_cov.shape == standard.sample_cov.shape == (6, 6)


def test_cbsem_aliases_and_measurement_options():
    data = _frame(_load_sem_fixture())
    base = cbsem(CB_MODEL, data)
    for alias in (sem_cb, path_analysis):
        other = alias(CB_MODEL, data)
        assert other.estimates == base.estimates

    fixed = cbsem(
        """skill =~ t1 + t2 + t3
m ~ 0.5*skill + x
y ~ m + skill + x""",
        data,
    )
    fixed_table = _params(fixed)
    assert fixed_table[("m", "~", "skill")]["est"] == 0.5
    assert fixed_table[("m", "~", "skill")]["se"] == 0.0
    assert math.isnan(fixed_table[("m", "~", "skill")]["z"])

    constrained = cbsem(
        """skill =~ t1 + equal*t2 + equal*t3
m ~ skill
y ~ m + skill""",
        data,
    )
    t2 = _params(constrained)[("skill", "=~", "t2")]["est"]
    t3 = _params(constrained)[("skill", "=~", "t3")]["est"]
    assert t2 == pytest.approx(t3, rel=1e-10)

    std_lv = cbsem(CB_MODEL, data, std_lv=True)
    std_table = _params(std_lv)
    assert std_table[("skill", "~~", "skill")]["est"] == pytest.approx(1.0)
    assert std_table[("skill", "=~", "t1")]["est"] != pytest.approx(1.0)
    first_fixed = _params(base)[("skill", "=~", "t1")]
    assert first_fixed["est"] == 1.0 and first_fixed["se"] == 0.0
    assert base.latent_cov.shape == (1, 1)

    with_means = cbsem(
        """skill =~ t1 + t2 + t3
m ~ skill + x
y ~ m + skill + x
m ~ 1
y ~ 1
indirect := 0.5 * 0.5""",
        data,
    )
    mean_table = _params(with_means)
    assert ("m", "~1", "") in mean_table
    assert ("y", "~1", "") in mean_table
    assert with_means.implied_mean is not None
    defined_rows = [
        p for p in with_means.params if p["op"] == ":=" and p["lhs"] == "indirect"
    ]
    assert len(defined_rows) == 1
    assert defined_rows[0]["est"] == pytest.approx(0.25)

    clean = _frame(_load_sem_fixture())
    counts = clean["t1"].size
    clean["t1"] = clean["t1"].copy()
    clean["x"] = clean["x"].copy()
    clean["t1"][0] = np.nan
    clean["x"][5] = np.nan
    missing = cbsem(CB_MODEL, clean)
    assert missing.n_obs == counts - 2
    assert missing.n_dropped == 2


def test_cbsem_errors_and_input_validation():
    data = _frame(_load_sem_fixture())
    with pytest.raises(ValueError):
        cbsem(CB_MODEL, data, se="bootstrap")
    with pytest.raises(ValueError):
        cbsem(CB_MODEL, data, alpha=1.5)
    with pytest.raises(ValueError):
        cbsem("", data)
    with pytest.raises(ValueError):
        cbsem("f =~ t1 + t2", data)
    with pytest.raises(ValueError):
        cbsem("factor =~ t1 + missing", data)
    with pytest.raises(ValueError):
        cbsem("t1 =~ t2 + t3", data)
    with pytest.raises(ValueError):
        cbsem("m <~ x + y", data)
    with pytest.raises(ValueError):
        cbsem("""skill =~ t1 + t2 + t3
m ~ skill + x
y ~ unavailable""", data)
    with pytest.raises(ValueError):
        cbsem(CB_MODEL + "\nbad := missing_label * 2", data)
    with pytest.raises(ValueError):
        cbsem("y ~ x + x", data)
    singular = dict(data)
    singular["t3"] = singular["t2"].copy()
    with pytest.raises(ValueError):
        cbsem(CB_MODEL, singular)
    with pytest.raises(ValueError):
        cbsem(CB_MODEL, np.column_stack([data["t1"], data["t2"]]))


def test_plssem_parity_with_plspm():
    data = _frame(_load_sem_fixture())
    ref = _reference()["plspm"]
    result = plssem(PLS_MODEL, data)
    assert isinstance(result, PLSSEMResult)
    payload = result.to_dict()
    assert result.converged is True
    assert result.n_obs == data["t1"].size
    assert result.gof == pytest.approx(ref["gof"], rel=1e-6, abs=1e-7)

    outer = {row["indicator"]: row for row in payload["outer_model"]}
    for name, loading in ref["outer"]["loading"].items():
        assert outer[name]["loading"] == pytest.approx(
            loading, rel=1e-6, abs=1e-7
        )
        assert outer[name]["communality"] == pytest.approx(
            ref["outer"]["communality"][name], rel=1e-5, abs=1e-7
        )
        assert outer[name]["redundancy"] == pytest.approx(
            ref["outer"]["redundancy"][name], rel=1e-5, abs=1e-7
        )

    # plspm reports weights normalized so that their Euclidean norm equals
    # the scale factor, while tbci reports unit-norm weights. The direction
    # of every block weight vector matches exactly.
    by_construct = {}
    for name, row in outer.items():
        by_construct.setdefault(row["construct"], {})[name] = row["weight"]
    for construct in ("skill", "x", "m", "y"):
        inds = sorted(by_construct[construct])
        ours = np.array([by_construct[construct][k] for k in inds])
        theirs = np.array([ref["outer"]["weight"][k] for k in inds])
        ratio = theirs / ours
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6, atol=1e-8)
        assert np.linalg.norm(ours) == pytest.approx(1.0)

    order = ["x", "skill", "m", "y"]
    path_matrix = np.asarray(ref["path_coef"], dtype=np.float64).reshape(4, 4)
    for record in payload["paths"]:
        expected = path_matrix[
            order.index(record["rhs"]), order.index(record["lhs"])
        ]
        assert record["est"] == pytest.approx(expected, rel=1e-6, abs=1e-7)
    for name, r2 in payload["r2"].items():
        assert r2 == pytest.approx(
            ref["inner_summary"]["r_squared"][name], rel=1e-6, abs=1e-7
        )
    rel = payload["reliability"]["skill"]
    assert rel["ave"] == pytest.approx(
        ref["inner_summary"]["ave"]["skill"], rel=1e-6, abs=1e-7
    )
    assert rel["composite_reliability"] == pytest.approx(
        ref["unidim"]["dg_rho"]["skill"], rel=1e-6, abs=1e-7
    )
    assert rel["cronbach_alpha"] == pytest.approx(
        ref["unidim"]["alpha"]["skill"], rel=1e-6, abs=1e-7
    )
    for name in ("x", "m", "y"):
        assert payload["reliability"][name]["composite_reliability"] == 1.0
        assert payload["reliability"][name]["cronbach_alpha"] == 1.0

    assert set(result.latent_scores) == {"x", "skill", "m", "y"}
    scores = result.latent_scores
    predicted_m = (
        0.43004051588749065 * scores["x"]
        + 0.24574232787521583 * scores["skill"]
    )
    explained = float(np.corrcoef(scores["m"], predicted_m)[0, 1]) ** 2
    assert explained == pytest.approx(payload["r2"]["m"], rel=1e-6, abs=1e-7)
    assert payload["method"] == "plssem"
    assert "PLS-SEM" in result.summary()
    for record in payload["paths"]:
        assert record["est"] > 0.0
    assert all(value > 0.0 for value in payload["f2"].values())
    assert all(value >= 1.0 for value in payload["vif"].values())


def test_plssem_bootstrap_determinism_and_aliases():
    data = _frame(_load_sem_fixture())
    ref = _reference()["plspm"]
    first = plssem(PLS_MODEL, data, n_boot=12, seed=7, alpha=0.1)
    second = plssem(PLS_MODEL, data, n_boot=12, seed=7, alpha=0.1)
    payload = first.to_dict()
    boot = payload["bootstrap"]
    assert boot["n_boot"] == 12 and boot["seed"] == 7
    assert set(boot["paths"]) == {
        "m~x", "m~skill", "y~m", "y~skill", "y~x"
    }
    for record in boot["paths"].values():
        assert len(record["values"]) == 12
        assert np.isfinite(record["se"]) and record["se"] > 0.0
        assert record["ci_lower"] < record["ci_upper"]
        assert record["pvalue"] == pytest.approx(record["pvalue"])
    assert boot["paths"]["m~x"]["values"] == second.to_dict()["bootstrap"][
        "paths"
    ]["m~x"]["values"]
    path_row = payload["paths"][0]
    assert path_row["se"] == path_row["bootstrap_se"]
    assert path_row["ci_lower"] < path_row["est"] < path_row["ci_upper"]
    assert payload["outer_model"][0]["loading_se"] == pytest.approx(
        boot["loadings"]["skill/t1"]["se"]
    )
    no_boot = plssem(PLS_MODEL, data, n_boot=0)
    assert no_boot.to_dict()["bootstrap"] is None
    assert plssem(PLS_MODEL, data, scheme="centroid").converged
    assert plssem(PLS_MODEL, data, scheme="factorial").converged
    scaled_false = plssem(PLS_MODEL, data, scaling=False)
    assert scaled_false.converged
    assert scaled_false.gof != pytest.approx(first.gof, rel=1e-4)
    for alias in (sem_pls,):
        alias_result = alias(PLS_MODEL, data)
        assert alias_result.gof == pytest.approx(first.gof, rel=1e-8)


def test_plssem_mode_b_single_indicator_and_diagnostics():
    rng = np.random.default_rng(31)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = x1 + 0.6 * x2 + rng.normal(scale=0.5, size=n)
    y = 0.7 * z + rng.normal(scale=0.5, size=n)
    a1 = z + rng.normal(scale=0.4, size=n)
    a2 = z + rng.normal(scale=0.4, size=n)
    data = {"a1": a1, "a2": a2, "x1": x1, "x2": x2, "z": z, "y": y}
    result = plssem(
        """z <~ a1 + a2
z ~ x1 + x2
y ~ z""",
        data,
    )
    payload = result.to_dict()
    rel = payload["reliability"]["z"]
    assert rel["mode"] == "B"
    assert rel["ave"] == rel["composite_reliability"] == rel["cronbach_alpha"] == 0.0
    assert 0.0 < rel["min_loading"] < rel["max_loading"]
    assert payload["validity"]["fornell_larcker"]["z"]["z"] == 1.0
    assert payload["f2"]["y~z"] > 0.0
    assert payload["vif"]["y~z"] == pytest.approx(1.0)

    two_blocks = {"p1": a1, "p2": a2, "q1": x1, "q2": x2}
    htmt_res = plssem(
        """P =~ p1 + p2
Q =~ q1 + q2""",
        two_blocks,
    )
    htmt_payload = htmt_res.to_dict()
    keys = list(htmt_payload["validity"]["htmt"])
    assert keys == ["P/Q"]
    R = np.corrcoef(np.column_stack([a1, a2, x1, x2]).T)
    het = np.abs(R[:2, 2:])
    denom = math.sqrt(
        float(np.abs(R[0, 1])) * float(np.abs(R[2, 3]))
    )
    expected_htmt = float(np.mean(het) / denom)
    assert htmt_payload["validity"]["htmt"]["P/Q"] == pytest.approx(
        expected_htmt, rel=1e-10
    )
    assert htmt_payload["paths"] == []


def test_plssem_errors_and_missing_rows():
    data = _frame(_load_sem_fixture())
    with pytest.raises(ValueError):
        plssem(PLS_MODEL, data, scheme="unknown")
    with pytest.raises(ValueError):
        plssem(PLS_MODEL, data, alpha=0.0)
    with pytest.raises(ValueError):
        plssem(PLS_MODEL + "\nobserved =~ missing_indicator", data)
    with pytest.raises(ValueError):
        plssem(PLS_MODEL + "\nindirect := x * skill", data)
    with pytest.raises(ValueError):
        plssem("y ~ z + missing_latent", data)
    with pytest.raises(ValueError):
        plssem("t1 =~ t2 + a1\nunknown ~ t1", {"t1": np.arange(5.0), "t2": np.arange(5.0)})
    with pytest.raises(ValueError):
        plssem(
            "z <~ a1 + a2\nz ~ a1",
            {"a1": np.arange(5.0), "a2": np.arange(5.0)},
        )
    constant = dict(data)
    constant["t1"] = np.ones_like(constant["t1"])
    with pytest.raises(ValueError):
        plssem(PLS_MODEL, constant)
    with pytest.raises(ValueError):
        plssem(PLS_MODEL, data, max_iter=0)
    with pytest.raises(ValueError):
        plssem(
            """P =~ p1 + p2
P =~ q1""",
            {"p1": data["t1"], "p2": data["t2"], "q1": data["t3"]},
        )

    clean = _frame(_load_sem_fixture())
    clean["t1"] = clean["t1"].copy()
    clean["t1"][0] = np.nan
    clean["m"] = clean["m"].copy()
    clean["m"][10] = np.nan
    missing = plssem(PLS_MODEL, clean)
    assert missing.n_obs == clean["t1"].size - 2
    assert missing.to_dict()["reliability"]["skill"]["ave"] > 0.0

def test_cbsem_one_factor_keeps_variances_positive_and_converges():
    rng = np.random.default_rng(7)
    n = 160
    factor = rng.normal(size=n)
    data = {
        "x1": factor + rng.normal(scale=0.4, size=n),
        "x2": factor + rng.normal(scale=0.4, size=n),
        "x3": factor + rng.normal(scale=0.4, size=n),
        "y": 0.6 * factor + rng.normal(scale=0.5, size=n),
    }
    result = cbsem("f =~ x1 + x2 + x3\ny ~ f", data)
    table = _params(result)
    variances = [row["est"] for row in result.params if row["op"] == "~~"]
    assert all(value > 0.0 for value in variances)
    assert table[("y", "~", "f")]["est"] == pytest.approx(0.6, abs=0.1)
    assert result.fit["cfi"] > 0.9
    assert all(np.all(np.linalg.eigvalsh(result.implied_cov) > 0.0) for _ in [0])
