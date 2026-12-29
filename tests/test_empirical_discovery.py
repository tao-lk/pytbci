"""Unit tests for pure NumPy PC causal discovery."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tbci.empirical import (
    PCResult,
    UnsupportedOperation,
    fisher_z_pvalue,
    is_unsupported,
    pc_algorithm,
)


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _skeleton_pairs(res):
    d = res.skeleton.shape[0]
    pairs = set()
    for i in range(d):
        for j in range(i + 1, d):
            if res.skeleton[i, j] == 1:
                pairs.add((res.variables[i], res.variables[j]))
    return pairs


def test_fisher_z_pvalue_marginal_and_conditional():
    rng = np.random.default_rng(81)
    n = 400
    x = rng.normal(size=n)
    y = 0.6 * x + rng.normal(size=n)
    z = rng.normal(size=n)
    data = np.column_stack([x, y, z])
    corr = np.corrcoef(data, rowvar=False)
    r = corr[0, 1]
    ze = math.atanh(r) * math.sqrt(n - 3)
    expected = 2.0 * (1.0 - _normal_cdf(abs(ze)))
    assert fisher_z_pvalue(data, 0, 1, []) == pytest.approx(expected, abs=1e-12)
    assert fisher_z_pvalue(data, 0, 1, [2]) > 0.0
    assert fisher_z_pvalue(data, 0, 1, [2]) <= 1.0

    # Conditioning on a strong common cause removes the marginal association.
    a = rng.normal(size=n)
    b = a + rng.normal(scale=0.2, size=n)
    c = a + rng.normal(scale=0.2, size=n)
    tri = np.column_stack([b, c, a])
    marginal = fisher_z_pvalue(tri, 0, 1, [])
    conditional = fisher_z_pvalue(tri, 0, 1, [2])
    assert marginal < 1e-6
    assert conditional > 0.01


def test_pc_chain_has_undirected_skeleton_and_no_collider():
    rng = np.random.default_rng(82)
    n = 600
    x1 = rng.normal(size=n)
    x2 = 0.9 * x1 + rng.normal(scale=0.6, size=n)
    x3 = 0.9 * x2 + rng.normal(scale=0.6, size=n)
    data = np.column_stack([x1, x2, x3])
    res = pc_algorithm(data)
    assert isinstance(res, PCResult)
    assert not is_unsupported(res)
    assert _skeleton_pairs(res) == {("x1", "x2"), ("x2", "x3")}
    assert res.edges == []
    assert set(res.undirected_edges) == {("x1", "x2"), ("x2", "x3")}
    assert res.n_edges == 2
    assert res.variables == ["x1", "x2", "x3"]
    assert ("x1", "x3") in res.separating_sets or ("x3", "x1") in res.separating_sets
    assert res.n_obs == n
    payload = res.to_dict()
    assert payload["n_edges"] == 2
    assert payload["skeleton"] == res.skeleton.tolist()
    assert "PC algorithm" in res.summary()
    assert res["n_obs"] == n


def test_pc_recovers_collider_and_meek_propagation():
    rng = np.random.default_rng(83)
    n = 1200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = x1 + x2 + rng.normal(scale=0.4, size=n)
    x4 = 0.8 * x3 + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame({"X": x1, "Y": x2, "Z": x3, "W": x4})
    res = pc_algorithm(frame)
    assert not is_unsupported(res)
    assert _skeleton_pairs(res) == {
        ("X", "Z"), ("Y", "Z"), ("Z", "W")
    }
    assert set(res.edges) == {("X", "Z"), ("Y", "Z"), ("Z", "W")}
    assert res.undirected_edges == []
    assert res.n_obs == n
    assert res.variables == ["X", "Y", "Z", "W"]
    assert res.max_cond_size is None
    assert len(res.orientation_conflicts) == 0


def test_pc_independent_variables_have_empty_graph():
    rng = np.random.default_rng(84)
    data = rng.normal(size=(500, 4))
    res = pc_algorithm(data, alpha=0.01)
    assert not is_unsupported(res)
    assert _skeleton_pairs(res) == set()
    assert res.edges == []
    assert res.undirected_edges == []
    assert res.n_edges == 0
    assert res.alpha == 0.01


def test_pc_background_knowledge_and_missing_rows():
    rng = np.random.default_rng(85)
    n = 800
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = x1 + x2 + rng.normal(scale=0.4, size=n)
    x4 = 0.8 * x3 + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame({"X": x1, "Y": x2, "Z": x3, "W": x4})
    frame.loc[3, "X"] = np.nan
    frame.loc[7, "W"] = np.nan

    base = pc_algorithm(frame)
    assert base.n_obs == n - 2
    assert set(base.edges) == {("X", "Z"), ("Y", "Z"), ("Z", "W")}

    forbidden = pc_algorithm(frame, forbidden=[("X", "Z")])
    assert not is_unsupported(forbidden)
    assert ("X", "Z") not in _skeleton_pairs(forbidden)

    independent = rng.normal(size=(400, 2))
    required = pc_algorithm(
        independent, required=[("x1", "x2")], alpha=0.001
    )
    assert not is_unsupported(required)
    assert ("x1", "x2") in _skeleton_pairs(required)
    assert ("x1", "x2") in required.edges

    selected = pc_algorithm(frame, variables=["X", "Z", "W"])
    assert selected.variables == ["X", "Z", "W"]
    assert set(selected.edges) <= {
        ("X", "Z"), ("Y", "Z"), ("Z", "W")
    }
    assert _skeleton_pairs(selected) <= {("X", "Z"), ("Z", "W")}


def test_pc_graceful_refusals_and_input_errors():
    rng = np.random.default_rng(86)
    data = rng.normal(size=(200, 3))
    assert isinstance(pc_algorithm(data, ci_test="chisq"), UnsupportedOperation)
    assert isinstance(pc_algorithm(data, ci_test="g_test"), UnsupportedOperation)
    assert isinstance(
        pc_algorithm(data, collider_conflict="last"), UnsupportedOperation
    )
    assert is_unsupported(
        pc_algorithm(pd.DataFrame({"a": ["x", "y"] * 10, "b": rng.normal(size=20)}))
    )
    assert is_unsupported(
        pc_algorithm(np.array([["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"], ["i", "j"]]))
    )
    assert is_unsupported(pc_algorithm(data[:, :1]))
    assert is_unsupported(pc_algorithm(data[:4]))
    constant = data.copy()
    constant[:, 1] = 2.0
    assert is_unsupported(pc_algorithm(constant))
    duplicated = np.column_stack([data[:, 0], data[:, 0], data[:, 2]])
    assert is_unsupported(pc_algorithm(duplicated))

    frame = pd.DataFrame(data, columns=["a", "b", "c"])
    frame.loc[2, "b"] = np.nan
    assert is_unsupported(pc_algorithm(frame[:5]))
    assert pc_algorithm(frame).n_obs == 199

    with pytest.raises(ValueError):
        pc_algorithm(data, alpha=0.0)
    with pytest.raises(ValueError):
        pc_algorithm(data, alpha=1.0)
    with pytest.raises(ValueError):
        pc_algorithm(data, max_cond_size=-1)
    with pytest.raises(ValueError):
        pc_algorithm(frame, variables=["a", "missing"])
    with pytest.raises(ValueError):
        pc_algorithm(data, variables=["a", "b"])

def test_fisher_z_pvalues_rust_batch_matches_python():
    pytest.importorskip("tbci._tbci")
    from tbci.empirical import fisher_z_pvalues

    rng = np.random.default_rng(87)
    n = 500
    latent = rng.normal(size=n)
    data = np.column_stack([
        latent + rng.normal(size=n),
        latent + rng.normal(scale=0.7, size=n),
        rng.normal(size=n),
        latent - rng.normal(size=n),
        rng.normal(size=n),
    ])
    corr = np.corrcoef(data, rowvar=False)
    queries = []
    for i in range(5):
        for j in range(i + 1, 5):
            rest = [k for k in range(5) if k not in (i, j)]
            queries.append((i, j, []))
            queries.append((i, j, [rest[0]]))
            queries.append((i, j, rest[:2]))
    rust = fisher_z_pvalues(corr, n, queries, backend="rust")
    python = fisher_z_pvalues(corr, n, queries, backend="python")
    assert rust.shape == python.shape == (len(queries),)
    np.testing.assert_allclose(rust, python, rtol=1e-12, atol=1e-13)
    one = fisher_z_pvalue(data, 0, 1, [2], backend="rust")
    one_py = fisher_z_pvalue(data, 0, 1, [2], backend="python")
    assert one == pytest.approx(one_py, abs=1e-13)
    auto = fisher_z_pvalues(corr, n, queries, backend="auto")
    np.testing.assert_allclose(auto, python, rtol=1e-12, atol=1e-13)

    with pytest.raises(ValueError):
        fisher_z_pvalues(corr, n, queries, backend="unknown")
    with pytest.raises(ValueError):
        fisher_z_pvalues(corr[:2], n, queries)


def test_rust_pc_skeleton_matches_python_with_background_knowledge():
    pytest.importorskip("tbci._tbci")
    rng = np.random.default_rng(88)
    n = 1200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = x1 + 0.8 * x2 + rng.normal(scale=0.4, size=n)
    x4 = 0.7 * x3 + rng.normal(scale=0.5, size=n)
    x5 = x2 + rng.normal(scale=0.6, size=n)
    frame = pd.DataFrame({"X1": x1, "X2": x2, "X3": x3, "X4": x4, "X5": x5})

    cases = [
        {},
        {"forbidden": [("X1", "X3")]},
        {"required": [("X1", "X5")], "alpha": 0.001},
        {"max_cond_size": 2, "forbidden": [("X2", "X3")],
         "required": [("X1", "X3")]},
    ]
    for kwargs in cases:
        py = pc_algorithm(frame, backend="python", **kwargs)
        rs = pc_algorithm(frame, backend="rust", **kwargs)
        auto = pc_algorithm(frame, backend="auto", **kwargs)
        assert rs.backend == "rust"
        assert auto.backend == "rust"
        np.testing.assert_array_equal(rs.skeleton, py.skeleton)
        np.testing.assert_array_equal(rs.cpdag, py.cpdag)
        assert rs.edges == py.edges
        assert rs.undirected_edges == py.undirected_edges
        assert rs.separating_sets == py.separating_sets
        assert rs.orientation_conflicts == py.orientation_conflicts
        assert rs.variables == py.variables
        assert rs.n_obs == py.n_obs
        assert rs.to_dict()["backend"] == "rust"
    with pytest.raises(ValueError):
        pc_algorithm(frame, backend="unknown")
