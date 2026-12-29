"""Tests for the adapted causal discovery package and its progress reporting."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tbci.causallearn._optional import optional_import


def _ticks():
    calls = []

    def cb(done, total, info=None):
        calls.append((int(done), int(total), dict(info or {})))

    return calls, cb


def _chain_data(n=120, p=5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    for j in range(1, p):
        x[:, j] += 0.7 * x[:, j - 1]
    return x


def test_optional_import_reports_install_hint():
    with pytest.raises(ImportError) as excinfo:
        optional_import("tbci_missing_optional_module", "demo", extra="discovery")
    text = str(excinfo.value)
    assert "demo" in text
    assert "discovery" in text


def test_top_level_import_is_lazy():
    code = (
        "import sys, tbci.causallearn as cl; "
        "assert 'scipy' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "print('ok')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "ok"


def test_public_surface_resolves():
    import tbci.causallearn as cl

    assert callable(cl.pc)
    assert callable(cl.fci)
    assert callable(cl.ges)
    assert callable(cl.boss)
    assert callable(cl.grasp)
    assert callable(cl.bic_exact_search)
    assert cl.DirectLiNGAM is not None
    assert cl.ICALiNGAM is not None
    assert callable(cl.CIT)


def test_algos_report_progress():
    pytest.importorskip("networkx")
    pytest.importorskip("statsmodels")
    from tbci.causallearn.search.ConstraintBased.FCI import fci
    from tbci.causallearn.search.ConstraintBased.PC import pc
    from tbci.causallearn.search.PermutationBased.BOSS import boss
    from tbci.causallearn.search.PermutationBased.GRaSP import grasp
    from tbci.causallearn.search.ScoreBased.ExactSearch import bic_exact_search
    from tbci.causallearn.search.ScoreBased.GES import ges

    x = _chain_data()
    runners = [
        lambda cb: pc(x, show_progress=False, progress=cb),
        lambda cb: fci(x, show_progress=False, progress=cb),
        lambda cb: ges(x, score_func="local_score_BIC_from_cov", progress=cb),
        lambda cb: boss(x, verbose=False, progress=cb),
        lambda cb: grasp(x, verbose=False, progress=cb),
        lambda cb: bic_exact_search(x, search_method="astar", progress=cb),
        lambda cb: bic_exact_search(x, search_method="dp", progress=cb),
    ]
    for runner in runners:
        calls, cb = _ticks()
        runner(cb)
        assert calls
        assert all(done <= total for done, total, _ in calls)


def test_lingam_reports_progress():
    pytest.importorskip("sklearn")
    from tbci.causallearn.search.FCMBased.lingam import DirectLiNGAM, ICALiNGAM

    x = _chain_data(n=100, p=4, seed=3)
    calls, cb = _ticks()
    DirectLiNGAM(random_state=0).fit(x, progress=cb)
    assert calls and calls[-1][0] == calls[-1][1]

    calls, cb = _ticks()
    ICALiNGAM(random_state=0, max_iter=50).fit(x, progress=cb)
    assert calls and calls[-1][0] == calls[-1][1]


def test_graph_transform_invariants():
    from tbci.causallearn.graph.Dag import Dag
    from tbci.causallearn.graph.GraphNode import GraphNode
    from tbci.causallearn.utils.DAG2CPDAG import dag2cpdag
    from tbci.causallearn.utils.PDAG2DAG import pdag2dag

    nodes = [GraphNode("X%d" % i) for i in range(4)]
    g = Dag(nodes)
    for i in range(1, 4):
        g.add_directed_edge(nodes[i - 1], nodes[i])
    cpdag = dag2cpdag(g)
    matrix = np.asarray(cpdag.graph)
    assert matrix.shape == (4, 4)
    assert np.all(np.diag(matrix) == 0)
    assert np.count_nonzero(matrix) == 6

    dag = pdag2dag(cpdag)
    assert dag is not None
    assert np.asarray(dag.graph).shape == (4, 4)