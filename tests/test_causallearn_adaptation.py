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

    required = {
        "pc", "pc_alg", "fci", "cdnod", "ges", "dges", "boss", "grasp",
        "bic_exact_search", "calm", "CALM", "ANM", "PNL", "DirectLiNGAM",
        "ICALiNGAM", "RCD", "CIT", "FisherZ", "KCI", "FastKCI", "RCIT",
        "GeneralGraph", "Dag", "Graph", "CausalGraph", "GraphNode", "Edge",
        "Endpoint", "dag2cpdag", "dag2pag", "pdag2dag", "fas", "meek",
        "skeleton_discovery", "BackgroundKnowledge", "GraphUtils",
        "local_score_BIC", "local_score_BIC_from_cov", "LocalScoreClass",
        "load_dataset", "lingam", "CAMUV",
    }
    assert len(cl.__all__) >= 200
    assert required <= set(cl.__all__)
    for name in (
        "pc", "fci", "cdnod", "ges", "boss", "grasp", "bic_exact_search",
        "DirectLiNGAM", "ICALiNGAM", "CIT", "GeneralGraph", "CausalGraph",
        "dag2cpdag", "pdag2dag", "local_score_BIC_from_cov",
        "BackgroundKnowledge", "load_dataset",
    ):
        assert getattr(cl, name) is not None
    assert cl.lingam.DirectLiNGAM is cl.DirectLiNGAM
    assert cl.CAMUV.__name__.endswith(".CAMUV")


def test_shortcut_mapping_targets_exist():
    import ast
    from pathlib import Path

    import tbci.causallearn as cl

    root = Path(__file__).resolve().parents[1] / "python"
    for name, (module_name, attribute) in cl._EXPORTS.items():
        base = root.joinpath(*module_name.split("."))
        source = base.with_suffix(".py")
        package = base / "__init__.py"
        if source.exists():
            tree = ast.parse(source.read_text(encoding="utf-8"))
            defs = {
                node.name for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
            }
            assert attribute in defs or attribute in tree_names(tree), (name, module_name)
        else:
            assert package.exists(), (name, module_name)
    for module_name in cl._MODULE_SHORTCUTS.values():
        path = root.joinpath(*module_name.split("."))
        assert path.with_suffix(".py").exists() or (path / "__init__.py").exists()


def tree_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return names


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