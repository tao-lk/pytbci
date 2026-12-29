from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy import ndarray
from typing import List

from tbci.causallearn.graph.GraphClass import CausalGraph
from tbci.causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from tbci.causallearn.utils.PCUtils.Helper import append_value
from tbci.causallearn.utils.cit import CIT
from tbci.shared.progress import report, resolve_progress


def skeleton_discovery(
    data: ndarray,
    alpha: float,
    indep_test: CIT,
    stable: bool = True,
    background_knowledge: BackgroundKnowledge | None = None,
    verbose: bool = False,
    show_progress: bool = True,
    node_names: List[str] | None = None, max_k=None,
    progress=None,
) -> CausalGraph:
    """
    Perform skeleton discovery

    Parameters
    ----------
    data : data set (numpy ndarray), shape (n_samples, n_features). The input data, where n_samples is the number of
            samples and n_features is the number of features.
    alpha: float, desired significance level of independence tests (p_value) in (0,1)
    indep_test : class CIT, the independence test being used
            [fisherz, chisq, gsq, mv_fisherz, kci]
           - fisherz: Fisher's Z conditional independence test
           - chisq: Chi-squared conditional independence test
           - gsq: G-squared conditional independence test
           - mv_fisherz: Missing-value Fishers'Z conditional independence test
           - kci: Kernel-based conditional independence test
    stable : run stabilized skeleton discovery if True (default = True)
    background_knowledge : background knowledge
    verbose : True iff verbose output should be printed.
    show_progress : True iff the algorithm progress should be show in console.
    node_names: Shape [n_features]. The name for each feature (each feature is represented as a Node in the graph, so it's also the node name)
    progress : None, bool or callable following the tbci progress contract; overrides show_progress.

    Returns
    -------
    cg : a CausalGraph object. Where cg.G.graph[j,i]=0 and cg.G.graph[i,j]=1 indicates  i -> j ,
                    cg.G.graph[i,j] = cg.G.graph[j,i] = -1 indicates i -- j,
                    cg.G.graph[i,j] = cg.G.graph[j,i] = 1 indicates i <-> j.

    """

    assert type(data) == np.ndarray
    assert 0 < alpha < 1

    no_of_var = data.shape[1]
    cg = CausalGraph(no_of_var, node_names)
    cg.set_ind_test(indep_test)
    reporter = resolve_progress(
        progress if progress is not None else show_progress, "pc_skeleton"
    )
    ci_test = cg.ci_test
    graph = cg.G
    nodes = graph.nodes

    depth = -1
    while cg.max_degree() - 1 > depth:
        depth += 1
        if max_k is not None and depth > max_k:
            break
        edge_removal = []
        for x in range(no_of_var):
            report(reporter, x + 1, no_of_var, {"stage": "skeleton", "depth": depth})
            Neigh_x = cg.neighbors(x)
            if len(Neigh_x) < depth - 1:
                continue
            for y in Neigh_x:
                knowledge_ban_edge = False
                independence_found = False
                sepsets = set()
                if background_knowledge is not None and (
                        background_knowledge.is_forbidden(nodes[x], nodes[y])
                        and background_knowledge.is_forbidden(nodes[y], nodes[x])):
                    knowledge_ban_edge = True
                if knowledge_ban_edge:
                    if not stable:
                        edge1 = graph.get_edge(nodes[x], nodes[y])
                        if edge1 is not None:
                            graph.remove_edge(edge1)
                        edge2 = graph.get_edge(nodes[y], nodes[x])
                        if edge2 is not None:
                            graph.remove_edge(edge2)
                        # The edge is removed because of the background knowledge, not
                        # because a separating set was found, so no sepset is recorded
                        break
                    else:
                        edge_removal.append((x, y))  # after all conditioning sets at
                        edge_removal.append((y, x))  # depth l have been considered

                Neigh_x_noy = [node for node in Neigh_x if node != y]
                for S in combinations(Neigh_x_noy, depth):
                    p = ci_test(x, y, S)
                    if p > alpha:
                        independence_found = True
                        if verbose:
                            print('%d ind %d | %s with p-value %f\n' % (x, y, S, p))
                        if not stable:
                            edge1 = graph.get_edge(nodes[x], nodes[y])
                            if edge1 is not None:
                                graph.remove_edge(edge1)
                            edge2 = graph.get_edge(nodes[y], nodes[x])
                            if edge2 is not None:
                                graph.remove_edge(edge2)
                            append_value(cg.sepset, x, y, S)
                            append_value(cg.sepset, y, x, S)
                            break
                        else:
                            edge_removal.append((x, y))  # after all conditioning sets at
                            edge_removal.append((y, x))  # depth l have been considered
                            for s in S:
                                sepsets.add(s)
                    else:
                        if verbose:
                            print('%d dep %d | %s with p-value %f\n' % (x, y, S, p))
                if knowledge_ban_edge and not independence_found:
                    continue
                if (x, y) in edge_removal or not graph.get_edge(nodes[x], nodes[y]):
                    append_value(cg.sepset, x, y, tuple(sepsets))
                    append_value(cg.sepset, y, x, tuple(sepsets))

        for (x, y) in list(set(edge_removal)):
            edge1 = graph.get_edge(nodes[x], nodes[y])
            if edge1 is not None:
                graph.remove_edge(edge1)

    return cg