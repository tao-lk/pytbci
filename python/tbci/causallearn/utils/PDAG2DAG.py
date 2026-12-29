from copy import deepcopy

import numpy as np

from tbci.causallearn.graph.Edge import Edge
from tbci.causallearn.graph.Endpoint import Endpoint
from tbci.causallearn.graph.GeneralGraph import GeneralGraph


def pdag2dag(G: GeneralGraph) -> GeneralGraph:
    """
    Convert a PDAG to its corresponding DAG

    Parameters
    ----------
    G : Partially Direct Acyclic Graph

    Returns
    -------
    Gd : Direct Acyclic Graph
    """
    # first create a DAG that contains all the directed edges in PDAG
    Gd = deepcopy(G)
    gd_nodes = Gd.get_nodes()
    edges = Gd.get_graph_edges()
    for edge in edges:
        if not ((edge.endpoint1 == Endpoint.ARROW and edge.endpoint2 == Endpoint.TAIL) or (
                edge.endpoint1 == Endpoint.TAIL and edge.endpoint2 == Endpoint.ARROW)):
            Gd.remove_edge(edge)

    Gp = deepcopy(G)
    graph = Gp.graph
    num_vars = Gp.num_vars
    removed = set()
    while len(removed) < num_vars:
        progressed = False
        for i in range(num_vars):
            if i in removed:
                continue
            # Xi has no outgoing edges: column i has no 1 to any remaining node
            has_outgoing = False
            for k in range(num_vars):
                if k not in removed and graph[k, i] == 1:
                    has_outgoing = True
                    break
            if has_outgoing:
                continue
            col_neg = np.where(graph[:, i] == -1)[0]
            row_neg = np.where(graph[i, :] == -1)[0]
            row_pos = np.where(graph[i, :] == 1)[0]
            col_pos = np.where(graph[:, i] == 1)[0]
            Nx = sorted(
                int(index) for index in set(col_neg.tolist()) & set(row_neg.tolist())
                if index not in removed
            )
            Ax = set(int(index) for index in set(row_pos.tolist()) | set(col_pos.tolist())
                     if index not in removed)
            Ax.update(Nx)
            if not Nx or _check2(graph, Nx, Ax):
                for index in Nx:
                    Gd.add_edge(
                        Edge(gd_nodes[index], gd_nodes[i], Endpoint.TAIL, Endpoint.ARROW)
                    )
                removed.add(i)
                progressed = True
        if not progressed:
            raise ValueError("The input PDAG cannot be extended to a DAG.")

    return Gd


def _check2(graph, Nx, Ax):
    """Return 1 when every pair inside each node's Ax neighborhood is adjacent."""
    for node in Nx:
        for other in Ax:
            if other != node and graph[node, other] == 0:
                return 0
    return 1


def check2(G: GeneralGraph, Nx, Ax):
    return _check2(G.graph, list(Nx), set(int(index) for index in Ax))