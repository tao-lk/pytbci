import numpy as np

from tbci.causallearn.graph.Dag import Dag
from tbci.causallearn.graph.Edge import Edge
from tbci.causallearn.graph.Endpoint import Endpoint
from tbci.causallearn.graph.GeneralGraph import GeneralGraph


def dag2cpdag(G: Dag) -> GeneralGraph:
    """
    Convert a DAG to its corresponding PDAG

    Parameters
    ----------
    G : Direct Acyclic Graph

    Returns
    -------
    CPDAG : Completed Partially Direct Acyclic Graph

    Authors
    -------
    Yuequn Liu@dmirlab, Wei Chen@dmirlab, Kun Zhang@CMU
    """

    # order the edges in G
    nodes_order = list(
        map(lambda x: G.node_map[x], G.get_causal_ordering())
    )  # Perform a topological sort on the nodes of G
    # nodes_order(1) is the node which has the highest order
    # nodes_order(N) is the node which has the lowest order
    edges_order = []
    M = G.get_num_edges()  # the number of edges in this DAG
    N = G.get_num_nodes()  # the number of nodes in this DAG
    graph = G.graph
    row_ones = [np.where(graph[i, :] == 1)[0] for i in range(N)]
    while len(edges_order) < M:
        j = None
        for ny in range(N - 1, -1, -1):
            j_candidate = nodes_order[ny]
            if len(row_ones[j_candidate]) != 0:
                if edges_order:
                    inci = {a for a, b in edges_order if b == j_candidate}
                    inci_all = set(row_ones[j_candidate].tolist())
                    if inci_all - inci:
                        j = j_candidate
                        break
                else:
                    j = j_candidate
                    break
        if j is None:
            raise ValueError("Unable to order edges of the input DAG.")

        existing_pairs = set(edges_order) if edges_order else None
        i = None
        for nx in range(N):
            i_candidate = nodes_order[nx]
            if edges_order:
                if (
                    (i_candidate, j) not in existing_pairs
                    and graph[j, i_candidate] == 1
                ):
                    i = i_candidate
                    break
            else:
                if graph[j, i_candidate] == 1:
                    i = i_candidate
                    break
        if i is None:
            raise ValueError("Unable to order edges of the input DAG.")
        edges_order.append((i, j))

    ## ----------------------------------------------------------------
    sign_edges = [0] * M  # 0 means unknown, 1 means compelled, -1 means reversible
    edge_index = {edge: index for index, edge in enumerate(edges_order)}
    incoming_to = {}
    for index, (_, child) in enumerate(edges_order):
        incoming_to.setdefault(child, []).append(index)

    while 0 in sign_edges:
        ss = 0
        for m in range(
            M - 1, -1, -1
        ):  # let x->y be the lowest ordered edge that is labeled "unknown"
            if sign_edges[m] == 0:
                i, j = edges_order[m]
                break

        incoming_i = incoming_to.get(i, [])
        for idx in incoming_i:
            if sign_edges[idx] == 1:
                k = edges_order[idx][0]
                if graph[j, k] != 1:  # if w is not a parent of y
                    for id_ in incoming_to.get(j, []):
                        sign_edges[id_] = 1
                    ss = 1
                    break
                else:
                    pair_index = edge_index.get((k, j))
                    if pair_index is not None:
                        sign_edges[pair_index] = 1
        if ss:
            continue

        z = set(row_ones[j].tolist())
        row_i = graph[i, :]
        cond_set = set(np.where((row_i == 0) | (row_i == -1))[0].tolist())
        cond_set |= set(
            np.where((row_i == -1) & (graph[:, i] == -1))[0].tolist()
        )
        if (z - {i}) & cond_set:
            pair_index = edge_index.get((i, j))
            if pair_index is not None:
                sign_edges[pair_index] = 1
            for id_ in incoming_to.get(j, []):
                if sign_edges[id_] == 0:
                    sign_edges[id_] = 1
        else:
            pair_index = edge_index.get((i, j))
            if pair_index is not None:
                sign_edges[pair_index] = -1
            for id_ in incoming_to.get(j, []):
                if sign_edges[id_] == 0:
                    sign_edges[id_] = -1

    # create CPDAG according the labelled edge
    nodes = G.get_nodes()
    CPDAG = GeneralGraph(nodes)
    for m in range(M):
        i, j = edges_order[m]
        if sign_edges[m] == 1:
            CPDAG.add_edge(
                Edge(
                    nodes[i],
                    nodes[j],
                    Endpoint.TAIL,
                    Endpoint.ARROW,
                )
            )
        else:
            CPDAG.add_edge(
                Edge(
                    nodes[i],
                    nodes[j],
                    Endpoint.TAIL,
                    Endpoint.TAIL,
                )
            )

    return CPDAG