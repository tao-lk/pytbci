"""Graph panels for causal discovery results and causal-learn graph objects."""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _pc_edges(source, variables):
    names = [str(name) for name in (getattr(source, "variables", None) or variables or [])]
    edges = []
    for item in getattr(source, "edges", []) or []:
        if isinstance(item, dict):
            a = str(item.get("source", item.get("from", "")))
            b = str(item.get("target", item.get("to", "")))
        else:
            a, b = str(item[0]), str(item[1])
        edges.append({"source": a, "target": b, "kind": "directed", "directed": True})
    for item in getattr(source, "undirected_edges", []) or []:
        if isinstance(item, dict):
            a = str(item.get("source", item.get("from", "")))
            b = str(item.get("target", item.get("to", "")))
        else:
            a, b = str(item[0]), str(item[1])
        edges.append({"source": a, "target": b, "kind": "undirected", "directed": False})
    return names, edges


def _causallearn_edges(source, variables):
    names = list(getattr(source, "get_node_names", lambda: [])() or variables or [])
    graph = getattr(source, "graph", None)
    if graph is None:
        return names, []
    mat = np.asarray(graph, dtype=int)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("causal-learn graph matrix must be square")
    count = mat.shape[0]
    if not names:
        names = ["X%d" % (i + 1) for i in range(count)]
    edges = []
    for i in range(count):
        for j in range(i + 1, count):
            a, b = int(mat[i, j]), int(mat[j, i])
            if a == 0 and b == 0:
                continue
            source_idx, target_idx = i, j
            if a == -1 and b == 1:
                kind = "directed"
            elif a == 1 and b == -1:
                source_idx, target_idx = j, i
                kind = "directed"
            elif a == -1 and b == -1:
                kind = "undirected"
            elif a in (4, 5) or b in (4, 5):
                kind = "bidirected" if (a == 4 and b == 4) or (a == 5 and b == 5) else "directed"
                if a == 4 and b == 1:
                    source_idx, target_idx = j, i
                elif a == 5 and b == 4:
                    source_idx, target_idx = j, i
            elif a == 2 or b == 2:
                kind = "circle"
            else:
                kind = "directed"
                if a != 0 and b == 0:
                    source_idx, target_idx = i, j
                elif b != 0 and a == 0:
                    source_idx, target_idx = j, i
            edges.append({
                "source": names[source_idx], "target": names[target_idx],
                "kind": kind, "directed": kind == "directed",
            })
    return names, edges


def _matrix_edges(matrix, variables):
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("adjacency matrix must be square")
    count = mat.shape[0]
    names = [str(name) for name in (variables or ["X%d" % (i + 1) for i in range(count)])]
    if len(names) != count:
        raise ValueError("variables must match the adjacency matrix dimension")
    symmetric = np.allclose(mat, mat.T)
    edges = []
    for i in range(count):
        for j in range(i + 1, count):
            a = float(mat[i, j])
            b = float(mat[j, i])
            if a == 0.0 and b == 0.0:
                continue
            if symmetric or (a != 0.0 and b != 0.0 and abs(a - b) < 1e-12):
                edges.append({
                    "source": names[i], "target": names[j],
                    "kind": "undirected", "directed": False,
                })
            elif a != 0.0 and b == 0.0:
                edges.append({
                    "source": names[i], "target": names[j],
                    "kind": "directed", "directed": True,
                })
            elif b != 0.0 and a == 0.0:
                edges.append({
                    "source": names[j], "target": names[i],
                    "kind": "directed", "directed": True,
                })
            else:
                edges.append({
                    "source": names[i], "target": names[j],
                    "kind": "directed", "directed": True,
                })
    return names, edges


def _parse_graph(source, variables):
    if isinstance(source, dict):
        names = [str(name) for name in (source.get("variables") or variables or [])]
        edges = []
        for item in source.get("edges", []) or []:
            if isinstance(item, dict):
                edges.append({
                    "source": str(item.get("source", item.get("from", ""))),
                    "target": str(item.get("target", item.get("to", ""))),
                    "kind": str(item.get("kind", "directed")),
                    "directed": bool(item.get("directed", item.get("kind", "directed") == "directed")),
                })
            else:
                edges.append({
                    "source": str(item[0]), "target": str(item[1]),
                    "kind": "directed", "directed": True,
                })
        for item in source.get("undirected_edges", []) or []:
            if isinstance(item, dict):
                a = str(item.get("source", item.get("from", "")))
                b = str(item.get("target", item.get("to", "")))
            else:
                a, b = str(item[0]), str(item[1])
            edges.append({"source": a, "target": b, "kind": "undirected", "directed": False})
        if not names:
            names = []
            for edge in edges:
                for endpoint in (edge["source"], edge["target"]):
                    if endpoint not in names:
                        names.append(endpoint)
        if edges or names:
            return names, edges
    if hasattr(source, "get_node_names") and hasattr(source, "graph"):
        return _causallearn_edges(source, variables)
    if hasattr(source, "edges") and hasattr(source, "undirected_edges"):
        return _pc_edges(source, variables)
    if hasattr(source, "cpdag") and not hasattr(source, "edges"):
        return _matrix_edges(source.cpdag, variables or getattr(source, "variables", None))
    if isinstance(source, (list, tuple)) and len(source) == 2 and isinstance(source[1], (list, tuple)):
        return _matrix_edges(source[0], list(source[1]))
    return _matrix_edges(source, variables)


def _layer_positions(names, edges):
    incoming = {name: set() for name in names}
    for edge in edges:
        if edge["kind"] == "directed" and edge["source"] in incoming and edge["target"] in incoming:
            incoming[edge["target"]].add(edge["source"])
    layer = {name: 0 for name in names}
    for _ in range(max(len(names), 1)):
        changed = False
        for name in names:
            preds = incoming[name]
            if not preds:
                continue
            candidate = max(layer[p] + 1 for p in preds)
            if candidate < len(names) and candidate > layer[name]:
                layer[name] = candidate
                changed = True
        if not changed:
            break
    grouped = {}
    for name in names:
        grouped.setdefault(layer[name], []).append(name)
    positions = {}
    max_layer = max(grouped) if grouped else 0
    for layer_index, members in grouped.items():
        x = 0.12 + 0.76 * (float(layer_index) / max(max_layer, 1))
        for row, name in enumerate(members):
            y = 0.5 if len(members) == 1 else 0.12 + 0.76 * (
                float(row) / max(len(members) - 1, 1)
            )
            positions[name] = (x, y)
    return positions


def _circle_positions(names):
    count = max(len(names), 1)
    positions = {}
    for index, name in enumerate(names):
        angle = 2.0 * np.pi * float(index) / float(count) + np.pi / 2.0
        positions[name] = (0.5 + 0.36 * np.cos(angle), 0.5 + 0.36 * np.sin(angle))
    return positions


class CausalGraphPlot(Panel):
    """Learned graph from PC, causal-learn or a plain adjacency matrix."""

    title = "Causal graph"

    def __init__(self, source, *, variables=None, layout="auto"):
        names, edges = _parse_graph(source, variables)
        if not names:
            raise ValueError("no variables found in graph source")
        for edge in edges:
            for endpoint in (edge["source"], edge["target"]):
                if endpoint not in names:
                    names.append(endpoint)
        self._names = list(names)
        self._edges = edges
        mode = str(layout).lower()
        all_directed = bool(edges) and all(edge["kind"] == "directed" for edge in edges)
        if mode == "auto":
            mode = "layered" if all_directed else "circle"
        if mode == "layered":
            positions = _layer_positions(self._names, edges)
            if not all_directed:
                positions = _circle_positions(self._names)
        else:
            mode = "circle"
            positions = _circle_positions(self._names)
        self._positions = positions
        self._layout = mode
        self._method = str(getattr(source, "method", "")) if not isinstance(source, dict) else str(
            source.get("method", "")
        )
        self._nobs = int(getattr(source, "n_obs", 0) or 0) if not isinstance(source, dict) else int(
            source.get("n_obs", 0) or 0
        )
        self._alpha = getattr(source, "alpha", None) if not isinstance(source, dict) else source.get("alpha")
        self._backend = str(getattr(source, "backend", "")) if not isinstance(source, dict) else str(
            source.get("backend", "")
        )

    def to_frame(self):
        import pandas as pd

        columns = ["source", "target", "kind", "directed"]
        return pd.DataFrame(self._edges, columns=columns)

    def _figsize(self):
        return (6.8, 5.0)

    def _draw(self, fig):
        from matplotlib.patches import FancyArrowPatch

        t = theme.tokens()
        ax = fig.subplots()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.02, 1.04)
        ax.set_axis_off()
        positions = self._positions
        for edge in self._edges:
            source = positions.get(edge["source"])
            target = positions.get(edge["target"])
            if source is None or target is None:
                continue
            kind = edge["kind"]
            if kind == "directed":
                patch = FancyArrowPatch(
                    source, target, arrowstyle="-|>", mutation_scale=11.5,
                    color=t["primary"], lw=1.7, shrinkA=22, shrinkB=22,
                    alpha=0.92, zorder=2,
                )
            elif kind == "bidirected":
                patch = FancyArrowPatch(
                    source, target, arrowstyle="<|-|>", mutation_scale=10.5,
                    color=t["accent"], lw=1.5, shrinkA=22, shrinkB=22,
                    alpha=0.92, zorder=2,
                )
            elif kind == "circle":
                patch = FancyArrowPatch(
                    source, target, arrowstyle="-", linestyle=(0, (4, 3)),
                    color=t["muted"], lw=1.4, shrinkA=22, shrinkB=22, zorder=2,
                )
            else:
                patch = FancyArrowPatch(
                    source, target, arrowstyle="-", linestyle=(0, (3, 2)),
                    color=t["muted"], lw=1.4, shrinkA=22, shrinkB=22, zorder=1,
                )
            ax.add_patch(patch)
        for name, (x, y) in positions.items():
            ax.text(
                x, y, name, ha="center", va="center", fontsize=9.6,
                color=t["ink"], fontweight="semibold", zorder=6,
                bbox=dict(
                    boxstyle="round,pad=0.36", fc=t["surface_alt"],
                    ec=t["border"], lw=1.0,
                ),
            )
        parts = []
        if self._method:
            parts.append(self._method)
        counts = {}
        for edge in self._edges:
            counts[edge["kind"]] = counts.get(edge["kind"], 0) + 1
        summary = ", ".join("%s %d" % (kind, count) for kind, count in sorted(counts.items()))
        if summary:
            parts.append(summary)
        else:
            parts.append(theme.tr("no edges", "无边"))
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        if self._alpha is not None:
            parts.append(theme.tr("alpha {v:.3f}", "显著性水平{v:.3f}", v=float(self._alpha)))
        if self._backend:
            parts.append(self._backend)
        theme.left_title(ax, theme.tr(self.title, "因果图"), " · ".join(parts))


def causal_graph_plot(source, **kwargs):
    return CausalGraphPlot(source, **kwargs)