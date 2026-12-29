"""Path diagrams and summary panels for CB-SEM and PLS-SEM results."""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _stars(pvalue):
    if pvalue is None or not np.isfinite(float(pvalue)):
        return ""
    value = float(pvalue)
    if value < 0.001:
        return "***"
    if value < 0.01:
        return "**"
    if value < 0.05:
        return "*"
    return ""


def _is_cbsem(result):
    return str(getattr(result, "method", "")).lower() in ("cbsem", "cb_sem") or hasattr(result, "params")


def _edge_record(kind, source, target, est, se=None, pvalue=None, std=None,
                 op=None, label=None):
    return {
        "kind": kind, "source": str(source), "target": str(target),
        "estimate": float(est) if est is not None else float("nan"),
        "std": float(std) if std is not None and np.isfinite(float(std)) else float("nan"),
        "se": float(se) if se is not None and np.isfinite(float(se)) else float("nan"),
        "pvalue": float(pvalue) if pvalue is not None and np.isfinite(float(pvalue)) else float("nan"),
        "op": str(op or ""), "label": str(label or ""),
    }


def _collect_sem(result):
    edges = []
    constructs = []
    measurement = {}
    if _is_cbsem(result):
        for row in getattr(result, "params", []) or []:
            op = str(row.get("op", ""))
            lhs = str(row.get("lhs", ""))
            rhs = str(row.get("rhs", ""))
            est = row.get("est", float("nan"))
            se = row.get("se", float("nan"))
            pvalue = row.get("pvalue", float("nan"))
            std = row.get("std_all", row.get("std", float("nan")))
            if op == "=~":
                measurement.setdefault(lhs, []).append(rhs)
                if lhs not in constructs:
                    constructs.append(lhs)
                if rhs not in constructs:
                    constructs.append(rhs)
                edges.append(_edge_record("loading", lhs, rhs, est, se, pvalue, std, op))
            elif op == "~":
                if lhs not in constructs:
                    constructs.append(lhs)
                if rhs not in constructs:
                    constructs.append(rhs)
                edges.append(_edge_record("structural", rhs, lhs, est, se, pvalue, std, op))
            elif op == "~~":
                if lhs == rhs:
                    continue
                if lhs not in constructs:
                    constructs.append(lhs)
                if rhs not in constructs:
                    constructs.append(rhs)
                edges.append(_edge_record("covariance", lhs, rhs, est, se, pvalue, std, op))
    else:
        outer = {}
        for row in getattr(result, "outer_model", []) or []:
            construct = str(row.get("construct", ""))
            indicator = str(row.get("indicator", ""))
            if construct not in constructs:
                constructs.append(construct)
            if indicator not in constructs:
                constructs.append(indicator)
            measurement.setdefault(construct, []).append(indicator)
            est = row.get("loading", row.get("weight", float("nan")))
            edges.append(_edge_record(
                "loading", construct, indicator, est,
                se=row.get("loading_se", row.get("bootstrap_se", float("nan"))),
                pvalue=row.get("pvalue", float("nan")),
                std=None, op=str(row.get("mode", "")), label=str(row.get("indicator", "")),
            ))
        for row in getattr(result, "paths", []) or []:
            lhs = str(row.get("lhs", ""))
            rhs = str(row.get("rhs", ""))
            if lhs not in constructs:
                constructs.append(lhs)
            if rhs not in constructs:
                constructs.append(rhs)
            edges.append(_edge_record(
                "structural", rhs, lhs, row.get("est", float("nan")),
                se=row.get("se", float("nan")), pvalue=row.get("pvalue", float("nan")),
                std=None, op="~",
            ))
    structural = [edge for edge in edges if edge["kind"] == "structural"]
    return edges, constructs, measurement, structural


def _layer_constructs(nodes, structural):
    incoming = {node: set() for node in nodes}
    for edge in structural:
        if edge["source"] in incoming and edge["target"] in incoming:
            incoming[edge["target"]].add(edge["source"])
    layer = {node: 0 for node in nodes}
    for _ in range(max(len(nodes), 1)):
        changed = False
        for node in nodes:
            preds = incoming.get(node, set())
            if not preds:
                continue
            candidate = max(layer[p] + 1 for p in preds)
            candidate = min(candidate, max(len(nodes) - 1, 0))
            if candidate > layer[node]:
                layer[node] = candidate
                changed = True
        if not changed:
            break
    ordered = sorted(nodes, key=lambda node: (layer[node], nodes.index(node)))
    return ordered, layer


class SEMPathPlot(Panel):
    """Path diagram for CB-SEM and PLS-SEM estimates."""

    title = "Structural equation model"

    def __init__(self, result, *, standardized=False, show_indicators=True,
                 show_covariances=True):
        edges, constructs, measurement, structural = _collect_sem(result)
        if not edges:
            raise ValueError("result carries no structural equation paths")
        structural_nodes = []
        for node in constructs:
            if node not in structural_nodes:
                structural_nodes.append(node)
        latent_set = set(measurement.keys())
        if _is_cbsem(result):
            observed = {target for values in measurement.values() for target in values}
            construct_nodes = [
                node for node in structural_nodes
                if node in latent_set or node not in observed
            ]
        else:
            construct_nodes = [str(block.get("name")) for block in getattr(result, "blocks", []) or []]
            if not construct_nodes:
                construct_nodes = list(measurement.keys())
        construct_nodes = list(dict.fromkeys(construct_nodes))
        ordered, layer = _layer_constructs(construct_nodes, structural)
        indicator_block = {}
        for node in ordered:
            indicator_block[node] = list(measurement.get(node, [])) if show_indicators else []
            if not indicator_block[node]:
                indicator_block[node] = []
        units = []
        for node in ordered:
            width = max(len(indicator_block[node]), 1)
            units.append((node, width))
        total_units = sum(width for _, width in units) + max(len(units) - 1, 0) * 0.65
        cursor = 0.0
        node_positions = {}
        for node, width in units:
            centers = [0.5 + cursor + i for i in range(width)]
            cursor += width + 0.65
            construct_x = float(np.mean(centers)) / max(total_units, 1e-9)
            node_positions[node] = (construct_x, 0.96)
            for indicator, center in zip(indicator_block[node], centers):
                node_positions[indicator] = (0.5 + float(center) / max(total_units, 1e-9) - 0.5,
                                             0.0)
        layer_groups = {}
        for node in ordered:
            layer_groups.setdefault(int(layer.get(node, 0)), []).append(node)
        for layer_index, members in layer_groups.items():
            if len(members) == 1:
                y = 0.82 if layer_index % 2 == 1 else 0.96
                node_positions[members[0]] = (node_positions[members[0]][0], y)
            else:
                top = 1.03
                bottom = 0.46
                step = (top - bottom) / max(len(members) - 1, 1)
                for row, node in enumerate(members):
                    y = top - step * row
                    node_positions[node] = (node_positions[node][0], y)
        for index, node in enumerate(ordered):
            if node not in node_positions:
                node_positions[node] = (
                    float(index + 1) / float(len(ordered) + 1), 0.98,
                )
        for edge in edges:
            for endpoint in (edge["source"], edge["target"]):
                if endpoint not in node_positions:
                    node_positions[endpoint] = (0.5, 0.5)
        kept = []
        for edge in edges:
            if edge["kind"] == "covariance" and not show_covariances:
                continue
            if edge["kind"] == "loading" and not show_indicators:
                continue
            kept.append(edge)
        self._edges = kept
        self._positions = node_positions
        self._construct_nodes = set(ordered)
        self._standardized = bool(standardized)
        self._method = str(getattr(result, "method", "cbsem"))
        self._nobs = int(getattr(result, "n_obs", 0) or 0)
        self._fit = dict(getattr(result, "fit", {}) or {})
        self._converged = getattr(result, "converged", None)

    def to_frame(self):
        import pandas as pd

        columns = [
            "kind", "source", "target", "estimate", "std", "se", "pvalue",
            "op", "label", "display_value",
        ]
        rows = []
        for edge in self._edges:
            value = edge["std"] if self._standardized and np.isfinite(edge["std"]) else edge["estimate"]
            rows.append(dict(edge, display_value=float(value)))
        return pd.DataFrame(rows, columns=columns)

    def _figsize(self):
        nodes = max(len(self._positions), 1)
        return (max(6.6, 0.42 * nodes + 3.4), 4.8)

    def _edge_label(self, edge):
        value = edge["std"] if self._standardized and np.isfinite(edge["std"]) else edge["estimate"]
        if not np.isfinite(value):
            return ""
        text = f"{value:+.2f}"
        if edge["kind"] in ("structural", "loading"):
            text += _stars(edge["pvalue"])
        return text

    def _draw(self, fig):
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch

        t = theme.tokens()
        ax = fig.subplots()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.28, 1.28)
        ax.set_axis_off()
        positions = self._positions
        loading_fractions = {}
        loadings_by_source = {}
        for edge in self._edges:
            if edge["kind"] == "loading":
                loadings_by_source.setdefault(edge["source"], []).append(edge)
        for items in loadings_by_source.values():
            ordered_items = sorted(
                items, key=lambda item: positions.get(item["target"], (0.0, 0.0))[0],
            )
            count = len(ordered_items)
            for index, edge in enumerate(ordered_items):
                if count >= 3 and index == count // 2:
                    fraction = 0.50
                elif index % 2 == 0:
                    fraction = 0.78
                else:
                    fraction = 0.66
                loading_fractions[(edge["source"], edge["target"])] = fraction
        for edge in self._edges:
            source = positions.get(edge["source"])
            target = positions.get(edge["target"])
            if source is None or target is None:
                continue
            value = edge["std"] if self._standardized and np.isfinite(edge["std"]) else edge["estimate"]
            significant = np.isfinite(edge["pvalue"]) and edge["pvalue"] < 0.05
            if edge["kind"] == "covariance":
                color = t["muted"]
                patch = FancyArrowPatch(
                    source, target, arrowstyle="-", linestyle=(0, (4, 3)),
                    color=color, lw=1.2, shrinkA=22, shrinkB=22,
                    connectionstyle="arc3,rad=-0.24", zorder=1,
                )
                ax.add_patch(patch)
                mid = ((source[0] + target[0]) / 2.0, (source[1] + target[1]) / 2.0 + 0.11)
            else:
                color = t["primary"] if significant else t["muted"]
                patch = FancyArrowPatch(
                    source, target, arrowstyle="-|>", mutation_scale=10.5,
                    color=color, lw=1.3 if edge["kind"] == "loading" else 1.75,
                    shrinkA=24, shrinkB=24, alpha=0.92,
                    connectionstyle="arc3,rad=0.05" if edge["kind"] == "structural" else "arc3,rad=0.0",
                    zorder=2,
                )
                ax.add_patch(patch)
                if edge["kind"] == "loading":
                    fraction = loading_fractions.get(
                        (edge["source"], edge["target"]), 0.62,
                    )
                    mid = (
                        source[0] + fraction * (target[0] - source[0]),
                        source[1] + fraction * (target[1] - source[1]),
                    )
                else:
                    mid = ((source[0] + target[0]) / 2.0, (source[1] + target[1]) / 2.0)
            text = self._edge_label(edge)
            if text:
                ax.text(
                    mid[0], mid[1], text, ha="center", va="center",
                    fontsize=8.2, color=t["ink_soft"], zorder=5,
                    bbox=dict(boxstyle="round,pad=0.16", fc=t["surface"], ec="none", alpha=0.9),
                )
        for node, (x, y) in positions.items():
            is_construct = node in self._construct_nodes
            face = t["surface_alt"] if is_construct else t["surface"]
            edge_color = t["primary"] if is_construct else t["border"]
            weight = "bold" if is_construct else "normal"
            ax.text(
                x, y, node, ha="center", va="center", fontsize=9.3,
                color=t["ink"], fontweight=weight, zorder=6,
                bbox=dict(
                    boxstyle="round,pad=0.34", fc=face, ec=edge_color,
                    lw=1.2 if is_construct else 0.9,
                ),
            )
        parts = [self._method]
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        if self._converged is not None:
            parts.append(theme.tr(
                "converged" if self._converged else "not converged",
                "已收敛" if self._converged else "未收敛",
            ))
        if self._fit:
            for key in ("cfi", "rmsea"):
                value = self._fit.get(key)
                if value is not None and np.isfinite(float(value)):
                    parts.append("%s %.3f" % (key.upper(), float(value)))
        subtitle = " · ".join(parts)
        if self._standardized:
            subtitle = theme.tr("Standardized paths", "标准化路径") + (
                " · " + subtitle if subtitle else ""
            )
        theme.left_title(ax, theme.tr(self.title, "结构方程模型"), subtitle)


class SEMSummaryPlot(Panel):
    """Fit, reliability and explained-variance summary for SEM results."""

    title = "SEM fit and quality"

    def __init__(self, result):
        rows = []
        if _is_cbsem(result):
            self._method = "cb-sem"
            fit = dict(getattr(result, "fit", {}) or {})
            specs = [
                ("CFI", fit.get("cfi"), 0.90, "higher"),
                ("TLI", fit.get("tli"), 0.90, "higher"),
                ("RMSEA", fit.get("rmsea"), 0.08, "lower"),
                ("SRMR", fit.get("srmr"), 0.08, "lower"),
            ]
            for name, value, threshold, direction in specs:
                if value is None or not np.isfinite(float(value)):
                    continue
                value = float(value)
                good = value >= threshold if direction == "higher" else value <= threshold
                rows.append({
                    "panel": "fit", "metric": name, "value": value,
                    "threshold": float(threshold), "direction": direction, "good": bool(good),
                })
            r2 = dict(getattr(result, "r2", {}) or {})
            for name, value in r2.items():
                if value is None or not np.isfinite(float(value)):
                    continue
                rows.append({
                    "panel": "r2", "metric": str(name), "value": float(value),
                    "threshold": float("nan"), "direction": "higher", "good": np.nan,
                })
            self._fit = fit
            self._nobs = int(getattr(result, "n_obs", 0) or 0)
        else:
            self._method = "pls-sem"
            reliability = dict(getattr(result, "reliability", {}) or {})
            for construct, metrics in reliability.items():
                if not isinstance(metrics, dict):
                    continue
                for key, label, threshold in (
                    ("cronbach_alpha", "alpha", 0.70),
                    ("composite_reliability", "CR", 0.70),
                    ("ave", "AVE", 0.50),
                ):
                    value = metrics.get(key)
                    if value is None or not np.isfinite(float(value)):
                        continue
                    value = float(value)
                    rows.append({
                        "panel": "reliability", "metric": "%s · %s" % (construct, label),
                        "value": value, "threshold": threshold,
                        "direction": "higher", "good": bool(value >= threshold),
                    })
            for name, value in dict(getattr(result, "r2", {}) or {}).items():
                if value is None or not np.isfinite(float(value)):
                    continue
                rows.append({
                    "panel": "r2", "metric": str(name), "value": float(value),
                    "threshold": float("nan"), "direction": "higher", "good": np.nan,
                })
            self._fit = {}
            self._nobs = int(getattr(result, "n_obs", 0) or 0)
            gof = getattr(result, "gof", None)
            if gof is not None and np.isfinite(float(gof)):
                rows.append({
                    "panel": "reliability", "metric": "GoF", "value": float(gof),
                    "threshold": 0.36, "direction": "higher", "good": bool(float(gof) >= 0.36),
                })
        if not rows:
            raise ValueError("result carries no fit or quality summary")
        self._rows = rows
        self._result = result

    def to_frame(self):
        import pandas as pd

        columns = ["panel", "metric", "value", "threshold", "direction", "good"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        left = [row for row in self._rows if row["panel"] != "r2"]
        right = [row for row in self._rows if row["panel"] == "r2"]
        count = max(len(left), len(right), 3)
        return (7.4, max(3.2, 0.36 * count + 1.65))

    def _draw(self, fig):
        t = theme.tokens()
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.65, 1.0], "wspace": 0.14})
        left_rows = [row for row in self._rows if row["panel"] != "r2"]
        right_rows = [row for row in self._rows if row["panel"] == "r2"]
        ax = axes[0]
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        if left_rows:
            y = np.arange(len(left_rows))
            values = np.asarray([min(max(row["value"], 0.0), 1.0) for row in left_rows])
            colors = [
                t["primary"] if row["good"] is True or row["good"] is np.nan else t["accent"]
                for row in left_rows
            ]
            ax.barh(y, values, color=colors, height=0.56, zorder=2)
            for i, row in enumerate(left_rows):
                marker = row["threshold"]
                if marker is not None and np.isfinite(marker):
                    ax.plot(marker, i, "|", color=t["muted"], ms=9, mew=1.4, zorder=3)
                ax.text(min(max(row["value"], 0.0), 1.0) + 0.015, i,
                        f"{row['value']:.3f}", va="center", ha="left",
                        fontsize=8.9, color=t["muted"], zorder=4)
            ax.set_xlim(0.0, 1.12)
            ax.set_ylim(-0.6, len(left_rows) - 0.4)
            ax.set_yticks(y)
            ax.set_yticklabels([row["metric"] for row in left_rows],
                               fontsize=9.0, color=t["ink_soft"])
            ax.tick_params(axis="y", length=0, pad=6)
        else:
            ax.text(0.5, 0.5, theme.tr("No metrics available", "没有可用指标"),
                    ha="center", va="center", transform=ax.transAxes, color=t["muted"])
            ax.set_axis_off()
        ax.set_xlabel(theme.tr("Metric value on the 0 to 1 scale", "0至1标尺上的指标值"))
        ax.set_title(theme.tr("Fit and quality", "拟合与质量"), loc="center",
                     fontsize=10.6, color=t["ink_soft"], pad=8)

        bx = axes[1]
        theme.style_axes(bx, grid="x", spines=("top", "right", "left"))
        if right_rows:
            y = np.arange(len(right_rows))
            values = np.asarray([max(row["value"], 0.0) for row in right_rows])
            bx.barh(y, values, color=t["accent"], height=0.56, zorder=2)
            upper = max(float(np.max(values)) * 1.22, 0.2)
            for i, row in enumerate(right_rows):
                bx.text(row["value"] + upper * 0.02, i, f"{row['value']:.3f}",
                        va="center", ha="left", fontsize=8.9, color=t["muted"], zorder=4)
            bx.set_xlim(0.0, upper)
            bx.set_ylim(-0.6, len(right_rows) - 0.4)
            bx.set_yticks(y)
            bx.set_yticklabels([row["metric"] for row in right_rows],
                               fontsize=9.0, color=t["ink_soft"])
            bx.tick_params(axis="y", length=0, pad=6)
        else:
            bx.text(0.5, 0.5, theme.tr("No R-squared values", "没有R²数值"),
                    ha="center", va="center", transform=bx.transAxes, color=t["muted"])
            bx.set_axis_off()
        bx.set_xlabel(theme.tr("Explained variance", "解释方差"))
        bx.set_title("R²", loc="center", fontsize=10.6, color=t["ink_soft"], pad=8)

        parts = [self._method]
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        if self._method == "cb-sem" and self._fit:
            for key in ("chisq", "df", "cfi", "rmsea"):
                value = self._fit.get(key)
                if value is not None and np.isfinite(float(value)):
                    parts.append("%s %.3f" % (key.upper() if key != "chisq" else "chi2", float(value)))
        if self._method == "pls-sem":
            converged = getattr(self._result, "converged", None)
            if converged is not None:
                parts.append(theme.tr(
                    "converged" if converged else "not converged",
                    "已收敛" if converged else "未收敛",
                ))
        theme.figure_title(
            fig, theme.tr(self.title, "结构方程拟合与质量"),
            " · ".join(parts), fontsize=12.5,
        )


def sem_path_plot(result, **kwargs):
    return SEMPathPlot(result, **kwargs)


def sem_summary_plot(result, **kwargs):
    return SEMSummaryPlot(result, **kwargs)