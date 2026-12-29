"""Panels for interaction, subgroup, GATES, CATE summary and BLP results."""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _first(mapping, keys, default=None):
    for key in keys:
        if isinstance(mapping, dict) and key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _pvalue(row):
    value = _first(row, ("p_value", "pvalue", "p"))
    return float(value) if value is not None else float("nan")


class HeterogeneityPlot(Panel):
    """Forest and distribution summaries for treatment-effect heterogeneity."""

    title = "Heterogeneity analysis"

    def __init__(self, result, *, level=0.95):
        rows = []
        test_parts = []
        kind = "heterogeneity"
        nobs = int(getattr(result, "nobs", 0) or 0)
        if hasattr(result, "rows") and getattr(result, "rows"):
            kind = "gates" if hasattr(result, "overall_ate") else "subgroup"
            for index, row in enumerate(list(result.rows)):
                estimate = float(_first(row, ("estimate", "att", "effect_mean", "mean"), np.nan))
                se = float(_first(row, ("std_error", "se"), np.nan))
                low = float(_first(row, ("ci_lower", "ci_low", "low"), np.nan))
                high = float(_first(row, ("ci_upper", "ci_high", "high"), np.nan))
                if not np.isfinite(low) or not np.isfinite(high):
                    if np.isfinite(se):
                        from ..empirical._distributions import normal_ppf

                        z = float(normal_ppf(0.5 + float(level) / 2.0))
                        low, high = estimate - z * se, estimate + z * se
                    else:
                        low, high = estimate, estimate
                if row.get("group") is not None:
                    if kind == "gates":
                        label = theme.tr("Group {g}", "组{g}", g=row.get("group"))
                    else:
                        label = str(row.get("group"))
                else:
                    label = str(row.get("label", "group %d" % (index + 1)))
                rows.append({
                    "term": label, "estimate": estimate, "se": se,
                    "low": low, "high": high, "pvalue": _pvalue(row),
                    "nobs": int(row.get("nobs", 0) or 0), "kind": kind,
                })
            homogeneity = getattr(result, "homogeneity", None)
            if homogeneity is not None:
                p = getattr(homogeneity, "pvalue", None)
                if p is not None and np.isfinite(float(p)):
                    test_parts.append(theme.tr("homogeneity p = {p:.3f}", "同质性p={p:.3f}",
                                               p=float(p)))
            overall = getattr(result, "overall_ate", None)
            if overall is not None and np.isfinite(float(overall)):
                test_parts.append(theme.tr("overall ATE {v:+.3f}", "总体ATE {v:+.3f}",
                                           v=float(overall)))
            if not rows and overall is not None:
                se = float(getattr(result, "overall_se", np.nan))
                rows.append({
                    "term": "overall", "estimate": float(overall), "se": se,
                    "low": float(overall) - (1.96 * se if np.isfinite(se) else 0.0),
                    "high": float(overall) + (1.96 * se if np.isfinite(se) else 0.0),
                    "pvalue": float("nan"), "nobs": nobs, "kind": "overall",
                })
        elif hasattr(result, "terms") and getattr(result, "terms"):
            kind = "interaction"
            for row in list(result.terms):
                estimate = float(_first(row, ("estimate", "coef"), np.nan))
                se = float(_first(row, ("std_error", "se"), np.nan))
                low = float(_first(row, ("ci_lower", "ci_low"), np.nan))
                high = float(_first(row, ("ci_upper", "ci_high"), np.nan))
                if not np.isfinite(low) or not np.isfinite(high):
                    from ..empirical._distributions import normal_ppf

                    z = float(normal_ppf(0.5 + float(level) / 2.0))
                    low, high = estimate - z * se, estimate + z * se
                label = str(row.get("moderator", row.get("coefficient", "interaction")))
                rows.append({
                    "term": label, "estimate": estimate, "se": se,
                    "low": low, "high": high, "pvalue": _pvalue(row),
                    "nobs": nobs, "kind": kind,
                })
            joint = getattr(result, "joint", None)
            if joint is not None:
                p = getattr(joint, "pvalue", None)
                if p is not None and np.isfinite(float(p)):
                    test_parts.append(theme.tr("joint interaction p = {p:.3f}",
                                               "联合交互p={p:.3f}", p=float(p)))
        elif hasattr(result, "intercept") and hasattr(result, "slope"):
            kind = "blp"
            rows = [
                {
                    "term": "intercept", "estimate": float(result.intercept),
                    "se": float(result.intercept_se),
                    "low": float(result.intercept_ci_lower),
                    "high": float(result.intercept_ci_upper),
                    "pvalue": float(result.intercept_pvalue),
                    "nobs": nobs, "kind": kind,
                },
                {
                    "term": "slope", "estimate": float(result.slope),
                    "se": float(result.slope_se),
                    "low": float(result.slope_ci_lower),
                    "high": float(result.slope_ci_upper),
                    "pvalue": float(result.slope_pvalue),
                    "nobs": nobs, "kind": kind,
                },
            ]
            test_parts.append(theme.tr("slope {v:+.3f}", "斜率{v:+.3f}", v=float(result.slope)))
        elif hasattr(result, "groups") and hasattr(result, "overall"):
            kind = "cate_summary"
            overall = dict(getattr(result, "overall", {}) or {})
            source_rows = list(getattr(result, "groups", []) or [])
            if not source_rows:
                source_rows = [dict(overall)]
            for index, row in enumerate(source_rows):
                label = str(row.get("group", "overall" if len(source_rows) == 1 else "group %d" % (index + 1)))
                estimate = float(row.get("mean", np.nan))
                low = float(row.get("q05", estimate))
                high = float(row.get("q95", estimate))
                rows.append({
                    "term": label, "estimate": estimate,
                    "se": float(row.get("std", np.nan)),
                    "low": low, "high": high, "pvalue": float("nan"),
                    "nobs": int(row.get("nobs", nobs) or 0), "kind": kind,
                })
            test_parts.append(theme.tr(
                "median {v:+.3f} · positive share {s:.0%}",
                "中位数{v:+.3f} · 正值占比{s:.0%}",
                v=float(overall.get("median", np.nan)),
                s=float(overall.get("share_positive", np.nan)),
            ))
        if not rows:
            raise ValueError("result carries no heterogeneity estimates")
        self._rows = rows
        self._kind = kind
        self._level = float(level)
        self._nobs = nobs
        self._test_parts = [part for part in test_parts if part]

    def to_frame(self):
        import pandas as pd

        columns = ["term", "estimate", "se", "low", "high", "pvalue", "nobs", "kind"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (6.8, max(2.8, 0.46 * len(self._rows) + 1.7))

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        rows = self._rows
        y = np.arange(len(rows))
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        finite = [
            abs(value)
            for row in rows
            for value in (row["estimate"], row["low"], row["high"])
            if np.isfinite(value)
        ]
        span = max(finite) if finite else 1.0
        span = max(span, 1e-12)
        for i, row in enumerate(rows):
            color = t["primary"] if row["pvalue"] != row["pvalue"] or row["pvalue"] >= 0.05 else t["accent"]
            if np.isfinite(row["low"]) and np.isfinite(row["high"]):
                ax.errorbar(
                    row["estimate"], i,
                    xerr=[[row["estimate"] - row["low"]], [row["high"] - row["estimate"]]],
                    fmt="o", color=color, ecolor=color, ms=5.5, lw=1.7,
                    capsize=2.0, zorder=3,
                )
            else:
                ax.plot(row["estimate"], i, "o", color=color, ms=5.5, zorder=3)
            if row["estimate"] >= 0:
                text_x = max(row["estimate"], row["high"]) + 0.035 * span
                horizontal = "left"
            else:
                text_x = min(row["estimate"], row["low"]) - 0.035 * span
                horizontal = "right"
            ax.text(
                text_x, i, f"{row['estimate']:+.3f}", va="center",
                ha=horizontal, fontsize=9.0, color=t["muted"], zorder=4,
            )
        ax.set_xlim(-span * 1.48, span * 1.48)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels([row["term"] for row in rows], fontsize=9.6, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        if self._kind == "cate_summary":
            ax.set_xlabel(theme.tr("Mean CATE with 5th and 95th percentiles",
                                   "平均CATE与5至95百分位区间"))
        else:
            ax.set_xlabel(theme.tr("Effect with {p:.0f}% interval",
                                   "效应与{p:.0f}%置信区间", p=self._level * 100))
        parts = []
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        parts.extend(self._test_parts)
        if self._kind == "interaction":
            title = theme.tr("Interaction test", "交互效应检验")
        elif self._kind == "blp":
            title = theme.tr("BLP calibration", "BLP校准检验")
        elif self._kind == "cate_summary":
            title = theme.tr("CATE distribution", "条件处理效应分布")
        else:
            title = theme.tr(self.title, "异质性分析")
        theme.left_title(ax, title, " · ".join(parts))


def heterogeneity_plot(result, **kwargs):
    return HeterogeneityPlot(result, **kwargs)