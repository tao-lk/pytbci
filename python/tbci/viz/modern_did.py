"""Panels for modern difference-in-differences estimators."""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _pick(mapping, keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _row_ci(row, att, se, level):
    ci = _pick(row, ("ci", "conf_int"))
    if isinstance(ci, (list, tuple, np.ndarray)) and len(ci) == 2:
        low, high = float(ci[0]), float(ci[1])
        if np.isfinite(low) and np.isfinite(high):
            return low, high
    low = _pick(row, ("ci_lower", "ci_low"))
    high = _pick(row, ("ci_upper", "ci_high"))
    if low is not None and high is not None:
        return float(low), float(high)
    if se is not None and np.isfinite(se):
        from ..empirical._distributions import normal_ppf

        z = float(normal_ppf(0.5 + float(level) / 2.0))
        return att - z * se, att + z * se
    return float("nan"), float("nan")


class ModernDIDPlot(Panel):
    """Event-study paths, bootstrap draws or ATT summaries from modern DID fits."""

    title = "Modern difference-in-differences"

    def __init__(self, result, *, level=0.95, max_rows=24):
        self._result = result
        self._level = float(level)
        self._method = str(getattr(result, "method", "did"))
        self._att = float(getattr(result, "att", np.nan))
        self._se = float(getattr(result, "se", np.nan))
        self._pvalue = float(getattr(result, "pvalue", np.nan))
        ci = getattr(result, "ci", (float("nan"), float("nan")))
        self._ci = (float(ci[0]), float(ci[1])) if ci is not None and len(ci) == 2 else (
            float("nan"), float("nan"),
        )
        self._nobs = int(getattr(result, "nobs", 0) or 0)
        self._n_units = int(getattr(result, "n_units", 0) or 0)
        self._draws = None
        rows = []
        event = list(getattr(result, "event_study", []) or [])
        detail = list(getattr(result, "detail", []) or [])
        event_rows = event if event else [
            row for row in detail
            if isinstance(row, dict) and _pick(row, ("relative_time", "event_time")) is not None
        ]
        if event_rows:
            self._mode = "event"
            cohorts = sorted({
                str(row.get("cohort")) for row in event_rows if row.get("cohort") is not None
            })
            for row in event_rows[: int(max_rows) if max_rows else None]:
                rel = _pick(row, ("relative_time", "event_time", "time", "period"))
                att = _pick(row, ("att", "estimate", "coef"))
                if rel is None or att is None:
                    continue
                se_raw = _pick(row, ("se", "std_error"))
                se = float(se_raw) if se_raw is not None else float("nan")
                att_v = float(att)
                low, high = _row_ci(row, att_v, se, level)
                label = str(row.get("cohort")) if row.get("cohort") is not None else "overall"
                rows.append({
                    "kind": "event", "label": label,
                    "relative_time": float(rel), "att": att_v, "se": se,
                    "low": low, "high": high,
                    "pvalue": float(row.get("pvalue", np.nan)),
                })
            self._series = cohorts if len(cohorts) > 1 else ["overall"]
            self._reference = -1.0 if any(row["relative_time"] == -1.0 for row in rows) else None
        else:
            detail_rows = [
                row for row in detail
                if isinstance(row, dict) and _pick(row, ("att", "estimate", "coef")) is not None
            ]
            if detail_rows:
                self._mode = "detail"
                for row in detail_rows[: int(max_rows) if max_rows else None]:
                    att = float(_pick(row, ("att", "estimate", "coef")))
                    se_raw = _pick(row, ("se", "std_error"))
                    se = float(se_raw) if se_raw is not None else float("nan")
                    low, high = _row_ci(row, att, se, level)
                    if row.get("cohort") is not None:
                        label = theme.tr("cohort {g}", "队列{g}", g=row.get("cohort"))
                    elif row.get("group") is not None:
                        label = str(row.get("group"))
                    else:
                        label = "cell %d" % (len(rows) + 1)
                    rows.append({
                        "kind": "detail", "label": label,
                        "relative_time": float("nan"), "att": att, "se": se,
                        "low": low, "high": high,
                        "pvalue": float(row.get("pvalue", np.nan)),
                    })
                self._series = []
                self._reference = None
            else:
                metadata = dict(getattr(result, "metadata", {}) or {})
                draws = metadata.get("bootstrap_draws")
                if draws is not None and np.asarray(draws).size:
                    self._mode = "draws"
                    arr = np.asarray(draws, dtype=np.float64).reshape(-1)
                    arr = arr[np.isfinite(arr)]
                    self._draws = arr
                    rows = [{
                        "kind": "summary", "label": "att", "relative_time": float("nan"),
                        "att": self._att, "se": self._se, "low": self._ci[0],
                        "high": self._ci[1], "pvalue": self._pvalue,
                    }]
                    for index, value in enumerate(arr):
                        rows.append({
                            "kind": "draw", "label": "draw %d" % (index + 1),
                            "relative_time": float("nan"), "att": float(value),
                            "se": float("nan"), "low": float("nan"),
                            "high": float("nan"), "pvalue": float("nan"),
                        })
                    self._series = []
                    self._reference = None
                else:
                    self._mode = "summary"
                    rows = [{
                        "kind": "summary", "label": "att", "relative_time": float("nan"),
                        "att": self._att, "se": self._se, "low": self._ci[0],
                        "high": self._ci[1], "pvalue": self._pvalue,
                    }]
                    self._series = []
                    self._reference = None
        if not rows:
            raise ValueError("result carries no DID estimates to plot")
        self._rows = rows

    def to_frame(self):
        import pandas as pd

        columns = [
            "kind", "label", "relative_time", "att", "se", "low", "high", "pvalue",
        ]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        if self._mode == "event":
            return (7.0, 4.4)
        if self._mode == "draws":
            return (6.8, 4.2)
        return (6.8, max(2.7, 0.46 * len(self._rows) + 1.65))

    def _subtitle(self):
        parts = [self._method]
        if np.isfinite(self._att):
            parts.append(theme.tr("ATT {v:+.3f}", "ATT {v:+.3f}", v=self._att))
        if np.isfinite(self._se):
            parts.append(theme.tr("SE {v:.3f}", "标准误{v:.3f}", v=self._se))
        if np.isfinite(self._pvalue):
            parts.append(theme.tr("p = {v:.3f}", "p = {v:.3f}", v=self._pvalue))
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        if self._n_units:
            parts.append(theme.tr("units {n}", "单位数{n}", n=self._n_units))
        return " · ".join(parts)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        if self._mode == "event":
            theme.style_axes(ax, grid="both", spines=("top", "right"))
            event_rows = [row for row in self._rows if row["kind"] == "event"]
            ax.axhline(0.0, color=t["zero"], lw=1.0, zorder=1)
            if self._reference is not None:
                ax.axvline(self._reference, color=t["border"], lw=0.9,
                           ls=(0, (3, 3)), zorder=1)
            colors = theme.topic_colors(max(len(self._series), 1))
            for index, series in enumerate(self._series):
                subset = [row for row in event_rows if row["label"] == series]
                if len(self._series) == 1:
                    subset = event_rows
                subset.sort(key=lambda row: row["relative_time"])
                if not subset:
                    continue
                xs = np.asarray([row["relative_time"] for row in subset], dtype=np.float64)
                ys = np.asarray([row["att"] for row in subset], dtype=np.float64)
                lows = np.asarray([row["low"] for row in subset], dtype=np.float64)
                highs = np.asarray([row["high"] for row in subset], dtype=np.float64)
                color = colors[index % len(colors)]
                label = None if len(self._series) == 1 else str(series)
                ax.plot(xs, ys, color=color, lw=1.8, marker="o", ms=5.0, label=label, zorder=3)
                finite = np.isfinite(lows) & np.isfinite(highs)
                if np.any(finite):
                    ax.errorbar(
                        xs[finite], ys[finite],
                        yerr=[ys[finite] - lows[finite], highs[finite] - ys[finite]],
                        fmt="none", ecolor=color, elinewidth=1.5, capsize=2.2,
                        zorder=2,
                    )
            if len(self._series) > 1:
                theme.auto_legend(ax, frameon=False, ncol=min(3, len(self._series)))
            ax.set_xlabel(theme.tr("Time relative to treatment", "相对处理时间"))
            ax.set_ylabel(theme.tr("Effect estimate", "效应估计"))
            theme.left_title(ax, theme.tr(self.title, "现代倍差法"), self._subtitle())
            return
        if self._mode == "draws":
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            draws = self._draws
            bins = min(32, max(8, int(np.sqrt(draws.size)) + 4))
            ax.hist(draws, bins=bins, color=t["primary"], alpha=0.78,
                    edgecolor=t["surface"], linewidth=0.8, zorder=2)
            ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
            ax.axvline(self._att, color=t["accent"], lw=1.8, zorder=4)
            if np.isfinite(self._ci[0]) and np.isfinite(self._ci[1]):
                ax.axvline(self._ci[0], color=t["muted"], lw=1.0,
                           ls=(0, (3, 2)), zorder=3)
                ax.axvline(self._ci[1], color=t["muted"], lw=1.0,
                           ls=(0, (3, 2)), zorder=3)
            ax.set_xlabel(theme.tr("Bootstrap ATT draw", "自助抽样ATT"))
            ax.set_ylabel(theme.tr("Frequency", "频数"))
            theme.left_title(ax, theme.tr(self.title, "现代倍差法"), self._subtitle())
            return
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        rows = self._rows
        y = np.arange(len(rows))
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        span_values = [
            abs(value)
            for row in rows
            for value in (row["att"], row["low"], row["high"])
            if np.isfinite(value)
        ]
        span = max(span_values) if span_values else 1.0
        span = max(span, 1e-12)
        for i, row in enumerate(rows):
            color = t["primary"] if row["kind"] != "summary" else t["accent"]
            if np.isfinite(row["low"]) and np.isfinite(row["high"]):
                ax.errorbar(
                    row["att"], i,
                    xerr=[[row["att"] - row["low"]], [row["high"] - row["att"]]],
                    fmt="o", color=color, ecolor=color, ms=5.6, lw=1.8,
                    capsize=2.2, zorder=3,
                )
            else:
                ax.plot(row["att"], i, "o", color=color, ms=5.6, zorder=3)
            ax.text(row["att"], i, f" {row['att']:+.3f}", va="center",
                    ha="left" if row["att"] >= 0 else "right",
                    fontsize=9.0, color=t["muted"], zorder=4)
        ax.set_xlim(-span * 1.32, span * 1.32)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels([row["label"] for row in rows], fontsize=9.7, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Effect with {p:.0f}% interval", "效应与{p:.0f}%置信区间",
                               p=self._level * 100))
        theme.left_title(ax, theme.tr(self.title, "现代倍差法"), self._subtitle())


def modern_did_plot(result, **kwargs):
    return ModernDIDPlot(result, **kwargs)