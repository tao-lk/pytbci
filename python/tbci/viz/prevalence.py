"""Predicted topic prevalence at covariate values, with simulation intervals."""

from __future__ import annotations

from . import theme
from .base import Panel
from .capability import capabilities

_POSTERIOR_LABEL = {
    "logistic_normal": "逻辑正态后验 · 合成法",
    "dirichlet": "Dirichlet条件分布 · 文档内 · 合成法",
    "none": "无后验 · 仅点估计",
}


def _posterior_label(kind):
    if theme.get_language() == "zh":
        return _POSTERIOR_LABEL.get(kind, kind)
    return {
        "logistic_normal": "logistic-normal posterior · method of composition",
        "dirichlet": "Dirichlet-conditional · within-document · method of composition",
        "none": "no posterior · point estimates only",
    }.get(kind, kind)


class PrevalencePlot(Panel):
    """Predicted prevalence at covariate values as forest or curve panels."""

    title = "Predicted topic prevalence"

    def __init__(self, model, *, results, ci_level=0.95):
        self.cap = capabilities(model)
        self.ci_level = ci_level
        self._results = results
        self._mode = results[0].mode if results else "at"
        self.uncertainty = self.cap.theta_posterior
        self._use_interval = self.uncertainty != "none"

    def to_frame(self):
        import pandas as pd

        frames = [result.to_frame() for result in self._results]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _figsize(self):
        k = len(self._results)
        if self._mode in ("at", "contrast"):
            return (7.2, max(3.0, 0.48 * k + 1.65))
        ncols = min(k, 3)
        nrows = (k + ncols - 1) // ncols
        return (4.35 * ncols, 3.15 * nrows + 0.6)

    def _draw(self, fig, *, sort=True):
        if self._mode in ("at", "contrast"):
            self._draw_forest(fig, sort=sort)
        else:
            self._draw_curves(fig)

    def _draw_forest(self, fig, *, sort=True):
        t = theme.tokens()
        k = len(self._results)
        ordered = (
            sorted(self._results, key=lambda r: float(r.estimate[0]))
            if sort else list(self._results)
        )
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        y = list(range(k))
        for i in range(k):
            if i % 2 == 0:
                ax.axhspan(i - 0.44, i + 0.44, color=t["surface_alt"], zorder=0, lw=0)
        color = t["primary"]
        extent = [0.0]
        for i, result in enumerate(ordered):
            estimate = float(result.estimate[0])
            extent.append(estimate)
            if self._use_interval:
                lo, hi = float(result.ci_low[0]), float(result.ci_high[0])
                extent.extend([lo, hi])
                ax.plot(
                    [lo, hi], [i, i], color=color, lw=2.3, alpha=0.82,
                    solid_capstyle="round", zorder=2,
                )
                ax.plot(
                    estimate, i, "o", color=color, ms=6.2,
                    mec=t["surface"], mew=1.0, zorder=3,
                )
            else:
                ax.plot(
                    estimate, i, "o", mfc=t["surface"], mec=color, mew=1.8,
                    ms=6.2, zorder=3,
                )
        xmin, xmax = float(min(extent)), float(max(extent))
        span = max(xmax - xmin, 1e-9)
        ax.set_xlim(xmin - span * 0.08, xmax + span * 0.24)
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        for i, result in enumerate(ordered):
            estimate = float(result.estimate[0])
            anchor = estimate
            if self._use_interval:
                anchor = max(float(result.ci_high[0]), estimate)
            ax.text(
                anchor + span * 0.035, i, f"{estimate:.3f}",
                va="center", ha="left", fontsize=9.8, color=t["muted"],
            )
        def _topic_text(topic, name):
            tid = int(topic)
            if theme.is_default_topic_label(tid, name):
                return str(tid)
            return f"{tid} · {name}"

        ax.set_yticks(y)
        ax.set_yticklabels(
            [_topic_text(result.topic, result.topic_name) for result in ordered],
            fontsize=10.6, color=t["ink_soft"],
        )
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_ylim(-0.6, k - 0.4)
        mode_label = theme.tr("difference", "差值") if self._mode == "contrast" else theme.tr("predicted prevalence", "预测流行率")
        ax.set_xlabel(mode_label)
        pct = int(round(self.ci_level * 100))
        unc = _posterior_label(self.uncertainty)
        if self._use_interval:
            subtitle = theme.tr("{pct}% CI · {unc}", "{pct}%置信区间 · {unc}", pct=pct, unc=unc)
        else:
            subtitle = theme.tr("Point estimates only · {unc}", "仅点估计 · {unc}", unc=unc)
        theme.left_title(ax, theme.tr(self.title, "预测主题流行率"), subtitle)

    def _draw_curves(self, fig):
        import numpy as np

        t = theme.tokens()
        k = len(self._results)
        ncols = min(k, 3)
        nrows = (k + ncols - 1) // ncols
        axes = fig.subplots(
            nrows, ncols, squeeze=False,
            gridspec_kw={"hspace": 0.42, "wspace": 0.26},
        )
        cov = self._results[0].covariate or theme.tr("covariate", "协变量")
        for idx, result in enumerate(self._results):
            row, col = divmod(idx, ncols)
            ax = axes[row][col]
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            if result.grid and isinstance(result.grid[0], dict):
                xs = np.asarray(
                    [item.get(cov, i) for i, item in enumerate(result.grid)],
                    dtype=float,
                )
            else:
                xs = np.arange(len(result.estimate), dtype=float)
            color = theme.topic_color(idx, n=k)
            estimate = np.asarray(result.estimate, dtype=float)
            if self._use_interval:
                low = np.asarray(result.ci_low, dtype=float)
                high = np.asarray(result.ci_high, dtype=float)
                ax.fill_between(
                    xs, low, high, color=color, alpha=0.16, lw=0, zorder=1,
                )
            ax.plot(
                xs, estimate, color=color, lw=1.9, zorder=3,
                marker="o" if len(xs) <= 24 else None, ms=3.2,
            )
            if len(xs):
                ax.annotate(
                    f"{estimate[-1]:.3f}", (xs[-1], estimate[-1]),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", va="bottom", fontsize=9.2, color=t["muted"],
                )
            if theme.is_default_topic_label(result.topic, result.topic_name):
                ax_title = f"{result.topic}"
            else:
                ax_title = f"{result.topic} · {result.topic_name}"
            ax.set_title(
                ax_title, loc="center",
                fontsize=10.6, color=t["ink_soft"], pad=7,
            )
            if row == nrows - 1:
                ax.set_xlabel(cov, fontsize=9.8, color=t["muted"])
            if col == 0:
                ax.set_ylabel(theme.tr("Prevalence", "流行率"), fontsize=9.8, color=t["muted"])
            ax.margins(y=0.16)
        for idx in range(k, nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row][col].set_visible(False)
        pct = int(round(self.ci_level * 100))
        unc = _posterior_label(self.uncertainty)
        if self._use_interval:
            tail = theme.tr("{pct}% CI · {unc}", "{pct}%置信区间 · {unc}", pct=pct, unc=unc)
        else:
            tail = theme.tr("Point estimates only · {unc}", "仅点估计 · {unc}", unc=unc)
        theme.figure_title(fig, theme.tr(self.title, "预测主题流行率"), f"{cov} · {tail}", fontsize=10.6)