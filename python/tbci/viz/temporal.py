"""Topic prevalence trajectories as small multiples with optional CI ribbons."""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel
from .capability import capabilities


def _numeric_axis(labels):
    """Float positions for numeric time labels, otherwise integer ranks."""
    try:
        return np.asarray([float(value) for value in labels], dtype=np.float64)
    except (TypeError, ValueError):
        return np.arange(len(labels), dtype=np.float64)


def _is_dynamic_keyatm(model):
    return (
        bool(getattr(model, "time_labels", []))
        and getattr(model, "theta_draws", None) is not None
    )


def _short(text, limit=34):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


class TopicsOverTime(Panel):
    """Per-topic prevalence trajectories as small multiples."""

    title = "Topics over time"

    def __init__(self, model, timestamps, *, corpus=None, nsims=None, ci=0.95,
                 normalize=True, seed=0, ncols=4):
        from ..shared.inspect import topic_labels, topics_over_time

        self.cap = capabilities(model)
        self._model_ref = model
        self.ci_level = float(ci)
        self.ncols = int(ncols)
        ot = topics_over_time(model, timestamps, normalize=normalize)
        self._times = ot["labels"]
        self._x = _numeric_axis(self._times)
        self._prev = np.asarray(ot["prevalence"], dtype=np.float64)
        self._low = self._high = None
        self.has_ci = False

        if _is_dynamic_keyatm(model):
            from ..core.keyatm import time_prevalence_ci

            result = time_prevalence_ci(model, timestamps, ci=ci, normalize=normalize)
            self._low = result["ci_low"]
            self._high = result["ci_high"]
            self._prev = result["mean"]
            self.has_ci = True
        elif nsims:
            from ..shared.effects import by_strata

            strata = {
                stratum.stratum: stratum for stratum in by_strata(
                    model, timestamps, ci=ci, corpus=corpus, nsims=nsims, seed=seed,
                )
            }
            low = np.full_like(self._prev, np.nan)
            high = np.full_like(self._prev, np.nan)
            for i, timestamp in enumerate(self._times):
                stratum = strata.get(timestamp)
                if stratum is not None:
                    low[i] = np.asarray(stratum.ci_low)
                    high[i] = np.asarray(stratum.ci_high)
            self._low, self._high = low, high
            self.has_ci = True

        k = self._prev.shape[1]
        labels = topic_labels(model)
        self._labels = [
            labels[topic] if topic < len(labels) else f"topic_{topic}"
            for topic in range(k)
        ]

    def to_frame(self):
        import pandas as pd

        rows = []
        for ti, timestamp in enumerate(self._times):
            for topic in range(self._prev.shape[1]):
                row = {
                    "time": timestamp, "topic": topic,
                    "label": self._labels[topic],
                    "prevalence": float(self._prev[ti, topic]),
                }
                if self.has_ci:
                    row["ci_low"] = float(self._low[ti, topic])
                    row["ci_high"] = float(self._high[ti, topic])
                rows.append(row)
        return pd.DataFrame(rows)

    def _grid(self):
        k = self._prev.shape[1]
        ncols = min(self.ncols, k)
        nrows = int(np.ceil(k / ncols))
        return nrows, ncols

    def _figsize(self):
        nrows, ncols = self._grid()
        return (max(6.8, 2.55 * ncols), max(2.9, 1.88 * nrows + 0.65))

    def _draw(self, fig, *, shared_y=True):
        t = theme.tokens()
        k = self._prev.shape[1]
        nrows, ncols = self._grid()
        axes = fig.subplots(
            nrows, ncols, sharex=True, sharey=shared_y, squeeze=False,
            gridspec_kw={"hspace": 0.52, "wspace": 0.24},
        )
        finite_high = self._prev if not self.has_ci else np.where(
            np.isnan(self._high), self._prev, self._high,
        )
        ymax = float(np.nanmax(finite_high))
        ymax = max(ymax, 1e-9)
        for topic in range(k):
            ax = axes[topic // ncols][topic % ncols]
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            color = theme.topic_color(topic, n=k)
            series = self._prev[:, topic]
            ax.plot(
                self._x, series, color=color, lw=1.9, marker="o", ms=3.2,
                mec=t["surface"], mew=0.8, zorder=3,
            )
            if self.has_ci:
                low, high = self._low[:, topic], self._high[:, topic]
                ok = ~np.isnan(low)
                if ok.any():
                    ax.fill_between(
                        self._x[ok], low[ok], high[ok], color=color,
                        alpha=0.16, lw=0, zorder=1,
                    )
            peak = int(np.nanargmax(series))
            ax.scatter(
                [self._x[peak]], [series[peak]], s=38, color=color,
                edgecolor=t["surface"], linewidth=1.1, zorder=4,
            )
            ax.annotate(
                f"{series[peak]:.2f}", (self._x[peak], series[peak]),
                textcoords="offset points", xytext=(0, 8),
                ha="center", va="bottom", fontsize=9.2, color=t["ink_soft"],
            )
            if theme.is_default_topic_label(topic, self._labels[topic]):
                panel_title = f"{topic}"
            else:
                panel_title = f"{topic} · {_short(self._labels[topic])}"
            ax.set_title(
                panel_title, loc="center",
                fontsize=10.6, color=t["ink_soft"], pad=7,
            )
            if topic % ncols == 0:
                ax.set_ylabel(theme.tr("Prevalence", "流行率"), fontsize=9.8, color=t["muted"])
            if topic // ncols == nrows - 1:
                ax.set_xlabel(theme.tr("Time", "时间"), fontsize=9.8, color=t["muted"])
            ax.margins(y=0.16)
            if shared_y:
                ax.set_ylim(0, ymax * 1.14)
            else:
                ax.set_ylim(0, None)
        for idx in range(k, nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        non_numeric = any(
            not isinstance(value, (int, float, np.integer, np.floating))
            for value in self._times
        )
        if non_numeric:
            for ax in axes[-1]:
                if ax.get_visible():
                    ax.set_xticks(self._x)
                    ax.set_xticklabels(
                        [str(value) for value in self._times],
                        rotation=35, ha="right", fontsize=9.2,
                    )
        if self.has_ci:
            source = theme.tr("HMM posterior intervals", "HMM后验区间") \
                if _is_dynamic_keyatm(self._model_ref) else theme.tr("composition intervals", "合成区间")
            subtitle = theme.tr("Mean topic share in each period · {level:.0%} {s}",
                                "各期平均主题占比 · {s}为{level:.0%}",
                                s=source, level=self.ci_level)
        else:
            subtitle = theme.tr("Mean topic share in each period · peak marked on each trajectory",
                                "各期平均主题占比 · 峰值已标记")
        theme.figure_title(fig, theme.tr(self.title, "主题随时间变化"), subtitle, fontsize=10.6)