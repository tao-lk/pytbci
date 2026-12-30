"""Prevalence-by-group heatmap across the levels of a grouping variable."""

from __future__ import annotations

import numpy as np

from . import theme
from . import adapters
from .base import Panel
from .capability import capabilities


def _short(text, limit=28):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


class PrevalenceHeatmap(Panel):
    """Mean topic prevalence within each level of a grouping variable."""

    title = "Topic prevalence by group"

    def __init__(self, model, groups, *, corpus=None, nsims=None, ci=0.95, seed=0):
        from ..shared.effects import by_strata
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        self.ci_level = float(ci)
        strata = (
            by_strata(model, groups, ci=ci, corpus=corpus, nsims=nsims, seed=seed)
            if nsims else by_strata(adapters.doc_topic(model), groups, ci=ci)
        )
        self._strata = strata
        self._groups = [stratum.stratum for stratum in strata]
        self._mean = np.vstack([np.asarray(stratum.mean) for stratum in strata])
        self._low = np.vstack([np.asarray(stratum.ci_low) for stratum in strata])
        self._high = np.vstack([np.asarray(stratum.ci_high) for stratum in strata])
        self._n = [int(stratum.n) for stratum in strata]
        k = self._mean.shape[1]
        labels = topic_labels(model)
        self._labels = [
            labels[topic] if topic < len(labels) else f"topic_{topic}"
            for topic in range(k)
        ]

    def to_frame(self):
        import pandas as pd

        rows = []
        for gi, group in enumerate(self._groups):
            for topic in range(self._mean.shape[1]):
                rows.append({
                    "group": group,
                    "n": self._n[gi],
                    "topic": topic,
                    "label": self._labels[topic],
                    "prevalence": float(self._mean[gi, topic]),
                    "ci_low": float(self._low[gi, topic]),
                    "ci_high": float(self._high[gi, topic]),
                })
        return pd.DataFrame(rows)

    def matrix(self):
        """The group by topic mean-prevalence matrix as a wide DataFrame."""
        import pandas as pd

        return pd.DataFrame(
            self._mean, index=[str(group) for group in self._groups],
            columns=[
                f"{topic}: {self._labels[topic]}"
                for topic in range(self._mean.shape[1])
            ],
        )

    def _figsize(self):
        g, k = self._mean.shape
        return (max(5.8, 0.74 * k + 2.1), max(3.1, 0.5 * g + 1.7))

    def _draw(self, fig, *, annot=None):
        from matplotlib.colors import to_hex

        t = theme.tokens()
        g, k = self._mean.shape
        if annot is None:
            annot = g * k <= 100
        ax = fig.subplots()
        ax.set_facecolor(t["surface_alt"])
        cmap = theme.seq_cmap()
        vmax = float(self._mean.max()) if self._mean.size else 1.0
        vmax = max(vmax, 1e-9)
        im = ax.imshow(
            self._mean, cmap=cmap, aspect="auto", vmin=0.0, vmax=vmax,
            interpolation="nearest",
        )
        ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, g, 1), minor=True)
        ax.grid(which="minor", color=t["surface"], linewidth=1.6)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        xlabels = [
            str(topic)
            if theme.is_default_topic_label(topic, self._labels[topic])
            else f"{topic} · {_short(self._labels[topic], 18)}"
            for topic in range(k)
        ]
        ax.set_xticks(range(k))
        ax.set_yticks(range(g))
        rotation = 0 if k <= 4 else 30
        ha = "center" if k <= 4 else "right"
        ax.set_xticklabels(xlabels, fontsize=9.8, rotation=rotation, ha=ha, color=t["ink_soft"])
        ax.set_yticklabels(
            [f"{_short(group, 22)} · n={n}" for group, n in zip(self._groups, self._n)],
            fontsize=9.8, color=t["ink_soft"],
        )
        ax.tick_params(length=0, pad=6)
        if annot:
            row_max = self._mean.argmax(axis=1)
            font = 7.6 if g * k <= 48 else (6.8 if g * k <= 75 else 6.0)
            for gi in range(g):
                for topic in range(k):
                    value = float(self._mean[gi, topic])
                    ax.text(
                        topic, gi, f"{value:.2f}", ha="center", va="center",
                        fontsize=font, color=theme.readable_ink(
                            to_hex(cmap(value / vmax))
                        ),
                        fontweight=600 if topic == int(row_max[gi]) else 400,
                    )
        ax.set_xlabel(theme.tr("Topic", "主题"), fontsize=10.6, color=t["muted"], labelpad=8)
        cbar = fig.colorbar(
            im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.05, aspect=30,
        )
        theme.style_colorbar(cbar, theme.tr("Mean topic prevalence", "平均主题占比"))
        note = theme.tr("Mean θ per group · bold marks each row's leading topic", "各组平均θ · 粗体标记该组主导主题")
        theme.left_title(ax, theme.tr(self.title, "分组主题占比"), note)