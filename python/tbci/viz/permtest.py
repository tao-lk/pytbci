"""Observed effect against permutation null distribution, one panel per topic."""

from __future__ import annotations

from . import theme
from .base import Panel


def _short(text, limit=36):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


class PermutationTestPlot(Panel):
    """Observed effect versus permutation null distribution, per topic."""

    title = "Permutation test"

    def __init__(self, results, *, covariate_name=None):
        self._results = results
        self._covariate_name = covariate_name or "covariate effect"

    def to_frame(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_frame() needs pandas; install it with pip install pandas"
            ) from exc
        rows = [result.as_dict() for result in self._results]
        return pd.DataFrame(rows)

    def _figsize(self):
        k = len(self._results)
        ncols = min(max(k, 1), 3)
        nrows = max(1, (k + ncols - 1) // ncols)
        return (4.3 * ncols, 3.05 * nrows + 0.55)

    def _draw(self, fig, **kwargs):
        import numpy as np

        t = theme.tokens()
        results = self._results
        k = len(results)
        if k == 0:
            ax = fig.subplots()
            ax.text(
                0.5, 0.5, "No permutation results to display",
                ha="center", va="center", fontsize=10, color=t["muted"],
            )
            ax.set_axis_off()
            return
        ncols = min(k, 3)
        nrows = (k + ncols - 1) // ncols
        axes = fig.subplots(
            nrows, ncols, squeeze=False,
            gridspec_kw={"hspace": 0.48, "wspace": 0.24},
        )
        color_null = t["primary"]
        color_obs = t["accent"]

        for idx, result in enumerate(results):
            row, col = divmod(idx, ncols)
            ax = axes[row][col]
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            null = np.asarray(result.null, dtype=float)
            observed = float(result.observed)
            finite = np.isfinite(null)
            if finite.any():
                bins = max(10, min(28, int(np.sqrt(finite.sum())) + 4))
                ax.hist(
                    null[finite], bins=bins, color=color_null, alpha=0.8,
                    edgecolor=t["surface"], linewidth=0.9, zorder=2,
                )
            ax.axvline(observed, color=color_obs, lw=2.1, zorder=4)
            ax.axvline(0.0, color=t["zero"], lw=1.0, ls=(0, (3, 3)), zorder=1)
            pvalue = float(result.pvalue)
            p_text = f"p = {pvalue:.3f}" if np.isfinite(pvalue) else "p = NA"
            ax.text(
                0.975, 0.955, p_text, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.2, color=t["ink_soft"], zorder=5,
                bbox=dict(
                    boxstyle="round,pad=0.3", facecolor=t["surface"],
                    edgecolor=t["border"], linewidth=0.7,
                ),
            )
            ax.text(
                0.025, 0.955, f"obs {observed:+.3f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.8, color=color_obs, zorder=5,
            )
            if theme.is_default_topic_label(result.topic, result.topic_name):
                panel_title = f"{result.topic}"
            else:
                panel_title = f"{result.topic} · {_short(result.topic_name)}"
            ax.set_title(
                panel_title, loc="left",
                fontsize=8.8, color=t["ink_soft"], pad=7,
            )
            if row == nrows - 1:
                ax.set_xlabel(self._covariate_name, fontsize=8.4, color=t["muted"])
            if col == 0:
                ax.set_ylabel("Permutation count", fontsize=8.4, color=t["muted"])
            ax.margins(y=0.18)
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))

        for idx in range(k, nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row][col].set_visible(False)

        theme.figure_title(
            fig, self.title,
            "Bars show the permutation null · vertical rule marks the observed effect"
            " · dashed line at zero",
            fontsize=10.6,
        )