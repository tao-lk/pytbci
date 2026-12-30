"""Views for multilingual and hierarchical topic structures."""

from __future__ import annotations

import numpy as np

from . import adapters
from . import theme
from .base import Panel


class CrossLingualTermComparison(Panel):
    """Compare leading words of one aligned topic across languages."""

    title = "Cross-lingual topic words"

    def __init__(self, model, *, topic=0, n=6):
        self.model = model
        self.topic = int(topic)
        self.n = int(n)
        self._langs = adapters.languages(model)
        if not self._langs:
            raise ValueError(
                f"{type(model).__name__} exposes no per-language topic_word view"
            )
        self._rows = []
        self._by_lang = {}
        for lang in self._langs:
            phi, vocab = adapters.language_view(model, lang)
            if self.topic < 0 or self.topic >= phi.shape[0]:
                raise IndexError(
                    f"topic index {self.topic} is outside range {phi.shape[0]}"
                )
            order = np.argsort(-phi[self.topic])[: self.n]
            words = [vocab[i] for i in order]
            weights = [float(phi[self.topic, i]) for i in order]
            self._by_lang[lang] = list(zip(words, weights))
            for rank, (word, weight) in enumerate(zip(words, weights)):
                self._rows.append(
                    {
                        "language": lang,
                        "topic": self.topic,
                        "rank": rank,
                        "word": word,
                        "weight": weight,
                    }
                )

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self._rows)

    def _figsize(self):
        return (7.8, max(2.7, 1.25 * len(self._langs) + 1.5))

    def _draw(self, fig):
        t = theme.tokens()
        num_langs = len(self._langs)
        axes = fig.subplots(num_langs, 1, squeeze=False).ravel()
        color = theme.topic_color(self.topic, n=self._topic_count())
        for ax, lang in zip(axes, self._langs):
            theme.style_axes(ax, grid="x")
            pairs = self._by_lang[lang][::-1]
            words = [w for w, _ in pairs]
            vals = np.asarray([v for _, v in pairs], dtype=float)
            y = np.arange(len(words))
            ax.barh(y, vals, height=0.58, color=color, edgecolor="none", zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels(words, fontsize=10.2, color=t["ink_soft"])
            ax.set_xlim(0, max(float(vals.max(initial=0.0)) * 1.22, 1e-12))
            for i, val in enumerate(vals):
                ax.text(
                    val + max(float(vals.max(initial=0.0)) * 0.02, 1e-6),
                    i,
                    f"{val:.3f}",
                    va="center",
                    ha="left",
                    fontsize=9.4,
                    color=t["muted"],
                )
            ax.set_title(lang, fontsize=11.8, fontweight=600, color=t["ink_soft"], pad=7)
            ax.set_xlabel(
                theme.tr("P(w | topic, language)", "P(词 | 主题, 语言)"),
                fontsize=10.0,
            )
        theme.figure_title(
            fig,
            theme.tr(
                "Cross-lingual topic words · topic {topic}",
                "跨语言主题词 · 主题{topic}",
                topic=self.topic,
            ),
            subtitle=theme.tr(
                "{model} · aligned topics across languages",
                "{model} · 各语言对齐主题",
                model=type(self.model).__name__,
            ),
            fontsize=15.0,
        )

    def _topic_count(self):
        phi, _ = adapters.language_view(self.model, self._langs[0])
        return int(phi.shape[0])


class HierarchicalTopicMatrix(Panel):
    """Super-topic to sub-topic probability matrix for the PA model."""

    title = "Hierarchical topic structure"

    def __init__(self, model):
        matrix = getattr(model, "super_sub", None)
        if matrix is None:
            raise ValueError(f"{type(model).__name__} exposes no super_sub matrix")
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise RuntimeError("super_sub must be a two-dimensional matrix")
        self.model = model
        self._matrix = arr
        self._rows = [f"super {i}" for i in range(arr.shape[0])]
        names = getattr(model, "topic_names", None)
        self._cols = [
            str(names[j]) if names is not None and j < len(names) else f"sub {j}"
            for j in range(arr.shape[1])
        ]

    def to_frame(self):
        import pandas as pd

        rows = []
        for i, r in enumerate(self._rows):
            for j, c in enumerate(self._cols):
                rows.append(
                    {
                        "super_topic": r,
                        "sub_topic": c,
                        "probability": float(self._matrix[i, j]),
                    }
                )
        return pd.DataFrame(rows)

    def _figsize(self):
        return (
            max(6.2, 1.05 * len(self._cols) + 2.4),
            max(3.4, 0.55 * len(self._rows) + 2.1),
        )

    def _draw(self, fig):
        from matplotlib import colors as mcolors

        t = theme.tokens()
        ax = fig.add_subplot(111)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "tbci_seq", [t["surface"], t["primary_soft"], t["primary_deep"]]
        )
        arr = self._matrix
        im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=0.0, vmax=max(float(arr.max()), 1e-12))
        ax.set_xticks(np.arange(len(self._cols)))
        ax.set_xticklabels(self._cols, rotation=24 if max(map(len, self._cols)) > 8 else 0,
                           ha="right" if max(map(len, self._cols)) > 8 else "center",
                           fontsize=10.0)
        ax.set_yticks(np.arange(len(self._rows)))
        ax.set_yticklabels(self._rows, fontsize=10.0)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center",
                        fontsize=9.4,
                        color=theme.readable_ink(mcolors.to_hex(
                            cmap(float(arr[i, j]) / max(float(arr.max()), 1e-12)))))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.outline.set_visible(False)
        theme.left_title(
            ax,
            theme.tr("Hierarchical topic structure", "层级主题结构"),
            theme.tr("{model} · super-topic to sub-topic probabilities",
                     "{model} · 上层主题到子主题的概率分配",
                     model=type(self.model).__name__),
        )


def cross_lingual_term_comparison(model, **kwargs) -> CrossLingualTermComparison:
    """Compare one topic's leading words across languages."""
    return CrossLingualTermComparison(model, **kwargs)


def hierarchical_topic_matrix(model) -> HierarchicalTopicMatrix:
    """Super-topic to sub-topic distribution matrix for PA."""
    return HierarchicalTopicMatrix(model)