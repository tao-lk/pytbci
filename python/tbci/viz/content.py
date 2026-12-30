"""Content-covariate wording view across groups."""

from __future__ import annotations

import numpy as np

from . import theme
from . import adapters
from .base import Panel
from .capability import capabilities


def _short(text, limit=24):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _per_group_topic_word(model, cap):
    if not cap.content_covariate:
        raise ValueError(
            f"{cap.name} has no content covariate; the per-group wording view needs "
            "an STM or SAGE content model fit with content=."
        )
    if hasattr(model, "topic_word_by_group"):
        try:
            arr = np.asarray(model.topic_word_by_group, dtype=np.float64)
        except RuntimeError as exc:
            raise ValueError(
                f"{cap.name} was fit without a content covariate; refit with content= "
                "to use the per-group wording view."
            ) from exc
    else:
        arr = adapters.topic_word(model)
    if arr.ndim != 3:
        raise ValueError(
            f"{cap.name} did not expose a per-group topic-word array; refit with content=."
        )
    return arr, list(model.groups)


class ContentCovariate(Panel):
    """One topic's wording across content-covariate groups."""

    title = "Topic wording by group"

    def __init__(self, model, *, topic, n=10):
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        arr, self.groups = _per_group_topic_word(model, self.cap)
        self.topic = int(topic)
        if not 0 <= self.topic < arr.shape[0]:
            raise ValueError(
                f"topic {self.topic} out of range; num_topics={arr.shape[0]}"
            )
        self.n = int(n)
        phi = arr[self.topic]
        vocab = adapters.vocabulary(model)

        seen, ids = set(), []
        for group_index in range(phi.shape[0]):
            for index in np.argsort(phi[group_index])[::-1][: self.n]:
                if int(index) not in seen:
                    seen.add(int(index))
                    ids.append(int(index))
        mean = phi.mean(axis=0)
        ids.sort(key=lambda index: -mean[index])
        self._ids = ids
        self._words = [vocab[index] for index in ids]
        self._mat = phi[:, ids].T
        labels = topic_labels(model)
        self.label = (
            labels[self.topic] if self.topic < len(labels)
            else f"topic_{self.topic}"
        )

    def to_frame(self):
        import pandas as pd

        topn_by_group = {}
        for group_index in range(self._mat.shape[1]):
            order = np.argsort(self._mat[:, group_index])[::-1][: self.n]
            topn_by_group[group_index] = {int(i) for i in order}
        rows = []
        for wi, word in enumerate(self._words):
            for gi, group in enumerate(self.groups):
                rows.append({
                    "topic": self.topic, "group": group, "word": word,
                    "prob": float(self._mat[wi, gi]),
                    "in_group_top": wi in topn_by_group[gi],
                })
        return pd.DataFrame(rows)

    def matrix(self):
        import pandas as pd

        return pd.DataFrame(
            self._mat, index=self._words, columns=[str(group) for group in self.groups],
        )

    def _figsize(self):
        w, g = self._mat.shape
        return (max(5.4, 1.1 * g + 2.5), max(3.2, 0.34 * w + 1.7))

    def _draw(self, fig):
        from matplotlib.colors import to_hex

        t = theme.tokens()
        w, g = self._mat.shape
        ax = fig.subplots()
        ax.set_facecolor(t["surface_alt"])
        cmap = theme.seq_cmap()
        vmax = max(float(self._mat.max(initial=0.0)), 1e-9)
        im = ax.imshow(
            self._mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=vmax,
            interpolation="nearest",
        )
        ax.set_xticks(np.arange(-0.5, g, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, w, 1), minor=True)
        ax.grid(which="minor", color=t["surface"], linewidth=1.6)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(range(g))
        ax.set_yticks(range(w))
        rotation = 0 if g <= 4 else 28
        ha = "center" if g <= 4 else "right"
        ax.set_xticklabels(
            [_short(group, 22) for group in self.groups], fontsize=9.8,
            rotation=rotation, ha=ha, color=t["ink_soft"],
        )
        ax.set_yticklabels(self._words, fontsize=9.8, color=t["ink_soft"])
        ax.tick_params(length=0, pad=6)
        topn = {}
        for gi in range(g):
            order = np.argsort(self._mat[:, gi])[::-1][: self.n]
            topn[gi] = {int(i) for i in order}
        cell_count = w * g
        if cell_count <= 140:
            font = 7.0 if cell_count <= 80 else 6.1
            for wi in range(w):
                for gi in range(g):
                    value = float(self._mat[wi, gi])
                    ax.text(
                        gi, wi, f"{value:.3f}", ha="center", va="center",
                        fontsize=font, color=theme.readable_ink(
                            to_hex(cmap(value / vmax))
                        ),
                        fontweight=600 if wi in topn[gi] else 400,
                    )
        ax.set_xlabel(theme.tr("Content group", "内容分组"), fontsize=10.6, color=t["muted"], labelpad=8)
        cbar = fig.colorbar(
            im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.05, aspect=30,
        )
        theme.style_colorbar(cbar, theme.tr("P(word | topic, group)", "P(词 | 主题, 分组)"))
        subtitle = theme.tr(
            "P(word | topic, group) · bold marks each group's leading words · top {n} union",
            "P(词 | 主题, 分组) · 粗体标记各组代表词 · 前{n}词并集", n=self.n)
        if theme.is_default_topic_label(self.topic, self.label):
            heading = theme.tr("Topic {t}", "主题 {t}", t=self.topic)
        else:
            heading = theme.tr("Topic {t} · {label}", "主题 {t} · {label}",
                               t=self.topic, label=_short(self.label, 42))
        theme.left_title(ax, heading, subtitle)

    def contrast(self, model, group_a, group_b, *, n=10):
        return model.word_contrast(self.topic, group_a, group_b, n=n)