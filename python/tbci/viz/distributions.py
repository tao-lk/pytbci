"""Term distribution, word cloud, topic bubble and document count panels.

All four panels read only ``topic_word`` and ``doc_topic`` so they work for every
built-in and external topic model without a model-specific branch.
"""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _phi(model):
    phi = np.asarray(model.topic_word, dtype=np.float64)
    if phi.ndim == 3:
        marginal = getattr(model, "topic_word_marginal", None)
        phi = np.asarray(marginal, dtype=np.float64) if marginal is not None else phi.mean(axis=1)
    return phi


def _theta(model):
    return np.asarray(model.doc_topic, dtype=np.float64)


def _vocab(model, n):
    vocab = getattr(model, "vocabulary", None)
    if vocab is None:
        return [f"term_{i}" for i in range(n)]
    return [str(x) for x in vocab]


def _topic_label(model, topic):
    names = getattr(model, "topic_names", None)
    if names is not None and topic < len(names):
        label = str(names[topic])
        if not theme.is_default_topic_label(topic, label):
            return label
    return theme.tr("topic {t}", "主题{t}", t=topic)


def _char_units(word):
    total = 0.0
    for ch in str(word):
        total += 1.0 if ord(ch) > 127 else 0.56
    return max(total, 0.6)


class WordCloud(Panel):
    """Weighted word cloud of one topic, placed deterministically without overlaps."""

    title = "Word cloud"

    def __init__(self, model, *, topic=0, n=70):
        self.model = model
        self.topic = int(topic)
        self.n = int(min(max(int(n), 8), 140))
        phi = _phi(model)
        vocab = _vocab(model, phi.shape[1])
        order = np.argsort(-phi[self.topic], kind="stable")[: self.n]
        self._words = [vocab[j] for j in order]
        self._weights = [float(phi[self.topic, j]) for j in order]
        self._layout = self._place(self._words, self._weights)

    @staticmethod
    def _place(words, weights):
        if not words:
            return []
        w = np.asarray(weights, dtype=np.float64)
        lo, hi = float(w.min()), float(w.max())
        span = max(hi - lo, 1e-12)
        placed = []
        layout = []
        for idx, (word, weight) in enumerate(zip(words, weights)):
            frac = (float(weight) - lo) / span
            size = 11.0 + 31.0 * frac ** 0.85
            width = _char_units(word) * size / 620.0
            height = size * 1.12 / 350.0
            best = None
            for step in range(1800):
                angle = step * 0.38 + idx * 0.11
                radius = 0.0065 * step ** 0.62
                x = 0.5 + radius * np.cos(angle) * 1.35
                y = 0.5 + radius * np.sin(angle) * 0.78
                box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
                if box[0] < 0.015 or box[2] > 0.985 or box[1] < 0.02 or box[3] > 0.98:
                    continue
                ok = True
                for other in placed:
                    if not (box[2] + 0.004 < other[0] or box[0] - 0.004 > other[2]
                            or box[3] + 0.004 < other[1] or box[1] - 0.004 > other[3]):
                        ok = False
                        break
                if ok:
                    best = (x, y, box)
                    break
            if best is None:
                continue
            placed.append(best[2])
            layout.append((word, float(weight), round(best[0], 4), round(best[1], 4), round(size, 2)))
        return layout

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(
            self._layout,
            columns=["term", "prob", "x", "y", "fontsize"],
        )

    def _figsize(self):
        return (8.2, 5.2)

    def _draw(self, fig, **kwargs):
        import matplotlib.pyplot as plt
        from matplotlib import cm, colors as mcolors

        t = theme.tokens()
        ax = fig.add_subplot(111)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        if not self._layout:
            ax.text(0.5, 0.5, theme.tr("No terms to draw", "没有可绘制的词项"),
                    ha="center", va="center", fontsize=12.5, color=t["muted"])
            theme.left_title(ax, theme.tr("Word cloud · topic {t}", "主题词云 · 主题 {t}",
                                          t=self.topic))
            return
        cmap = theme.seq_cmap()
        weights = [row[1] for row in self._layout]
        lo, hi = min(weights), max(weights)
        span = max(hi - lo, 1e-12)
        for word, weight, x, y, size in self._layout:
            frac = (weight - lo) / span
            color = mcolors.to_hex(cmap(0.42 + 0.58 * frac))
            ax.text(
                x, y, word, ha="center", va="center",
                fontsize=size, color=color, fontweight=600 if frac > 0.55 else 500,
            )
        label = _topic_label(self.model, self.topic)
        theme.left_title(
            ax,
            theme.tr("Word cloud · {label}", "主题词云 · {label}", label=label),
            theme.tr("Top {n} terms weighted by P(w | topic)", "前{n}个词项 · 按P(词|主题)加权",
                     n=len(self._layout)),
        )


class WordProbabilityHistogram(Panel):
    """Histogram of the highest-probability words in one topic."""

    title = "Word probability histogram"

    def __init__(self, model, *, topic=0, n=80):
        self.model = model
        self.topic = int(topic)
        self.n = int(min(max(int(n), 10), int(_phi(model).shape[1])))
        phi = _phi(model)
        vocab = _vocab(model, phi.shape[1])
        order = np.argsort(-phi[self.topic], kind="stable")[: self.n]
        self._words = [vocab[j] for j in order]
        self._probs = np.asarray(phi[self.topic, order], dtype=np.float64)

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame({
            "term": self._words,
            "prob": self._probs,
            "rank": np.arange(1, len(self._words) + 1),
            "cum_share": np.cumsum(self._probs) / max(self._probs.sum(), 1e-300),
        })

    def _figsize(self):
        return (7.2, 4.6)

    def _draw(self, fig, **kwargs):
        import matplotlib.pyplot as plt

        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="y")
        probs = self._probs
        bins = max(8, min(24, int(np.sqrt(len(probs)) * 2)))
        ax.hist(
            probs, bins=bins, color=t["primary"], alpha=0.88,
            edgecolor=t["surface"], linewidth=1.1, zorder=3,
        )
        median = float(np.median(probs))
        mean = float(np.mean(probs))
        ax.axvline(median, color=t["accent"], lw=1.4, ls="--", zorder=4)
        ax.axvline(mean, color=t["primary_deep"], lw=1.4, ls=":", zorder=4)
        top_label = theme.tr("max {w} · {p:.3f}", "最大值{w} · {p:.3f}",
                             w=self._words[0], p=float(probs[0]))
        ax.text(0.98, 0.95, top_label, transform=ax.transAxes, ha="right", va="top",
                fontsize=10.3, color=t["ink_soft"])
        ax.text(median, ax.get_ylim()[1] * 0.96, theme.tr("median {v:.3f}", "中位数{v:.3f}", v=median),
                ha="center", va="bottom", fontsize=9.6, color=t["accent"])
        ax.set_xlabel(theme.tr("P(w | topic)", "P(词 | 主题)"))
        ax.set_ylabel(theme.tr("Number of terms", "词项数量"))
        label = _topic_label(self.model, self.topic)
        theme.left_title(
            ax,
            theme.tr("Word probability histogram · {label}", "词汇概率分布 · {label}", label=label),
            theme.tr("Top {n} terms; mean {m:.4f}, median {md:.4f}",
                     "前{n}个词项 · 均值{m:.4f} · 中位数{md:.4f}",
                     n=len(probs), m=mean, md=median),
        )
        theme.note_text(fig, theme.tr(
            "Probability mass is concentrated in a few terms; the tail is expected under a topic distribution.",
            "主题词概率集中在少数词项，长尾分布符合主题分布特征。",
        ))


class TopicBubble(Panel):
    """Topic-level bubble chart: prevalence, exclusivity and dominant-document count."""

    title = "Topic bubble"

    def __init__(self, model, *, topn=10):
        self.model = model
        self.topn = int(topn)
        phi = _phi(model)
        theta = _theta(model)
        k = phi.shape[0]
        self._prevalence = theta.mean(axis=0) if theta.size else np.zeros(k)
        self._exclusivity = np.array([
            float(np.sort(phi[t])[-self.topn:].sum() / max(phi[t].sum(), 1e-300))
            for t in range(k)
        ])
        dominant = np.argmax(theta, axis=1) if theta.size else np.array([], dtype=int)
        self._dominant = np.bincount(dominant, minlength=k).astype(float)

    def to_frame(self):
        import pandas as pd

        names = getattr(self.model, "topic_names", None)
        labels = [str(names[t]) if names is not None and t < len(names) else f"topic_{t}"
                  for t in range(len(self._prevalence))]
        return pd.DataFrame({
            "topic": np.arange(len(self._prevalence)),
            "topic_name": labels,
            "prevalence": self._prevalence,
            "exclusivity": self._exclusivity,
            "dominant_docs": self._dominant,
        })

    def _figsize(self):
        return (7.0, 4.8)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="both")
        k = len(self._prevalence)
        colors = [theme.topic_color(i, n=k) for i in range(k)]
        sizes = 90.0 + 620.0 * self._dominant / max(float(self._dominant.max()), 1.0)
        ax.scatter(
            self._prevalence, self._exclusivity, s=sizes, c=colors,
            alpha=0.82, edgecolors=t["surface"], linewidths=1.8, zorder=4,
        )
        ax.margins(x=0.14, y=0.16)
        for i in range(k):
            ax.annotate(
                str(i), (self._prevalence[i], self._exclusivity[i]),
                ha="center", va="center", fontsize=9.6, fontweight=700,
                color=theme.readable_ink(colors[i]), zorder=5,
            )
        ax.axvline(float(np.median(self._prevalence)), color=t["border"], lw=1.0, ls="--", zorder=1)
        ax.axhline(float(np.median(self._exclusivity)), color=t["border"], lw=1.0, ls="--", zorder=1)
        ax.set_xlabel(theme.tr("Mean topic prevalence", "平均主题占比"))
        ax.set_ylabel(theme.tr("Top-{n} word mass", "前{n}词概率质量", n=self.topn))
        theme.left_title(
            ax,
            theme.tr("Topic bubble", "主题气泡图"),
            theme.tr("Position: prevalence and exclusivity; size: dominant documents",
                     "位置表示流行率与排他性 · 气泡大小表示主导文档数"),
        )


class TopicDocumentHistogram(Panel):
    """Number of documents whose dominant topic is each topic."""

    title = "Documents per topic"

    def __init__(self, model):
        self.model = model
        theta = _theta(model)
        k = _phi(model).shape[0]
        dominant = np.argmax(theta, axis=1) if theta.size else np.array([], dtype=int)
        self._counts = np.bincount(dominant, minlength=k).astype(int)
        names = getattr(model, "topic_names", None)
        self._labels = [str(names[t]) if names is not None and t < len(names) else f"topic_{t}"
                        for t in range(k)]

    def to_frame(self):
        import pandas as pd

        total = max(int(self._counts.sum()), 1)
        return pd.DataFrame({
            "topic": np.arange(len(self._counts)),
            "topic_name": self._labels,
            "documents": self._counts,
            "share": self._counts / total,
        })

    def _figsize(self):
        return (7.2, 4.3)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="y")
        k = len(self._counts)
        colors = [theme.topic_color(i, n=k) for i in range(k)]
        x = np.arange(k)
        bars = ax.bar(x, self._counts, color=colors, width=0.64, zorder=3)
        total = max(int(self._counts.sum()), 1)
        for bar, count in zip(bars, self._counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + max(self._counts.max(), 1) * 0.015,
                f"{int(count)}\n{count / total:.1%}", ha="center", va="bottom",
                fontsize=9.8, color=t["ink_soft"], linespacing=1.15,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in range(k)])
        ax.set_xlabel(theme.tr("Topic", "主题"))
        ax.set_ylabel(theme.tr("Documents", "文档数量"))
        ax.set_ylim(0, max(self._counts.max(), 1) * 1.22)
        theme.left_title(
            ax,
            theme.tr("Documents per dominant topic", "主题文档数量分布"),
            theme.tr("Each document counted once under its highest-probability topic",
                     "每篇文档按最高主题概率归入一个主题"),
        )


def word_cloud(model, *, topic=0, n=70) -> WordCloud:
    return WordCloud(model, topic=topic, n=n)


def word_probability_histogram(model, *, topic=0, n=80) -> WordProbabilityHistogram:
    return WordProbabilityHistogram(model, topic=topic, n=n)


def topic_bubble(model, *, topn=10) -> TopicBubble:
    return TopicBubble(model, topn=topn)


def topic_document_histogram(model) -> TopicDocumentHistogram:
    return TopicDocumentHistogram(model)


__all__ = [
    "WordCloud", "WordProbabilityHistogram", "TopicBubble",
    "TopicDocumentHistogram", "word_cloud", "word_probability_histogram",
    "topic_bubble", "topic_document_histogram",
]