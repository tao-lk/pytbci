"""Document inspector: theta mixture, topic-attributed tokens, and neighbors.

Three views of a single document for a soft-theta model:

- its theta mixture as a sorted bar chart;
- its tokens with the topic that carries the largest theta-d times phi
  contribution, drawn as tinted chips;
- its neighbors, the documents most associated with the dominant topic.

It is refused for hard-cluster models where a per-token mixed-membership
attribution is meaningless.
"""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel, _require
from .capability import capabilities
from .terms import _topic_word


def _short(text, limit=38):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _trim_snippet(text, budget=58.0):
    """Trim to a visual-width budget where CJK characters count as wide."""
    used = 0.0
    out = []
    for ch in text:
        used += 1.0 if ord(ch) > 127 else 0.55
        if used > budget:
            return "".join(out).rstrip() + "…"
        out.append(ch)
    return "".join(out)


class DocumentInspector(Panel):
    """One document read through its theta mixture, tokens, and neighbors."""

    title = "Document inspector"

    def __init__(self, model, texts, *, doc, top_topics=6, n_neighbors=3,
                 max_tokens=400):
        from ..shared.inspect import find_thoughts, topic_labels

        self.cap = capabilities(model)
        if not self.cap.soft_theta:
            raise ValueError(
                f"{self.cap.name} has degenerate hard-cluster theta; a per-token "
                "topic attribution is not meaningful. Use the document map instead."
            )
        self.doc = int(doc)
        theta = np.asarray(model.doc_topic, dtype=np.float64)
        if not 0 <= self.doc < theta.shape[0]:
            raise ValueError(
                f"doc {self.doc} out of range; num_docs={theta.shape[0]}"
            )
        self._theta = theta[self.doc]
        self._n_topics = int(theta.shape[1])
        self._labels = topic_labels(model)

        order = np.argsort(self._theta)[::-1]
        self._top = [
            int(topic) for topic in order[:top_topics] if self._theta[topic] > 0
        ]
        self._color = {
            topic: theme.topic_color(topic, n=self._n_topics) for topic in self._top
        }
        self.dominant = int(order[0])

        phi = _topic_word(model).astype(np.float64)
        vocab = {word: index for index, word in enumerate(model.vocabulary)}
        raw = texts[self.doc]
        tokens = raw.split() if isinstance(raw, str) else list(raw)
        self._truncated = len(tokens) > max_tokens
        tokens = tokens[:max_tokens]
        self._tokens = []
        for token in tokens:
            wi = vocab.get(token, vocab.get(token.lower()))
            if wi is None:
                self._tokens.append((token, -1, np.nan))
                continue
            post = self._theta * phi[:, wi]
            topic = int(np.argmax(post))
            prob = float(post[topic] / post.sum()) if post.sum() > 0 else np.nan
            self._tokens.append((token, topic, prob))

        self._neighbors = find_thoughts(
            model, texts, topic=self.dominant, n=n_neighbors,
        )

    # --- data ---------------------------------------------------------------
    def to_frame(self):
        import pandas as pd

        rows = [{
            "pos": i, "word": word, "in_vocab": topic >= 0,
            "dominant_topic": (topic if topic >= 0 else None),
            "p_topic": prob,
        } for i, (word, topic, prob) in enumerate(self._tokens)]
        return pd.DataFrame(rows)

    @property
    def theta(self):
        return self._theta

    @property
    def neighbors(self):
        return self._neighbors

    # --- figure -------------------------------------------------------------
    def _estimate_text_lines(self):
        """Conservative line count for sizing the token panel before drawing."""
        units = 0.0
        lines = 1
        for token, _topic, _prob in self._tokens:
            weight = sum(1.15 if ord(ch) > 127 else 0.64 for ch in str(token)) + 0.9
            if units > 0 and units + weight > 82.0:
                lines += 1
                units = 0.0
            units += weight
        return lines

    def _panel_heights(self):
        theta_h = max(1.15, 0.32 * len(self._top) + 0.65)
        text_h = max(1.0, 0.25 * self._estimate_text_lines() + 0.72)
        neigh_h = 0.46 * max(len(self._neighbors), 1) + 0.85
        return theta_h, text_h, neigh_h

    def _figure(self, *, figsize=None, **kwargs):
        plt = _require("matplotlib.pyplot", "viz")
        theme.apply_matplotlib(plt)
        # This panel places token chips from renderer-measured pixel widths;
        # constrained layout would re-flow the axes after those measurements.
        fig = plt.figure(figsize=figsize or self._figsize())
        self._draw(fig, **kwargs)
        return fig

    def _figsize(self):
        theta_h, text_h, neigh_h = self._panel_heights()
        return (8.6, 0.9 + theta_h + text_h + neigh_h + 0.55)

    def _label(self, topic):
        return (
            self._labels[topic] if topic < len(self._labels)
            else f"topic_{topic}"
        )

    def _color_for(self, topic):
        if topic < 0:
            return None
        return self._color.get(topic)

    def _draw(self, fig):
        theta_h, text_h, neigh_h = self._panel_heights()
        gs = fig.add_gridspec(
            3, 1,
            height_ratios=[theta_h, text_h, neigh_h],
            hspace=0.42, left=0.045, right=0.985, top=0.885, bottom=0.025,
        )
        self._draw_theta(fig.add_subplot(gs[0]))
        self._draw_text(fig.add_subplot(gs[1]))
        self._draw_neighbors(fig.add_subplot(gs[2]))
        if theme.is_default_topic_label(self.dominant, self._label(self.dominant)):
            dominant_text = theme.tr("dominant topic {t}", "主导主题{t}", t=self.dominant)
        else:
            dominant_text = theme.tr(
                "dominant topic {t} · {label}", "主导主题{t} · {label}",
                t=self.dominant, label=_short(self._label(self.dominant), 36))
        theme.figure_title(
            fig, theme.tr(self.title, "文档细读"),
            theme.tr("Document {d} · {dom}", "文档{d} · {dom}", d=self.doc, dom=dominant_text),
            fontsize=12.5,
        )

    def _draw_theta(self, ax):
        t = theme.tokens()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        top = self._top
        y = np.arange(len(top))
        vals = np.asarray([self._theta[topic] for topic in top], dtype=float)
        colors = [self._color[topic] for topic in top]
        ax.barh(y, vals, color=colors, height=0.58, zorder=2)
        xmax = max(float(vals.max(initial=0.0)), 1e-9)
        ax.set_xlim(0, xmax * 1.3)
        for i, topic in enumerate(top):
            ax.text(
                vals[i] + xmax * 0.025, i, f"{vals[i]:.3f}", va="center",
                ha="left", fontsize=9.2, color=t["muted"], zorder=4,
            )
        def _row_label(topic):
            if theme.is_default_topic_label(topic, self._label(topic)):
                return str(topic)
            return f"{topic} · {_short(self._label(topic), 36)}"

        ax.set_yticks(y)
        ax.set_yticklabels(
            [_row_label(topic) for topic in top],
            fontsize=9.8, color=t["ink_soft"],
        )
        ax.tick_params(axis="y", length=0, pad=8)
        ax.invert_yaxis()
        ax.set_xlabel(theme.tr("Topic proportion · θ", "主题占比 · θ"), fontsize=9.8, color=t["muted"])
        ax.margins(y=0.14)
        theme.left_title(
            ax, theme.tr("Topic mixture", "主题构成"),
            theme.tr("Leading topics in this document; bars are θ and values are shown beside them",
                     "本篇文档的主导主题；条形长度为θ，数值标于右侧"),
            fontsize=12.5, pad=25,
        )

    def _draw_text(self, ax):
        from matplotlib.font_manager import FontProperties

        t = theme.tokens()
        theme.style_axes(ax, grid=None, spines=("top", "right", "left", "bottom"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if not self._tokens:
            ax.text(0.0, 0.82, theme.tr("No tokens available for this document", "本篇文档没有可用词项"),
                    transform=ax.transAxes, fontsize=10.6, color=t["muted"])
            theme.left_title(
                ax, theme.tr("Words shaded by attributed topic", "词项按归属主题着色"),
                theme.tr("Each token takes the topic with the largest θ · φ contribution · grey tokens fall outside the vocabulary",
                         "每个词项归入θ · φ贡献最大的主题 · 灰色词在词表之外"),
                fontsize=12.5, pad=25,
            )
            return

        # Measure each token with the real renderer so mixed CJK/Latin chips are
        # packed without overlap; fixed character units cannot handle wide glyphs.
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = ax.get_window_extent(renderer)
        inverse = ax.transAxes.inverted()

        def font_for(token):
            non_ascii = any(ord(ch) > 127 for ch in str(token))
            family = "sans-serif" if non_ascii else "monospace"
            return family, FontProperties(family=family, size=8.0)

        pad_x = 8.0
        gap_x = 4.0
        avail = max(bbox.width - 4.0, 1.0)
        lines = []
        current = []
        cursor = 0.0
        for token, topic, _prob in self._tokens:
            family, fp = font_for(token)
            width, _height, _descent = renderer.get_text_width_height_descent(
                str(token), fp, ismath=False,
            )
            colored = self._color_for(topic) is not None
            chip_w = width + (pad_x if colored else 2.0)
            if current and cursor + chip_w > avail:
                lines.append(current)
                current, cursor = [], 0.0
            current.append((str(token), family, colored, topic, cursor, width + 2.0))
            cursor += chip_w + gap_x
        if current:
            lines.append(current)

        font_px = 8.0 * fig.dpi / 72.0
        line_h = font_px * 1.78 + 5.0
        top_px = bbox.y1 - 2.0
        for row, line in enumerate(lines):
            center_y = top_px - row * line_h - line_h * 0.5
            for token, family, colored, topic, x_px, _w in line:
                x_frac, y_frac = inverse.transform((bbox.x0 + 2.0 + x_px, center_y))
                if not colored:
                    ax.text(
                        x_frac, y_frac, token, transform=ax.transAxes,
                        fontsize=9.8, family=family, va="center", ha="left",
                        color=t["subtle"],
                    )
                    continue
                ax.text(
                    x_frac, y_frac, token, transform=ax.transAxes,
                    fontsize=9.8, family=family, va="center", ha="left",
                    color=t["ink"], zorder=3,
                    bbox=dict(
                        boxstyle="round,pad=0.18",
                        facecolor=self._color_for(topic),
                        alpha=0.24, edgecolor="none",
                    ),
                )
        if self._truncated:
            _, y_trunc = inverse.transform((bbox.x0 + 2.0, top_px - len(lines) * line_h - 5.0))
            ax.text(
                0.0, max(0.015, y_trunc), theme.tr("… truncated", "… 已截断"),
                transform=ax.transAxes, fontsize=9.2,
                style="italic", color=t["subtle"], va="top",
            )
        theme.left_title(
            ax, theme.tr("Words shaded by attributed topic", "词项按归属主题着色"),
            theme.tr("Each token takes the topic with the largest θ · φ contribution · grey tokens fall outside the vocabulary",
                     "每个词项归入θ · φ贡献最大的主题 · 灰色词在词表之外"),
            fontsize=12.5, pad=25,
        )

    def _draw_neighbors(self, ax):
        from matplotlib.patches import FancyBboxPatch

        t = theme.tokens()
        theme.style_axes(ax, grid=None, spines=("top", "right", "left", "bottom"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        neighbors = self._neighbors
        dominant_color = theme.topic_color(self.dominant, n=self._n_topics)
        if not neighbors:
            ax.text(0.0, 0.55, theme.tr("No neighbor documents available", "没有近邻文档"),
                    transform=ax.transAxes, fontsize=10.6, color=t["muted"])
        else:
            slots = len(neighbors)
            top = 0.94
            bottom = 0.08
            step = (top - bottom) / slots
            height = step * 0.82
            for i, (idx, prop, text) in enumerate(neighbors):
                y_top = top - i * step
                card = FancyBboxPatch(
                    (0.0, y_top - height), 0.995, height,
                    boxstyle="round,pad=0.006,rounding_size=0.012",
                    transform=ax.transAxes, facecolor=t["surface_alt"],
                    edgecolor=t["border"], linewidth=0.7, zorder=1,
                )
                ax.add_patch(card)
                if text is None:
                    snippet = ""
                elif isinstance(text, (list, tuple)):
                    parts = [str(part) for part in text]
                    has_cjk = any(ord(ch) > 127 for part in parts for ch in part)
                    snippet = "".join(parts) if has_cjk else " ".join(parts)
                else:
                    snippet = " ".join(str(text).split())
                snippet = _trim_snippet(snippet, 58.0)
                ax.text(
                    0.018, y_top - height * 0.5, f"[{idx}]",
                    transform=ax.transAxes, fontsize=9.8, fontweight=600,
                    color=dominant_color, va="center", ha="left", zorder=2,
                )
                ax.text(
                    0.075, y_top - height * 0.5, f"θ {prop:.2f}",
                    transform=ax.transAxes, fontsize=9.8, color=t["muted"],
                    va="center", ha="left", zorder=2,
                )
                ax.text(
                    0.155, y_top - height * 0.5, snippet,
                    transform=ax.transAxes, fontsize=9.8, color=t["ink_soft"],
                    va="center", ha="left", zorder=2,
                )
        if theme.is_default_topic_label(self.dominant, self._label(self.dominant)):
            neighbor_note = theme.tr(
                "Documents most associated with dominant topic {t}",
                "与主导主题{t}关联最强的文档", t=self.dominant)
        else:
            neighbor_note = theme.tr(
                "Documents most associated with dominant topic {t} · {label}",
                "与主导主题{t}关联最强的文档 · {label}",
                t=self.dominant, label=_short(self._label(self.dominant), 40))
        theme.left_title(
            ax, theme.tr("Neighbors", "近邻文档"), neighbor_note, fontsize=12.5, pad=25,
        )