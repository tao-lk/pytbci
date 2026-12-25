"""Term barchart and topic-similarity views.

A term barchart shows one topic's leading words under a named weighting mode and
gates each mode on the model's capability descriptor. The similarity heatmap
keeps every pairwise topic relation at full fidelity, seriated by hierarchical
clustering. The interactive build pairs both views behind a topic dropdown.
"""

from __future__ import annotations

from . import theme
from .base import Panel, _require


def _fig_text(value, limit):
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _topic_word(model):
    from ..shared.coherence import _as_topic_word

    phi = _as_topic_word(model)
    if phi.ndim == 3:
        # SAGE exposes a K x G x V array; the group-agnostic panels use the
        # group-averaged marginal and the wording panel reads the full array.
        marg = getattr(model, "topic_word_marginal", None)
        phi = phi.mean(axis=1) if marg is None else marg
    return phi


def _scored_words(model, topic, mode, n, cap):
    import numpy as np

    from ..shared.inspect import frex, label_topics, relevance

    if mode not in cap.word_modes:
        raise ValueError(
            f"mode={mode!r} is not valid for {cap.name}; "
            f"available modes: {cap.word_modes}"
        )
    phi = _topic_word(model)
    vocab = list(model.vocabulary)
    if mode == "prob":
        idx = np.argsort(phi[topic])[::-1][:n]
        return [(vocab[i], float(phi[topic, i])) for i in idx]
    if mode == "frex":
        return frex(phi, vocab, n=n)[topic]
    if mode == "relevance":
        return relevance(phi, vocab, topic=topic, n=n)
    if mode == "lift":
        marg = np.clip(phi.mean(axis=0), 1e-12, None)
        lift = phi[topic] / marg
        idx = np.argsort(lift)[::-1][:n]
        return [(vocab[i], float(lift[i])) for i in idx]
    if mode == "score":
        return label_topics(phi, vocab, n=n)[topic]["score"]
    raise ValueError(f"unknown mode {mode!r}")


class TermBarchart(Panel):
    """Leading words of one topic under a named weighting mode."""

    title = "Leading words"

    def __init__(self, model, *, topic, mode="prob", n=10, texts=None,
                 error_bars=False, n_boot=100, seed=0):
        import numpy as np

        from ..shared.inspect import topic_labels

        self.cap = capabilities_for(model)
        self.topic = int(topic)
        self.mode = mode
        self.n = n
        self._words = _scored_words(model, self.topic, mode, n, self.cap)
        self._labels = topic_labels(model)
        self._label = (
            self._labels[self.topic]
            if self.topic < len(self._labels) else f"topic_{self.topic}"
        )
        theta = np.asarray(model.doc_topic, dtype=np.float64)
        self._n_topics = int(theta.shape[1])
        self._prevalence = float(theta.mean(axis=0)[self.topic])

        self._overlay = None
        if mode == "prob":
            phi = _topic_word(model)
            vocab = {w: i for i, w in enumerate(model.vocabulary)}
            pw = theta.mean(axis=0) @ phi
            self._overlay = [
                float(pw[vocab[w]]) if w in vocab else 0.0 for w, _ in self._words
            ]
        self._inclusion = None
        if error_bars:
            from ..shared.effects import standard_errors

            tw = standard_errors(
                model, texts, of="top_words", method="bootstrap",
                n_boot=n_boot, topn=n, seed=seed,
            )
            cells = {w: (p, lo, hi) for (w, p, lo, hi) in tw[self.topic].words}
            self._inclusion = [cells.get(w) for w, _ in self._words]

    def to_frame(self):
        import pandas as pd

        rows = []
        for i, (w, val) in enumerate(self._words):
            row = {"topic": self.topic, "rank": i, "word": w, "weight": val}
            if self._overlay is not None:
                row["corpus_weight"] = self._overlay[i]
            if self._inclusion is not None and self._inclusion[i] is not None:
                p, lo, hi = self._inclusion[i]
                row.update(inclusion_prob=p, inclusion_low=lo, inclusion_high=hi)
            rows.append(row)
        return pd.DataFrame(rows)

    def _figsize(self):
        return (6.6, max(2.9, 0.37 * len(self._words) + 1.55))

    def _draw(self, fig):
        import numpy as np

        t = theme.tokens()
        words = [w for w, _ in self._words][::-1]
        vals = np.asarray([v for _, v in self._words][::-1], dtype=float)
        y = np.arange(len(words))
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left", "bottom"))
        color = theme.topic_color(self.topic, n=_topic_count(self))
        if self._overlay is not None:
            overlay = np.asarray(self._overlay[::-1], dtype=float)
            ax.barh(
                y, overlay, height=0.66, color=t["primary_soft"],
                edgecolor="none", zorder=1, label=theme.tr("Corpus frequency", "语料频率"),
            )
        ax.barh(
            y, vals, height=0.5, color=color, edgecolor="none", zorder=2,
            label=theme.tr("Topic weight", "主题权重"),
        )
        if self._inclusion is not None:
            inc = [cell for cell in self._inclusion[::-1] if cell is not None]
            if inc:
                errs = np.asarray(
                    [[max(0.0, p - lo) for p, lo, hi in inc],
                     [max(0.0, hi - p) for p, lo, hi in inc]], dtype=float,
                )
                ax.errorbar(
                    vals, y, xerr=errs, fmt="none", ecolor=t["ink_soft"],
                    elinewidth=0.9, capsize=2.2, zorder=4,
                )
        span = float(max(vals.max(initial=0.0), 1e-12))
        if self._overlay is not None:
            span = max(span, float(max(self._overlay)))
        ax.set_xlim(0, span * 1.22)
        ax.set_ylim(-0.65, len(words) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels(words, fontsize=10.6, color=t["ink_soft"])
        for i, val in enumerate(vals):
            ax.text(
                val + span * 0.025, i, _fmt_weight(val), va="center", ha="left",
                fontsize=9.8, color=t["muted"], zorder=5,
            )
        ax.set_xlabel(theme.tr("P(w | topic)", "P(词 | 主题)") if self.mode == "prob" else self.mode)
        ax.xaxis.grid(True, color=t["grid"], lw=0.75, zorder=0)
        if self._overlay is not None or self._inclusion is not None:
            handles, labels = ax.get_legend_handles_labels()
            theme.auto_legend(
                ax, handles, labels, frameon=True,
                facecolor=t["surface"], edgecolor=t["border"], framealpha=0.92,
                borderpad=0.6, handlelength=1.0, fontsize=9.8,
            )
        if theme.is_default_topic_label(self.topic, self._label):
            title = theme.tr("Topic {t}", "主题 {t}", t=self.topic)
        else:
            title = theme.tr("Topic {t} · {label}", "主题 {t} · {label}",
                             t=self.topic, label=_fig_text(self._label, 46))
        mode_label = theme.tr(
            self.mode, {"prob": "概率", "frex": "FREX", "lift": "提升度",
                        "score": "得分", "relevance": "相关度"}.get(self.mode, self.mode),
        ) if theme.get_language() == "zh" else self.mode
        subtitle = theme.tr(
            "{model} · {mode} weights · prevalence {prev:.1%} · top {n}",
            "{model} · {mode}权重 · 流行率{prev:.1%} · 前{n}词",
            model=self.cap.name, mode=mode_label, prev=self._prevalence, n=len(words),
        )
        if self.mode == "prob":
            subtitle += theme.tr(" · pale bars = corpus frequency", " · 浅色条为语料频率")
        theme.left_title(ax, title, subtitle)


def _topic_count(panel):
    value = getattr(panel, "_n_topics", None)
    if value is not None:
        return int(value)
    return None


def _fmt_weight(value):
    magnitude = abs(float(value))
    if magnitude >= 100:
        return f"{value:.0f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    if magnitude >= 0.001:
        return f"{value:.3f}"
    return f"{value:.1e}"


def capabilities_for(model):
    from .capability import capabilities

    return capabilities(model)


def _topic_distance(model, cap):
    """K x K distance: sqrt-Jensen-Shannon for simplex phi, cosine otherwise."""
    import numpy as np

    phi = _topic_word(model).astype(np.float64)
    k = phi.shape[0]
    if cap.prob_simplex_words:
        p = phi / np.clip(phi.sum(axis=1, keepdims=True), 1e-12, None)

        def ent(a):
            return -(a * np.log(np.clip(a, 1e-12, None))).sum(axis=-1)

        h = ent(p)
        d = np.zeros((k, k))
        for i in range(k):
            m = 0.5 * (p[i] + p)
            js = ent(m) - 0.5 * (h[i] + h)
            d[i] = np.sqrt(np.clip(js, 0.0, None))
        d = 0.5 * (d + d.T)
        np.fill_diagonal(d, 0.0)
        return d, "sqrt Jensen-Shannon"
    norm = phi / np.clip(np.linalg.norm(phi, axis=1, keepdims=True), 1e-12, None)
    d = 1.0 - norm @ norm.T
    np.fill_diagonal(d, 0.0)
    return np.clip(d, 0.0, None), "cosine distance"


def _seriate(dist):
    """Hierarchical-clustering leaf order; identity when scipy is absent."""
    k = dist.shape[0]
    if k < 3:
        return list(range(k)), None
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
        from scipy.spatial.distance import squareform
    except ImportError:
        return list(range(k)), None
    condensed = squareform(dist, checks=False)
    z = linkage(condensed, method="average")
    z = optimal_leaf_ordering(z, condensed)
    return list(leaves_list(z)), z


class TopicSimilarity(Panel):
    """Seriated K x K topic-similarity heatmap at full pairwise fidelity."""

    title = "Topic similarity"

    def __init__(self, model):
        from ..shared.inspect import topic_labels

        self.cap = capabilities_for(model)
        self._dist, self.metric = _topic_distance(model, self.cap)
        self._order, self._linkage = _seriate(self._dist)
        self._labels = topic_labels(model)

    def to_frame(self):
        import numpy as np
        import pandas as pd

        order = self._order
        sim = 1.0 - self._dist
        labels = [
            f"{t}: {self._labels[t] if t < len(self._labels) else t}"
            for t in order
        ]
        return pd.DataFrame(
            sim[np.ix_(order, order)], index=labels, columns=labels,
        )

    def _figsize(self):
        k = len(self._order)
        side = max(5.0, 0.44 * k + 2.5 if k <= 9 else 0.34 * k + 2.9)
        return (side, side)

    def _draw(self, fig):
        import numpy as np
        from matplotlib.colors import to_hex

        t = theme.tokens()
        order = self._order
        k = len(order)
        sim = (1.0 - self._dist)[np.ix_(order, order)]
        cmap = theme.seq_cmap()
        ax = fig.subplots()
        ax.set_facecolor(t["surface_alt"])
        im = ax.imshow(
            sim, cmap=cmap, vmin=0.0, vmax=1.0,
            interpolation="nearest", aspect="equal",
        )
        # White hairlines between cells make the matrix read as a grid of tiles
        # instead of a smooth image, which matters once K grows past a handful.
        ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
        ax.grid(which="minor", color=t["surface"], linewidth=1.6)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        annotate = k <= 10
        if annotate:
            for i in range(k):
                for j in range(k):
                    value = float(sim[i, j])
                    ax.text(
                        j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=9.2 if k <= 8 else 6.3,
                        color=theme.readable_ink(to_hex(cmap(value))),
                        fontweight=600 if i == j else 400,
                    )
        tick_font = 8.2 if k <= 8 else 7.2
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels([str(x) for x in order], fontsize=tick_font, color=t["muted"])
        ax.set_yticklabels([str(x) for x in order], fontsize=tick_font, color=t["muted"])
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel(theme.tr("topic", "主题"), fontsize=10.6, color=t["muted"])
        ax.set_ylabel(theme.tr("topic", "主题"), fontsize=10.6, color=t["muted"])
        cbar = fig.colorbar(
            im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.05, aspect=32,
        )
        theme.style_colorbar(cbar, theme.tr("similarity", "相似度"))
        theme.left_title(
            ax, theme.tr("Topic similarity", "主题相似度"),
            theme.tr("1 − {metric} · seriated by hierarchical clustering · anchored at 0",
                     "1 − {metric} · 层次聚类排序 · 下界固定为0", metric=self.metric),
        )


class _InteractiveFigure:
    """Thin wrapper around a Plotly Figure with a path-writing ``to_html``."""

    def __init__(self, figure):
        self.figure = figure

    def to_html(self, path=None, **kwargs):
        if path is None:
            return self.figure.to_html(**kwargs)
        self.figure.write_html(path, **kwargs)
        return path

    def __getattr__(self, name):
        return getattr(self.figure, name)


def term_topic_browser(model, *, n=10, mode="prob", show_header=True, font=None,
                       title=theme.UNSET, subtitle=theme.UNSET,
                       caption=theme.UNSET):
    """Interactive topic overview: seriated heatmap plus a term browser."""
    go = _require("plotly.graph_objects", "viz")
    from plotly.subplots import make_subplots
    import numpy as np

    t = theme.tokens()
    cap = capabilities_for(model)
    sim_panel = TopicSimilarity(model)
    order = sim_panel._order
    sim = (1.0 - sim_panel._dist)[np.ix_(order, order)]
    tick = [str(x) for x in order]
    phi = _topic_word(model)
    topics = list(range(phi.shape[0]))
    weight_label = theme.tr("P(w | topic)", "P(词 | 主题)") if mode == "prob" else mode
    mode_label = theme.tr(
        mode, {"prob": "概率", "frex": "FREX", "lift": "提升度",
               "score": "得分", "relevance": "相关度"}.get(mode, mode),
    ) if theme.get_language() == "zh" else mode

    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.14,
        subplot_titles=(theme.tr("Topic similarity", "主题相似度"), theme.tr("Leading words · {mode}", "主题词项 · {mode}", mode=mode_label)),
    )
    fig.add_trace(
        go.Heatmap(
            z=sim, x=tick, y=tick, colorscale=theme.plotly_scale("seq"),
            zmin=0.0, zmax=1.0, xgap=2, ygap=2,
            colorbar=dict(
                title=dict(text=theme.tr("similarity", "相似度"), font=dict(size=11, color=t["muted"])),
                thickness=10, len=0.62, x=0.455, y=0.42,
                outlinewidth=0, tickfont=dict(size=10, color=t["muted"]),
            ),
            hovertemplate=theme.tr("topic %{x} vs topic %{y}<br>similarity %{z:.3f}<extra></extra>", "主题 %{x} 与主题 %{y}<br>相似度 %{z:.3f}<extra></extra>"),
        ),
        row=1, col=1,
    )
    for topic in topics:
        words = _scored_words(model, topic, mode, n, cap)
        ws = [w for w, _ in words][::-1]
        vs = [v for _, v in words][::-1]
        fig.add_trace(
            go.Bar(
                x=vs, y=ws, orientation="h",
                marker=dict(color=theme.topic_color(topic, n=len(topics)), line=dict(width=0)),
                visible=(topic == topics[0]), name=f"topic {topic}", showlegend=False,
                hovertemplate="%{y}<br>" + theme.tr("P(w | topic)", "P(词 | 主题)") + " %{x:.4g}<extra></extra>",
            ),
            row=1, col=2,
        )
    steps = []
    for i, topic in enumerate(topics):
        visible = [True] + [j == i for j in range(len(topics))]
        steps.append(dict(
            label=theme.tr("Topic {t}", "主题 {t}", t=topic), method="update", args=[{"visible": visible}],
        ))
    default_title = theme.tr(
        "{model} · topics and their words", "{model} · 主题与代表词",
        model=cap.name,
    ) if show_header else None
    default_subtitle = theme.tr(
        "Select a topic to inspect its leading words; the matrix stays ordered",
        "切换主题查看代表词，相似度矩阵保持聚类顺序",
    ) if show_header else None
    resolved_title = default_title if title is theme.UNSET else title
    resolved_subtitle = default_subtitle if subtitle is theme.UNSET else subtitle
    resolved_caption = None if caption is theme.UNSET else caption
    theme.plotly_layout(
        fig,
        title=resolved_title,
        subtitle=resolved_subtitle,
        caption=resolved_caption,
        height=500, width=1080, showlegend=False,
        margin=dict(l=66, r=36, t=58 if not resolved_title else 124, b=56),
        font=font,
    )
    fig.update_layout(
        updatemenus=[dict(
            buttons=steps, x=0.985, xanchor="right",
            y=1.16 if show_header else 1.08, yanchor="top",
            showactive=True, bgcolor=t["surface"], bordercolor=t["border"],
            borderwidth=1, font=dict(size=11, color=t["ink_soft"]),
            active=0, direction="down",
        )],
        bargap=0.3,
    )
    fig.update_annotations(font=dict(size=11.5, color=t["ink_soft"]))
    axis = dict(showgrid=False, showline=False, ticks="", automargin=True,
                tickfont=dict(size=11, color=t["muted"]),
                title_font=dict(size=11.5, color=t["muted"]))
    fig.update_xaxes(title_text=theme.tr("topic", "主题"), row=1, col=1, **axis)
    fig.update_yaxes(title_text=theme.tr("topic", "主题"), row=1, col=1, **axis)
    fig.update_xaxes(
        title_text=weight_label, showgrid=True, gridcolor=t["grid"],
        zeroline=False, showline=False, row=1, col=2
    )
    fig.update_yaxes(row=1, col=2, **axis)
    return _InteractiveFigure(fig)