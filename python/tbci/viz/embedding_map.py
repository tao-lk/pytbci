"""The document map: a 2-D view of the document cloud colored by dominant topic.

Coordinates come from one of three paths:

- direct 2-D document coordinates;
- higher-dimensional embeddings projected with PCA, UMAP, t-SNE, or a
  caller-supplied ``projection=`` callable;
- the CLR transform of ``doc_topic`` projected by PCA when no embeddings are given.

PCA is deterministic and distance-faithful; UMAP and t-SNE are neighbor-preserving
supplements whose distances are not metric and whose runs can vary across versions.
"""

from __future__ import annotations

import numpy as np

from . import theme
from . import adapters
from .base import Panel, _require
from .capability import capabilities
from .correlation import _clr

_MAX_CATEGORICAL = 8
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


class DocumentMap(Panel):
    """A 2-D map of the document cloud, colored by dominant topic."""

    title = "Document map"
    interactive = True

    def __init__(self, model, doc_embeddings=None, *, method="pca", projection=None,
                 highlight_topic=None, max_points=20000, seed=0,
                 n_neighbors=15, perplexity=30.0):
        self.cap = capabilities(model)
        self.highlight_topic = None if highlight_topic is None else int(highlight_topic)
        self.seed = int(seed)
        self.method = str(method).lower().replace("-", "")
        if doc_embeddings is None and self.method not in ("pca", "auto", "clr", "clrpca"):
            raise ValueError(
                "method=%r only applies to doc_embeddings; without embeddings the "
                "map is always CLR-PCA of doc_topic" % (method,)
            )
        self._projection_label = "2-D coordinates"

        theta = adapters.doc_topic(model)
        self._dominant = theta.argmax(axis=1)
        self._n_topics = int(theta.shape[1])

        if doc_embeddings is not None:
            coords = np.asarray(doc_embeddings, dtype=np.float64)
            if coords.ndim != 2 or coords.shape[1] < 1:
                raise ValueError(
                    "doc_embeddings must have shape (D, d) with d >= 1; got "
                    f"{tuple(coords.shape)}"
                )
            if coords.shape[0] != self._dominant.shape[0]:
                raise ValueError("doc_embeddings must have one row per document")
            self.source = "document embeddings"
            self.var_explained = None
            if projection is not None:
                if not callable(projection):
                    raise TypeError("projection must be callable or None")
                xy = np.asarray(projection(coords), dtype=np.float64)
                if xy.shape != (coords.shape[0], 2):
                    raise ValueError(
                        "projection must return shape (D, 2); got "
                        f"{tuple(xy.shape)}"
                    )
                self._projection_label = "custom projection"
            elif coords.shape[1] == 2 and self.method in (
                "pca", "raw", "none", "auto", "2d"
            ):
                xy = coords
                self._projection_label = "2-D coordinates"
            elif self.method == "pca":
                if coords.shape[1] < 2:
                    raise ValueError("PCA needs at least two embedding dimensions")
                centered = coords - coords.mean(axis=0, keepdims=True)
                u, s, _vt = np.linalg.svd(centered, full_matrices=False)
                xy = u[:, :2] * s[:2]
                total = float(np.sum(s ** 2))
                self.var_explained = (
                    float(np.sum(s[:2] ** 2) / total) if total > 0 else None
                )
                self._projection_label = "PCA"
            elif self.method == "umap":
                try:
                    import umap
                except ImportError as exc:
                    raise ImportError(
                        "method='umap' needs umap-learn; install it with "
                        "pip install \"pytbci[umap]\", pass projection= with an "
                        "external reducer, or use method='pca'"
                    ) from exc
                # umap 0.6 adds a second nearest-neighbor backend RINND and
                # recursive initialization. Force the legacy 0.5.x pipeline
                # when supported so both series share embedding behaviour and
                # no FutureWarning is raised.
                kwargs = dict(
                    n_components=2,
                    n_neighbors=int(n_neighbors),
                    random_state=self.seed,
                )
                try:
                    import inspect

                    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
                        kwargs["compatibility_layout"] = True
                except (TypeError, ValueError):
                    pass
                reducer = umap.UMAP(**kwargs)
                xy = np.asarray(reducer.fit_transform(coords), dtype=np.float64)
                self._projection_label = "UMAP, non-metric"
            elif self.method == "tsne":
                try:
                    from sklearn.manifold import TSNE
                except ImportError as exc:
                    raise ImportError(
                        "method='tsne' needs scikit-learn; install it, pass "
                        "projection= with an external reducer, or use method='pca'"
                    ) from exc
                n = coords.shape[0]
                effective = max(1.0, min(float(perplexity), float(n - 1)))
                reducer = TSNE(
                    n_components=2, perplexity=effective, random_state=self.seed,
                    init="pca" if n > 3 else "random",
                )
                xy = np.asarray(reducer.fit_transform(coords), dtype=np.float64)
                self._projection_label = "t-SNE, non-metric"
            else:
                raise ValueError(
                    "method must be 'pca', 'umap', 'tsne', or 'raw', got "
                    f"{method!r}"
                )
        else:
            if theta.ndim != 2:
                raise ValueError("model.doc_topic must be a 2-D array")
            if theta.shape[1] < 2:
                raise ValueError("document map needs at least 2 topics for CLR-PCA")
            clr = _clr(theta)
            centered = clr - clr.mean(axis=0, keepdims=True)
            u, s, _vt = np.linalg.svd(centered, full_matrices=False)
            xy = u[:, :2] * s[:2]
            total = float(np.sum(s ** 2))
            self.var_explained = (
                float(np.sum(s[:2] ** 2) / total) if total > 0 else None
            )
            self.source = "topic proportions"
            self._projection_label = "CLR-PCA"

        self.n_total = xy.shape[0]
        self._sample = self._subsample(self.n_total, max_points)
        self.sampled = len(self._sample) < self.n_total
        self._xy = xy[self._sample]
        self._dom = self._dominant[self._sample]

    def _subsample(self, n, max_points):
        if n <= max_points:
            return np.arange(n)
        rng = np.random.default_rng(self.seed)
        idx = []
        for group in np.unique(self._dominant):
            gi = np.where(self._dominant == group)[0]
            take = min(len(gi), max(1, round(len(gi) * max_points / n)))
            idx.append(rng.choice(gi, size=take, replace=False))
        out = np.concatenate(idx)
        rng.shuffle(out)
        return out

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame({
            "doc": self._sample,
            "x": self._xy[:, 0],
            "y": self._xy[:, 1],
            "dominant_topic": self._dom,
            "sampled": self.sampled,
        })

    def _palette_topics(self):
        topics = sorted(int(topic) for topic in np.unique(self._dom))
        limit = min(_MAX_CATEGORICAL, len(theme.tokens()["sequence"]))
        return topics, len(topics) <= limit

    def _figsize(self):
        return (7.1, 5.5)

    def _subtitle(self):
        source = theme.tr("topic proportions", "主题比例") \
            if self.source == "topic proportions" else theme.tr("document embeddings", "文档嵌入")
        proj = self._projection_label
        if proj == "CLR-PCA":
            proj = "CLR-PCA"
        elif proj.startswith("UMAP"):
            proj = theme.tr("UMAP, non-metric", "UMAP，非度量")
        elif proj.startswith("t-SNE"):
            proj = theme.tr("t-SNE, non-metric", "t-SNE，非度量")
        elif proj == "custom projection":
            proj = theme.tr("custom projection", "自定义投影")
        elif proj == "PCA":
            proj = "PCA"
        parts = [source, proj]
        if self.var_explained is not None:
            parts.append(theme.tr("{p:.0%} of variance in 2 axes", "两轴解释{p:.0%}方差",
                                  p=self.var_explained))
        elif self._projection_label in ("UMAP, non-metric", "t-SNE, non-metric"):
            parts.append(theme.tr("distances are not meaningful", "距离不可直接解释"))
        if self.sampled:
            parts.append(theme.tr("showing {s:,} of {n:,} documents", "显示{n:,}篇中的{s:,}篇",
                                  s=len(self._sample), n=self.n_total))
        parts.append(theme.tr("each point is one document", "每点为一篇文档"))
        return " · ".join(parts)

    def _caption(self):
        return f"{self.title} · {self._subtitle()}"

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="both", spines=("top", "right", "left", "bottom"))
        xy, dom = self._xy, self._dom
        topics, categorical = self._palette_topics()

        if self.highlight_topic is not None:
            other = dom != self.highlight_topic
            hit = dom == self.highlight_topic
            ax.scatter(
                xy[other, 0], xy[other, 1], s=10, c=t["dead"], alpha=0.28,
                linewidths=0, zorder=2, label=theme.tr("Other documents", "其他文档"),
            )
            color = theme.topic_color(self.highlight_topic, n=self._n_topics)
            marker = _MARKERS[self.highlight_topic % len(_MARKERS)]
            ax.scatter(
                xy[hit, 0], xy[hit, 1], s=22, c=color, alpha=0.86, marker=marker,
                edgecolors=t["surface"], linewidths=0.35, zorder=3,
                label=theme.tr("Topic {t}", "主题 {t}", t=self.highlight_topic),
            )
            if hit.any():
                cx, cy = float(np.median(xy[hit, 0])), float(np.median(xy[hit, 1]))
                ax.annotate(
                    str(self.highlight_topic), (cx, cy), ha="center", va="center",
                    fontsize=9.8, fontweight=700,
                    color=theme.readable_ink(color),
                    bbox=dict(
                        boxstyle="round,pad=0.38", facecolor=t["surface"],
                        edgecolor=color, linewidth=1.4,
                    ),
                    zorder=6,
                )
            ax.legend(
                loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                fontsize=9.8, markerscale=1.6, handletextpad=0.4, labelspacing=0.8,
            )
        elif categorical:
            for topic in topics:
                mask = dom == topic
                color = theme.topic_color(topic, n=self._n_topics)
                marker = _MARKERS[topic % len(_MARKERS)]
                ax.scatter(
                    xy[mask, 0], xy[mask, 1], s=18, c=color, alpha=0.72, marker=marker,
                    edgecolors=t["surface"], linewidths=0.25, zorder=2,
                    label=theme.tr("Topic {t}", "主题 {t}", t=topic),
                )
                if mask.any():
                    cx, cy = float(np.median(xy[mask, 0])), float(np.median(xy[mask, 1]))
                    ax.annotate(
                        str(topic), (cx, cy), ha="center", va="center",
                        fontsize=9.8, fontweight=700, color=theme.readable_ink(color),
                        bbox=dict(
                            boxstyle="circle,pad=0.3", facecolor=color,
                            edgecolor=t["surface"], linewidth=1.1,
                        ),
                        zorder=6,
                    )
            ax.legend(
                loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                fontsize=9.8, markerscale=1.7, handletextpad=0.4, labelspacing=0.65,
                title=theme.tr("Dominant topic", "主导主题"), title_fontsize=9.8,
            )
        else:
            hb = ax.hexbin(
                xy[:, 0], xy[:, 1], gridsize=42, cmap=theme.seq_cmap(),
                mincnt=1, linewidths=0, zorder=2,
            )
            cbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.035)
            theme.style_colorbar(cbar, theme.tr("Documents per cell", "每格文档数"))
            ax.text(
                0.985, 0.02,
                theme.tr("{n} topics · pass highlight_topic= to isolate one", "{n}个主题 · 传入highlight_topic可单独高亮", n=len(topics)),
                transform=ax.transAxes, fontsize=9.2, ha="right", va="bottom",
                color=t["muted"], zorder=5,
                bbox=dict(
                    boxstyle="round,pad=0.35", facecolor=t["surface"],
                    edgecolor=t["border"], linewidth=0.7, alpha=0.92,
                ),
            )

        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        ax.set_xlabel(theme.tr("Dimension 1", "维度1"), fontsize=9.8, color=t["muted"])
        ax.set_ylabel(theme.tr("Dimension 2", "维度2"), fontsize=9.8, color=t["muted"])
        theme.left_title(ax, theme.tr(self.title, "文档地图"), self._subtitle())

    def to_html(self, path=None, **kwargs):
        """An interactive Plotly scatter colored by dominant topic."""
        with self._style_scope():
            fig = self._to_html_body(**kwargs)
            self._finish_plotly(fig)
            if path is not None:
                options = dict(kwargs)
                config = dict(options.pop("config", None) or {})
                config.setdefault("responsive", True)
                config.setdefault("displaylogo", False)
                options["config"] = config
                fig.write_html(path, **options)
        return fig

    def _to_html_body(self, **kwargs):
        go = _require("plotly.graph_objects", "viz")
        t = theme.tokens()
        df = self.to_frame()
        xy, dom = self._xy, self._dom
        topics, categorical = self._palette_topics()
        fig = go.Figure()
        base_hover = theme.tr(
            "document %{customdata[0]}<br>topic %{customdata[1]}<br>dimension 1 %{x:.2f}<br>dimension 2 %{y:.2f}<extra></extra>",
            "文档%{customdata[0]}<br>主题%{customdata[1]}<br>维度1 %{x:.2f}<br>维度2 %{y:.2f}<extra></extra>",
        )
        if self.highlight_topic is not None:
            other = dom != self.highlight_topic
            hit = dom == self.highlight_topic
            if other.any():
                fig.add_trace(go.Scattergl(
                    x=xy[other, 0], y=xy[other, 1], mode="markers",
                    name=theme.tr("Other documents", "其他文档"),
                    customdata=np.column_stack([self._sample[other], dom[other]]),
                    marker=dict(size=5, color=t["dead"], opacity=0.3),
                    hovertemplate=base_hover,
                ))
            if hit.any():
                color = theme.topic_color(self.highlight_topic, n=self._n_topics)
                fig.add_trace(go.Scattergl(
                    x=xy[hit, 0], y=xy[hit, 1], mode="markers",
                    name=theme.tr("Topic {t}", "主题 {t}", t=self.highlight_topic),
                    customdata=np.column_stack([self._sample[hit], dom[hit]]),
                    marker=dict(size=7, color=color, opacity=0.88,
                                line=dict(width=0.6, color=t["surface"])),
                    hovertemplate=base_hover,
                ))
        elif categorical:
            for topic in topics:
                mask = dom == topic
                color = theme.topic_color(topic, n=self._n_topics)
                fig.add_trace(go.Scattergl(
                    x=xy[mask, 0], y=xy[mask, 1], mode="markers",
                    name=theme.tr("Topic {t}", "主题 {t}", t=topic),
                    customdata=np.column_stack([self._sample[mask], dom[mask]]),
                    marker=dict(size=6, color=color, opacity=0.76),
                    hovertemplate=base_hover,
                ))
        else:
            fig.add_trace(go.Scattergl(
                x=xy[:, 0], y=xy[:, 1], mode="markers",
                name=theme.tr("Documents", "文档"),
                customdata=np.column_stack([self._sample, dom]),
                marker=dict(
                    size=5.5, color=dom.astype(float), opacity=0.74,
                    colorscale=theme.plotly_scale("seq"), showscale=True,
                    colorbar=dict(
                        title=dict(text=theme.tr("Dominant topic", "主导主题"),
                                   font=dict(size=11, color=t["muted"])),
                        thickness=10, len=0.62, outlinewidth=0,
                        tickfont=dict(size=10, color=t["muted"]),
                    ),
                ),
                hovertemplate=base_hover,
            ))
        theme.plotly_layout(
            fig, title=theme.tr(self.title, "文档地图"), subtitle=self._subtitle(),
            height=590,
            showlegend=self.highlight_topic is not None or categorical,
            margin=dict(l=76, r=44, b=64),
        )
        fig.update_xaxes(
            title_text=theme.tr("Dimension 1", "维度1"), showticklabels=False, ticks="",
            zeroline=False, showgrid=True, gridcolor=t["grid_soft"],
        )
        fig.update_yaxes(
            title_text=theme.tr("Dimension 2", "维度2"), showticklabels=False, ticks="",
            zeroline=False, showgrid=True, gridcolor=t["grid_soft"],
        )
        fig.update_traces(hoverlabel=dict(bgcolor=t["ink"], font=dict(color="#ffffff")))
        return fig