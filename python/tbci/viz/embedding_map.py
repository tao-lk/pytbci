"""The document map: a 2-D view of the document cloud colored by dominant topic.

Coordinates come from one of three paths:

- direct 2-D document coordinates;
- higher-dimensional document embeddings projected with PCA, UMAP, t-SNE, or a
  caller-supplied ``projection=`` callable;
- the CLR transform of ``doc_topic`` projected by PCA when no embeddings are given.

PCA is deterministic and distance-faithful; UMAP and t-SNE are neighbor-preserving
supplements whose distances are not metric and whose runs can vary across versions.
"""

from __future__ import annotations

import numpy as np

from .base import SEQ_CMAP, Panel, _require
from .capability import capabilities
from .correlation import _clr

_OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
              "#0072B2", "#D55E00", "#CC79A7", "#000000"]
_GRAY = "#CCCCCC"
_HIGHLIGHT = "#0072B2"
_MAX_CATEGORICAL = 8


class DocumentMap(Panel):
    """A 2-D map of the document cloud, colored by dominant topic.

    ``doc_embeddings`` may be already 2-D or any higher-dimensional embedding
    matrix. ``method`` selects the projection: ``"pca"`` (default), ``"umap"``,
    ``"tsne"``, or ``"raw"`` for direct 2-D coordinates. A ``projection`` callable
    overrides ``method`` so an external library can supply coordinates without
    adding a runtime dependency.
    """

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

        theta = np.asarray(model.doc_topic, dtype=np.float64)
        self._dominant = theta.argmax(axis=1)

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
                        "method='umap' needs umap-learn; install it, pass "
                        "projection= with an external reducer, or use method='pca'"
                    ) from exc
                reducer = umap.UMAP(
                    n_components=2, n_neighbors=int(n_neighbors), random_state=self.seed
                )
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
            self.var_explained = float(np.sum(s[:2] ** 2) / total) if total > 0 else None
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
        for g in np.unique(self._dominant):
            gi = np.where(self._dominant == g)[0]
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
        topics = sorted(int(t) for t in np.unique(self._dom))
        return topics, len(topics) <= _MAX_CATEGORICAL

    def _figsize(self):
        return (6.5, 5.5)

    def _caption(self):
        tail = self._projection_label
        if self.var_explained is not None:
            tail += f", {self.var_explained:.0%} of variance in 2 axes"
        elif self._projection_label in ("UMAP, non-metric", "t-SNE, non-metric"):
            tail += "; distances are not meaningful"
        if self.sampled:
            tail += f"; showing {len(self._sample):,} of {self.n_total:,} (sampled)"
        return f"{self.title} — {self.source}; {tail}"

    def _draw(self, fig):
        ax = fig.subplots()
        xy, dom = self._xy, self._dom
        topics, categorical = self._palette_topics()

        if self.highlight_topic is not None:
            other = dom != self.highlight_topic
            hit = dom == self.highlight_topic
            ax.scatter(xy[other, 0], xy[other, 1], s=8, c=_GRAY, alpha=0.35, linewidths=0)
            ax.scatter(xy[hit, 0], xy[hit, 1], s=14, c=_HIGHLIGHT, alpha=0.85,
                       linewidths=0, label=f"topic {self.highlight_topic}")
            ax.legend(fontsize=7, loc="best", markerscale=1.5)
        elif categorical:
            for i, t in enumerate(topics):
                m = dom == t
                ax.scatter(xy[m, 0], xy[m, 1], s=12, c=_OKABE_ITO[i % len(_OKABE_ITO)],
                           alpha=0.75, linewidths=0, label=f"topic {t}")
            ax.legend(fontsize=7, loc="best", ncol=2, markerscale=1.5)
        else:
            hb = ax.hexbin(xy[:, 0], xy[:, 1], gridsize=40, cmap=SEQ_CMAP, mincnt=1)
            fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="documents")
            ax.text(0.99, 0.01, f"{len(topics)} topics — pass highlight_topic= to color one",
                    transform=ax.transAxes, fontsize=6, ha="right", va="bottom", color="0.4")

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("dimension 1")
        ax.set_ylabel("dimension 2")
        ax.set_title(self._caption(), fontsize=9)

    def to_html(self, path=None, **kwargs):
        """An interactive Plotly scatter colored by dominant topic."""
        px = _require("plotly.express", "viz")
        import pandas as pd

        df = self.to_frame()
        df = df.rename(columns={"dominant_topic": "topic"})
        df["topic"] = df["topic"].astype(str)
        topics, categorical = self._palette_topics()
        if self.highlight_topic is not None:
            df["topic"] = np.where(
                df["dominant_topic"] == self.highlight_topic
                if "dominant_topic" in df.columns else df["topic"] == str(self.highlight_topic),
                f"topic {self.highlight_topic}",
                "other")
        fig = px.scatter(
            df, x="x", y="y", color="topic", render_mode="webgl",
            hover_data={"doc": True, "x": False, "y": False},
            color_discrete_sequence=_OKABE_ITO if categorical else None,
            title=self._caption(),
        )
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_layout(xaxis_title="dimension 1", yaxis_title="dimension 2",
                          legend_title="dominant topic")
        if path is not None:
            fig.write_html(path)
        return fig
