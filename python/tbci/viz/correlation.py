"""Compositionally aware topic correlation.

Raw across-document correlation of theta is compositionally biased: the closure
constraint forces a spurious negative correlation even under independence. This
panel offers clr-transformed correlation, clr partial correlation, the model's
logistic-normal eta-space correlation, and the biased raw correlation as a
labeled reference. The diverging map is centered at zero and seriated by
hierarchical clustering.
"""

from __future__ import annotations

import numpy as np

from . import theme
from . import adapters
from .base import Panel
from .capability import capabilities
from .terms import _seriate

_METHOD_LABEL = {
    "clr": "clr变换相关 · 闭合校正",
    "partial": "clr偏相关 · 固定其余主题",
    "eta": "逻辑正态η空间相关 · 模型隐含",
    "raw": "原始θ相关 · 存在闭合偏误",
}


def _method_label(method):
    if theme.get_language() == "zh":
        return _METHOD_LABEL.get(method, method)
    return {
        "clr": "clr-transformed correlation · closure-corrected",
        "partial": "clr partial correlation · other topics held fixed",
        "eta": "logistic-normal eta-space correlation · model-implied",
        "raw": "raw theta correlation · compositionally biased",
    }.get(method, method)


def _clr(theta):
    """Centered-log-ratio of a D x K composition, clipping zeros first."""
    values = np.clip(np.asarray(theta, dtype=np.float64), 1e-12, None)
    logt = np.log(values)
    return logt - logt.mean(axis=1, keepdims=True)


def _partial_from_corr(cor):
    """Partial-correlation matrix from a correlation matrix via its precision."""
    prec = np.linalg.pinv(cor)
    scale = np.sqrt(np.clip(np.diag(prec), 1e-12, None))
    partial = -prec / np.outer(scale, scale)
    np.fill_diagonal(partial, 1.0)
    return partial


class TopicCorrelation(Panel):
    """A compositionally aware topic-correlation heatmap."""

    title = "Topic correlation"

    def __init__(self, model, *, method="clr", seriate=True):
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        if not self.cap.soft_theta:
            raise ValueError(
                f"{self.cap.name} has degenerate hard-cluster theta; topic "
                "correlation is not meaningful. Use the topic-similarity heatmap."
            )
        if method not in _METHOD_LABEL:
            raise ValueError(f"method must be one of {sorted(_METHOD_LABEL)}")
        self.method = method
        theta = adapters.doc_topic(model)
        k = theta.shape[1]
        self._topics = list(range(k))

        if method == "eta":
            try:
                cov = np.asarray(model.topic_covariance, dtype=np.float64)
            except (AttributeError, RuntimeError):
                raise ValueError(
                    f"{self.cap.name} exposes no topic_covariance; method='eta' is "
                    "for CTM and STM. Use method='clr' for a closure-corrected estimate."
                ) from None
            scale = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
            self._cor = np.nan_to_num(cov / np.outer(scale, scale))
            np.fill_diagonal(self._cor, 1.0)
            self._topics = list(range(cov.shape[0]))
            self.reference = k - 1
        elif method == "raw":
            self._cor = np.nan_to_num(np.corrcoef(theta.T))
            self.reference = None
        else:
            cor = np.nan_to_num(np.corrcoef(_clr(theta).T))
            self._cor = _partial_from_corr(cor) if method == "partial" else cor
            self.reference = None

        labels = topic_labels(model)
        self._labels = [
            labels[topic] if topic < len(labels) else f"topic_{topic}"
            for topic in self._topics
        ]
        if seriate and len(self._topics) >= 3:
            dist = np.clip(1.0 - self._cor, 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            dist = 0.5 * (dist + dist.T)
            self._order, _ = _seriate(dist)
        else:
            self._order = list(range(len(self._topics)))

    def to_frame(self):
        import pandas as pd

        order = self._order
        names = [f"{self._topics[i]}: {self._labels[i]}" for i in order]
        return pd.DataFrame(
            self._cor[np.ix_(order, order)], index=names, columns=names,
        )

    def _figsize(self):
        m = len(self._order)
        side = max(5.0, 0.44 * m + 2.5 if m <= 9 else 0.34 * m + 2.9)
        return (side, side)

    def _draw(self, fig):
        from matplotlib.colors import to_hex

        t = theme.tokens()
        order = self._order
        m = len(order)
        cor = self._cor[np.ix_(order, order)]
        vmax = max(float(np.abs(cor - np.eye(m)).max()), 1e-3)
        disp = cor.copy()
        np.fill_diagonal(disp, np.nan)
        cmap = theme.div_cmap().copy()
        cmap.set_bad(t["neutral_soft"])
        ax = fig.subplots()
        im = ax.imshow(
            disp, cmap=cmap, vmin=-vmax, vmax=vmax,
            interpolation="nearest", aspect="equal",
        )
        ax.set_xticks(np.arange(-0.5, m, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, m, 1), minor=True)
        ax.grid(which="minor", color=t["surface"], linewidth=1.6)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if m <= 10:
            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue
                    value = float(cor[i, j])
                    color = to_hex(cmap((value + vmax) / (2 * vmax)))
                    ax.text(
                        j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=9.2 if m <= 8 else 6.4,
                        color=theme.readable_ink(color),
                    )
        tick = [str(self._topics[i]) for i in order]
        font = 8.3 if m <= 8 else 7.2
        ax.set_xticks(range(m))
        ax.set_yticks(range(m))
        ax.set_xticklabels(tick, fontsize=font, color=t["muted"])
        ax.set_yticklabels(tick, fontsize=font, color=t["muted"])
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel(theme.tr("topic", "主题"), fontsize=10.6, color=t["muted"])
        ax.set_ylabel(theme.tr("topic", "主题"), fontsize=10.6, color=t["muted"])
        cbar = fig.colorbar(
            im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.05, aspect=32,
        )
        theme.style_colorbar(cbar, theme.tr("correlation", "相关系数"))
        note = _method_label(self.method)
        if self.reference is not None:
            note += theme.tr(" · topic {t} is the reference", " · 主题{t}为参照", t=self.reference)
        theme.left_title(ax, theme.tr(self.title, "主题相关结构"), note)