"""Model-specific views for dynamic, covariate, content and supervised models.

Each panel reads the fitted object through its public attributes and refuses
cleanly when the requested output was not estimated for that fit.
"""

from __future__ import annotations

import math

import numpy as np

from . import theme
from . import adapters
from .base import Panel


def _names(model, attr, length, prefix):
    names = getattr(model, attr, None)
    if names is not None and len(names) == length:
        return [str(x) for x in names]
    return [f"{prefix}_{i}" for i in range(length)]


def _topic_names(model, length=None):
    k = int(getattr(model, "num_topics", 0) or (length or 0))
    names = getattr(model, "topic_names", None)
    out = []
    for i in range(k):
        if names is not None and i < len(names) and not theme.is_default_topic_label(i, names[i]):
            out.append(str(names[i]))
        else:
            out.append(theme.tr("topic {t}", "主题{t}", t=i))
    return out


class DynamicTermEvolution(Panel):
    """Per-term probability trajectories for one topic in DTM or DETM."""

    title = "Term evolution"

    def __init__(self, model, *, topic=0, n=6):
        self.model = model
        self.topic = int(topic)
        self.n = int(n)
        vocab = adapters.vocabulary(model)
        series = {}
        beta = None
        twot = getattr(model, "topic_word_over_time", None)
        if twot is not None:
            beta = np.asarray(twot, dtype=np.float64)
        elif hasattr(model, "beta_over_time"):
            beta = np.asarray(model.beta_over_time, dtype=np.float64)
        if beta is not None:
            if beta.ndim != 3:
                raise RuntimeError("time-varying topic_word must be time by topics by vocabulary")
            num_topics = int(getattr(model, "num_topics", beta.shape[1]))
            if beta.shape[0] == num_topics and beta.shape[1] != num_topics:
                beta = beta.transpose(1, 0, 2)
            if beta.shape[1] != num_topics:
                raise RuntimeError("time-varying topic_word has no topic axis matching model.num_topics")
            self._times = np.arange(beta.shape[0])
            first = np.argsort(-beta[0, self.topic])[: self.n]
            last = np.argsort(-beta[-1, self.topic])[: self.n]
            picked = list(dict.fromkeys(list(first) + list(last)))
            for j in picked:
                series[vocab[j]] = beta[:, self.topic, j]
        else:
            self._times = np.arange(int(getattr(model, "num_times", 1) or 1))
            n_times = max(len(self._times), 1)
            first = model.top_words(self.topic, 0, self.n, weights=True)
            last = model.top_words(self.topic, n_times - 1, self.n, weights=True)
            words = list(dict.fromkeys([w for w, _ in first] + [w for w, _ in last]))
            for word in words:
                series[word] = np.asarray(model.word_evolution(self.topic, word), dtype=np.float64)
        self._series = series

    def to_frame(self):
        import pandas as pd

        rows = []
        for term, values in self._series.items():
            for t, value in zip(self._times[: len(values)], values):
                rows.append({"term": term, "time": int(t), "prob": float(value)})
        return pd.DataFrame(rows)

    def _figsize(self):
        return (8.4, 4.8)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="y")
        colors = theme.topic_colors(max(len(self._series), 1))
        for i, (term, values) in enumerate(self._series.items()):
            ax.plot(self._times[: len(values)], values, marker="o", markersize=4.2,
                    linewidth=1.7, color=colors[i % len(colors)], label=term, zorder=3)
        ax.set_xlabel(theme.tr("Time slice", "时间切片"))
        ax.set_ylabel(theme.tr("P(w | topic, time)", "P(词 | 主题, 时间)"))
        theme.auto_legend(ax, frameon=False, ncol=2)
        label = _topic_names(self.model)[self.topic]
        theme.left_title(
            ax,
            theme.tr("Term evolution · {label}", "主题词随时间演化 · {label}", label=label),
            theme.tr("{model} · probability trajectories of leading terms",
                     "{model} · 代表词概率轨迹", model=type(self.model).__name__),
        )


class TopicTimeDensity(Panel):
    """Beta time-density curves for TopicsOverTime."""

    title = "Topic time density"

    def __init__(self, model, *, topics=None, points=160):
        self.model = model
        params = np.asarray(model.topic_time, dtype=np.float64)
        if params.ndim != 2 or params.shape[1] != 2:
            raise RuntimeError("topic_time must have shape num_topics by 2")
        k = params.shape[0]
        if topics is None:
            self._topic_ids = list(range(k))
        else:
            self._topic_ids = [int(t) for t in topics]
            if not self._topic_ids:
                raise ValueError("topics must select at least one topic")
            for t in self._topic_ids:
                if t < 0 or t >= k:
                    raise IndexError(f"topic index {t} is outside range {k}")
        self._params = params[self._topic_ids]
        self._grid = np.linspace(1e-4, 1.0 - 1e-4, int(points))
        self._range = tuple(float(x) for x in getattr(model, "time_range", (0.0, 1.0)))

    def _densities(self):
        out = []
        for a, b in self._params:
            log_norm = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
            log_pdf = (a - 1.0) * np.log(self._grid) + (b - 1.0) * np.log(1.0 - self._grid) - log_norm
            out.append(np.exp(log_pdf))
        return np.asarray(out)

    def to_frame(self):
        import pandas as pd

        dens = self._densities()
        lo, hi = self._range
        times = lo + self._grid * (hi - lo)
        rows = []
        for i, topic_id in enumerate(self._topic_ids):
            for x, value in zip(times, dens[i]):
                rows.append({"topic": topic_id, "time_norm": None, "time": float(x), "density": float(value)})
        frame = pd.DataFrame(rows)
        frame["time_norm"] = np.tile(self._grid, dens.shape[0])
        return frame

    def _figsize(self):
        return (8.6, 3.6)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        dens = self._densities()
        k = dens.shape[0]
        axes = fig.subplots(1, k, squeeze=False)[0]
        lo, hi = self._range
        times = lo + self._grid * (hi - lo)
        total_topics = int(np.asarray(self.model.topic_time).shape[0])
        all_labels = _topic_names(self.model, total_topics)
        for i, ax in enumerate(axes):
            theme.style_axes(ax, grid="y")
            color = theme.topic_color(self._topic_ids[i], n=max(total_topics, 1))
            ax.fill_between(times, 0, dens[i], color=color, alpha=0.18, zorder=2)
            ax.plot(times, dens[i], color=color, linewidth=1.8, zorder=3)
            ax.set_title(all_labels[self._topic_ids[i]], fontsize=12.0, fontweight=600, color=t["ink_soft"])
            ax.set_xlabel(theme.tr("Time", "时间"))
            if i == 0:
                ax.set_ylabel(theme.tr("Density", "密度"))
        theme.figure_title(
            fig,
            theme.tr("Topic time density", "主题时间密度"),
            fontsize=16.0,
        )


class EffectHeatmap(Panel):
    """Heatmap of a topic-by-feature coefficient matrix."""

    title = "Model effects"

    def __init__(self, matrix, *, row_labels, col_labels, title_en, title_zh,
                 subtitle_en="", subtitle_zh="", fmt="{:.2f}"):
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise RuntimeError("effect matrix must be two dimensional")
        self._matrix = arr
        self._rows = [str(x) for x in row_labels]
        self._cols = [str(x) for x in col_labels]
        self._title = (title_en, title_zh)
        self._subtitle = (subtitle_en, subtitle_zh)
        self._fmt = fmt

    def to_frame(self):
        import pandas as pd

        rows = []
        for i, r in enumerate(self._rows):
            for j, c in enumerate(self._cols):
                rows.append({"row": r, "column": c, "value": float(self._matrix[i, j])})
        return pd.DataFrame(rows)

    def _figsize(self):
        cols = max(len(self._cols), 1)
        rows = max(len(self._rows), 1)
        return (max(6.4, 1.05 * cols + 2.6), max(3.8, 0.48 * rows + 2.2))

    def _draw(self, fig, **kwargs):
        import matplotlib.pyplot as plt
        from matplotlib import colors as mcolors

        t = theme.tokens()
        ax = fig.add_subplot(111)
        arr = self._matrix
        vmax = float(np.nanmax(np.abs(arr))) if arr.size else 1.0
        vmax = max(vmax, 1e-9)
        im = ax.imshow(arr, aspect="auto", cmap=theme.div_cmap(), vmin=-vmax, vmax=vmax)
        ax.set_xticks(np.arange(len(self._cols)))
        ax.set_xticklabels(self._cols, rotation=32 if max(map(len, self._cols)) > 8 else 0,
                           ha="right" if max(map(len, self._cols)) > 8 else "center")
        ax.set_yticks(np.arange(len(self._rows)))
        ax.set_yticklabels(self._rows)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        if arr.size <= 140:
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    value = float(arr[i, j])
                    rgba = theme.div_cmap()((value + vmax) / (2 * vmax))
                    ax.text(j, i, self._fmt.format(value), ha="center", va="center",
                            fontsize=9.2, color=theme.readable_ink(mcolors.to_hex(rgba)))
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        theme.style_colorbar(cbar, theme.tr("Coefficient", "系数"))
        theme.left_title(ax, theme.tr(self._title[0], self._title[1]),
                         theme.tr(self._subtitle[0], self._subtitle[1]))


class CoefficientBar(Panel):
    """Bar chart of one coefficient per topic with optional standard errors."""

    title = "Topic coefficients"

    def __init__(self, values, *, se=None, labels=None, title_en="Topic coefficients",
                 title_zh="主题系数", subtitle_en="", subtitle_zh=""):
        self._values = np.asarray(values, dtype=np.float64)
        self._se = None if se is None else np.asarray(se, dtype=np.float64)
        self._labels = list(labels) if labels is not None else [
            f"topic_{i}" for i in range(len(self._values))
        ]
        self._title = (title_en, title_zh)
        self._subtitle = (subtitle_en, subtitle_zh)

    def to_frame(self):
        import pandas as pd

        data = {"topic": np.arange(len(self._values)),
                "topic_name": self._labels, "coefficient": self._values}
        if self._se is not None:
            data["std_error"] = self._se
        return pd.DataFrame(data)

    def _figsize(self):
        return (6.8, 4.2)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="y")
        x = np.arange(len(self._values))
        colors = [theme.topic_color(i, n=len(x)) for i in x]
        ax.bar(x, self._values, color=colors, width=0.62, zorder=3)
        ax.axhline(0.0, color=t["border"], linewidth=1.0, zorder=2)
        if self._se is not None and len(self._se) == len(x):
            ax.errorbar(x, self._values, yerr=1.96 * self._se, fmt="none",
                        ecolor=t["ink_soft"], capsize=4, elinewidth=1.2, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in x])
        ax.set_xlabel(theme.tr("Topic", "主题"))
        ax.set_ylabel(theme.tr("Coefficient", "系数"))
        theme.left_title(ax, theme.tr(self._title[0], self._title[1]),
                         theme.tr(self._subtitle[0], self._subtitle[1]))


class ContentVariation(Panel):
    """Leading words of one topic across content-covariate groups."""

    title = "Content variation"

    def __init__(self, model, *, topic=0, n=8):
        self.model = model
        self.topic = int(topic)
        self.n = int(n)
        raw = None
        try:
            by_group = model.topic_word_by_group
        except Exception:
            by_group = None
        if by_group is not None:
            candidate = np.asarray(by_group, dtype=np.float64)
            if candidate.ndim == 3:
                raw = candidate
        if raw is None:
            raw = adapters.topic_word(model)
        if raw.ndim == 2:
            raise RuntimeError(
                "model does not expose a topic by group by word array, so content "
                "variation is unavailable for this fit"
            )
        if raw.ndim != 3:
            raise RuntimeError("topic_word must be topic by group by word")
        if self.topic < 0 or self.topic >= raw.shape[0]:
            raise IndexError(
                "topic index %d is outside range %d" % (self.topic, raw.shape[0])
            )
        self._beta = raw
        groups = None
        try:
            groups = model.groups
        except Exception:
            groups = None
        if groups is not None and len(groups) == raw.shape[1]:
            self._groups = [str(x) for x in groups]
        else:
            self._groups = [f"group_{i}" for i in range(raw.shape[1])]
        vocab = adapters.vocabulary(model)
        sub = raw[self.topic]
        spread = sub.max(axis=0) - sub.min(axis=0)
        picked = np.argsort(-spread)[: min(self.n, len(vocab))]
        self._words = [vocab[j] for j in picked]
        self._values = sub[:, picked].T

    def to_frame(self):
        import pandas as pd

        rows = []
        for i, word in enumerate(self._words):
            for j, group in enumerate(self._groups):
                rows.append({"term": word, "group": group, "prob": float(self._values[i, j])})
        return pd.DataFrame(rows)

    def _figsize(self):
        return (max(6.0, 1.2 * len(self._groups) + 3.0), max(4.2, 0.42 * len(self._words) + 2.0))

    def _draw(self, fig, **kwargs):
        import matplotlib.pyplot as plt
        from matplotlib import colors as mcolors

        t = theme.tokens()
        ax = fig.add_subplot(111)
        arr = self._values
        vmin, vmax = float(arr.min()), float(arr.max())
        im = ax.imshow(arr, aspect="auto", cmap=theme.seq_cmap(), vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(self._groups)))
        ax.set_xticklabels(self._groups)
        ax.set_yticks(np.arange(len(self._words)))
        ax.set_yticklabels(self._words)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                value = float(arr[i, j])
                frac = (value - vmin) / max(vmax - vmin, 1e-12)
                rgba = theme.seq_cmap()(frac)
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=9.2,
                        color=theme.readable_ink(mcolors.to_hex(rgba)))
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        theme.style_colorbar(cbar, theme.tr("P(w | topic, group)", "P(词 | 主题, 分组)"))
        label = _topic_names(self.model)[self.topic]
        theme.left_title(
            ax,
            theme.tr("Content variation · {label}", "内容协变量词分布 · {label}", label=label),
            theme.tr("Terms with the largest spread across content groups",
                     "按跨内容分组差异最大的词项展示"),
        )


class SentimentWording(Panel):
    """Wording shift of one topic between low and high sentiment documents."""

    title = "Sentiment wording"

    def __init__(self, model, *, topic=0, n=8):
        self.model = model
        self.topic = int(topic)
        self.n = int(n)
        sentiment = np.asarray(model.sentiment, dtype=np.float64)
        scores = sentiment.mean(axis=1) if sentiment.ndim == 2 else np.ravel(sentiment)
        lo = float(np.quantile(scores, 0.10))
        hi = float(np.quantile(scores, 0.90))
        self._lo, self._hi = lo, hi
        beta_lo = np.asarray(model.topic_word_at(lo), dtype=np.float64)
        beta_hi = np.asarray(model.topic_word_at(hi), dtype=np.float64)
        vocab = adapters.vocabulary(model)
        diff = np.abs(np.log(np.clip(beta_hi[self.topic], 1e-12, None))
                      - np.log(np.clip(beta_lo[self.topic], 1e-12, None)))
        picked = np.argsort(-diff)[: self.n]
        self._words = [vocab[j] for j in picked]
        self._values = np.vstack([beta_lo[self.topic, picked], beta_hi[self.topic, picked]])

    def to_frame(self):
        import pandas as pd

        rows = []
        for level, row in zip(["low", "high"], self._values):
            for word, value in zip(self._words, row):
                rows.append({"sentiment_level": level, "term": word, "prob": float(value)})
        return pd.DataFrame(rows)

    def _figsize(self):
        return (max(6.4, 0.78 * self.n + 2.6), 3.8)

    def _draw(self, fig, **kwargs):
        import matplotlib.pyplot as plt
        from matplotlib import colors as mcolors

        t = theme.tokens()
        ax = fig.add_subplot(111)
        arr = self._values
        vmin, vmax = float(arr.min()), float(arr.max())
        im = ax.imshow(arr, aspect="auto", cmap=theme.seq_cmap(), vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(self._words)))
        ax.set_xticklabels(self._words, rotation=30, ha="right")
        ax.set_yticks([0, 1])
        ax.set_yticklabels([theme.tr("Low sentiment", "低情感"), theme.tr("High sentiment", "高情感")])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                value = float(arr[i, j])
                frac = (value - vmin) / max(vmax - vmin, 1e-12)
                rgba = theme.seq_cmap()(frac)
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=9.2,
                        color=theme.readable_ink(mcolors.to_hex(rgba)))
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        theme.style_colorbar(cbar, theme.tr("P(w | topic, sentiment)", "P(词 | 主题, 情感)"))
        label = _topic_names(self.model)[self.topic]
        theme.left_title(
            ax,
            theme.tr("Sentiment wording · {label}", "情感措辞差异 · {label}", label=label),
            theme.tr("Low vs high sentiment deciles", "低情感与高情感十分位对比"),
        )


class GDMRResponse(Panel):
    """Fitted GDMR topic-prevalence response curves over continuous metadata."""

    title = "GDMR response"

    def __init__(self, model, *, covariate=None, points=40):
        self.model = model
        model_range = list(getattr(model, "metadata_range", []) or [])
        if not model_range:
            raise RuntimeError("GDMR model does not expose metadata_range")
        dim = 0 if covariate is None else int(covariate)
        if dim < 0 or dim >= len(model_range):
            raise IndexError(
                "metadata dimension %d is outside range %d" % (dim, len(model_range))
            )
        self._dim = dim
        self._range = tuple(float(x) for x in model_range[dim])
        self._grid = np.linspace(self._range[0], self._range[1], int(points))
        if len(model_range) == 1:
            tdf = np.asarray(model.tdf_linspace(self._range[0], self._range[1], int(points)),
                             dtype=np.float64)
        else:
            mids = [float(lo + hi) / 2.0 for lo, hi in model_range]
            pts = np.tile(np.asarray(mids, dtype=np.float64), (len(self._grid), 1))
            pts[:, dim] = self._grid
            tdf = np.asarray(model.tdf(pts), dtype=np.float64)
        self._tdf = tdf
        names = getattr(model, "metadata_names", None)
        self._meta = str(names[dim]) if names is not None and len(names) > dim else f"metadata_{dim}"

    def to_frame(self):
        import pandas as pd

        rows = []
        for p, value in enumerate(self._grid):
            for k in range(self._tdf.shape[1]):
                rows.append({self._meta: float(value), "topic": k, "prevalence": float(self._tdf[p, k])})
        return pd.DataFrame(rows)

    def _figsize(self):
        return (7.2, 4.5)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="y")
        k = self._tdf.shape[1]
        for j in range(k):
            ax.plot(self._grid, self._tdf[:, j], linewidth=1.8,
                    color=theme.topic_color(j, n=k), label=str(j), zorder=3)
        ax.set_xlabel(self._meta)
        ax.set_ylabel(theme.tr("Topic prevalence", "主题流行率"))
        theme.auto_legend(ax, title=theme.tr("Topic", "主题"), ncol=min(k, 4))
        theme.left_title(
            ax,
            theme.tr("GDMR response curves", "GDMR连续元数据响应曲线"),
            theme.tr("Other metadata dimensions held at their midpoint",
                     "其余元数据维度固定在中点"),
        )


class DynamicPrevalence(Panel):
    """KeyATM dynamic time-segment topic prevalence trajectories."""

    title = "Dynamic prevalence"

    def __init__(self, model):
        tp = np.asarray(model.time_prevalence, dtype=np.float64)
        if tp.ndim != 2 or tp.size == 0:
            raise RuntimeError("KeyATM was not fitted with timestamps")
        self.model = model
        self._tp = tp
        labels = getattr(model, "time_labels", None)
        self._labels = [str(x) for x in labels] if labels is not None and len(labels) == tp.shape[0] else [
            str(i) for i in range(tp.shape[0])
        ]

    def to_frame(self):
        import pandas as pd

        rows = []
        for t, label in enumerate(self._labels):
            for k in range(self._tp.shape[1]):
                rows.append({"time": label, "topic": k, "prevalence": float(self._tp[t, k])})
        return pd.DataFrame(rows)

    def _figsize(self):
        return (7.4, 4.4)

    def _draw(self, fig, **kwargs):
        t = theme.tokens()
        ax = fig.add_subplot(111)
        theme.style_axes(ax, grid="y")
        x = np.arange(len(self._labels))
        k = self._tp.shape[1]
        for j in range(k):
            ax.plot(x, self._tp[:, j], marker="o", markersize=4, linewidth=1.7,
                    color=theme.topic_color(j, n=k), label=str(j), zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(self._labels, rotation=30 if len(self._labels) > 5 else 0)
        ax.set_xlabel(theme.tr("Time segment", "时间片段"))
        ax.set_ylabel(theme.tr("Topic prevalence", "主题流行率"))
        theme.auto_legend(ax, title=theme.tr("Topic", "主题"), ncol=min(k, 4))
        theme.left_title(
            ax,
            theme.tr("KeyATM dynamic prevalence", "KeyATM动态主题流行率"),
            theme.tr("Learned per-segment Dirichlet prior means", "各时间片段学习到的Dirichlet先验均值"),
        )


def dynamic_term_evolution(model, *, topic=0, n=6, **kwargs) -> DynamicTermEvolution:
    return DynamicTermEvolution(model, topic=topic, n=n, **kwargs)


def topic_time_density(model, *, topics=None, points=160, **kwargs) -> TopicTimeDensity:
    return TopicTimeDensity(model, topics=topics, points=points, **kwargs)


def effect_heatmap(model, *, kind="prevalence", **kwargs) -> Panel:
    """Dispatch one model-specific coefficient view from the fitted object."""
    name = type(model).__name__
    topics = _topic_names(model)
    if name in ("STM", "STS"):
        if name == "STS" and kind == "sentiment":
            mat = np.asarray(model.sentiment_effects, dtype=np.float64).T
            feats = _names(model, "feature_names", mat.shape[1], "feature")
            return EffectHeatmap(
                mat, row_labels=topics, col_labels=feats,
                title_en="Sentiment effects", title_zh="情感效应",
                subtitle_en="Regression coefficients on topic sentiment",
                subtitle_zh="协变量对主题情感维度的回归系数",
                **kwargs,
            )
        mat = np.asarray(model.prevalence_effects, dtype=np.float64).T
        feats = _names(model, "feature_names", mat.shape[1], "feature")
        cols = topics[: mat.shape[0]]
        return EffectHeatmap(
            mat, row_labels=cols, col_labels=feats,
            title_en="Prevalence effects", title_zh="流行率效应",
            subtitle_en="Covariate coefficients on topic prevalence",
            subtitle_zh="协变量对主题流行率的回归系数",
            **kwargs,
        )
    if name in ("DMR", "GDMR"):
        mat = np.asarray(model.feature_effects, dtype=np.float64)
        feats = _names(model, "feature_names", mat.shape[1], "feature")
        return EffectHeatmap(
            mat, row_labels=topics, col_labels=feats,
            title_en="Covariate effects", title_zh="协变量效应",
            subtitle_en="Learned topic prevalence coefficients",
            subtitle_zh="学习到的主题流行率系数",
            **kwargs,
        )
    if name == "KeyATM":
        mat = np.asarray(model.feature_effects, dtype=np.float64)
        feats = _names(model, "feature_names", mat.shape[1], "feature")
        if len(feats) != mat.shape[1]:
            feats = ["intercept"] + [f"x{i}" for i in range(1, mat.shape[1])]
        return EffectHeatmap(
            mat, row_labels=topics, col_labels=feats,
            title_en="KeyATM covariate effects", title_zh="KeyATM协变量效应",
            subtitle_en="Log-alpha regression coefficients",
            subtitle_zh="对数主题先验回归系数",
            **kwargs,
        )
    if name == "Scholar":
        mat = np.asarray(model.covariate_effects, dtype=np.float64).T
        feats = _names(model, "covariate_names", mat.shape[1], "covariate")
        return EffectHeatmap(
            mat, row_labels=topics[: mat.shape[0]], col_labels=feats,
            title_en="Scholar covariate effects", title_zh="Scholar协变量效应",
            subtitle_en="Covariate-by-topic prevalence effects",
            subtitle_zh="协变量对主题流行率的影响",
            **kwargs,
        )
    if name == "SupervisedLDA":
        values = np.asarray(model.coefficients, dtype=np.float64)
        se = getattr(model, "coefficient_se", None)
        return CoefficientBar(
            values, se=se, labels=topics,
            title_en="Topic-outcome coefficients", title_zh="主题结局回归系数",
            subtitle_en="SupervisedLDA coefficients with 95% intervals",
            subtitle_zh="SupervisedLDA主题系数与95%区间",
            **kwargs,
        )
    raise RuntimeError(f"{name} has no registered model-specific effect view")


def content_variation(model, *, topic=0, n=8, **kwargs) -> ContentVariation:
    return ContentVariation(model, topic=topic, n=n, **kwargs)


def sentiment_wording(model, *, topic=0, n=8, **kwargs) -> SentimentWording:
    return SentimentWording(model, topic=topic, n=n, **kwargs)


def gdmr_response(model, *, covariate=None, points=40, **kwargs) -> GDMRResponse:
    return GDMRResponse(model, covariate=covariate, points=points, **kwargs)


def dynamic_prevalence(model, **kwargs) -> DynamicPrevalence:
    return DynamicPrevalence(model, **kwargs)


__all__ = [
    "DynamicTermEvolution", "TopicTimeDensity", "EffectHeatmap", "CoefficientBar",
    "ContentVariation", "SentimentWording", "GDMRResponse", "DynamicPrevalence",
    "dynamic_term_evolution", "topic_time_density", "effect_heatmap",
    "content_variation", "sentiment_wording", "gdmr_response", "dynamic_prevalence",
]