"""Covariate effect forest plot for prevalence models."""

from __future__ import annotations

from . import theme
from .base import Panel
from .capability import capabilities

_POSTERIOR_LABEL = {
    "posterior": "模型后验 · 合成法",
    "logistic_normal": "逻辑正态后验 · 合成法",
    "dirichlet": "Dirichlet条件分布 · 文档内 · 合成法",
    "none": "自助法 · 重拟合区间",
}


def _posterior_label(kind, lang):
    if lang == "zh":
        return _POSTERIOR_LABEL.get(kind, kind)
    return {
        "posterior": "model posterior · method of composition",
        "logistic_normal": "logistic-normal posterior · method of composition",
        "dirichlet": "Dirichlet-conditional · within-document · method of composition",
        "none": "bootstrap · refit intervals",
    }.get(kind, kind)


def _short(text, limit=44):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


class EffectPlot(Panel):
    """One covariate's effect on each topic's prevalence, with honest intervals."""

    title = "Covariate effect on topic prevalence"

    def __init__(self, model, corpus=None, *, formula=None, data=None, X=None,
                 feature=None, feature_names=None, method="composition",
                 nsims=50, n_boot=200, ci=0.95, seed=0):
        from ..shared.effects import estimate_effect, standard_errors
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        self.ci_level = ci
        self.note = ""

        no_posterior = method == "composition" and self.cap.theta_posterior == "none"
        if no_posterior:
            effects = estimate_effect(
                model.doc_topic, X=X, formula=formula, data=data,
                feature_names=feature_names, ci=ci,
            )
            self.has_ci = False
            self.uncertainty = "none"
            self.note = (
                f"{self.cap.name} exposes no theta posterior; showing point estimates. "
                "Pass method='bootstrap' for intervals."
            )
        else:
            effects = standard_errors(
                model, corpus, of="effect", method=method, formula=formula,
                data=data, X=X, feature_names=feature_names, nsims=nsims,
                n_boot=n_boot, ci=ci, seed=seed,
            )
            self.has_ci = True
            self.uncertainty = (
                "bootstrap" if method == "bootstrap" else self.cap.theta_posterior
            )

        self._effects = {effect.topic: effect for effect in effects}
        self._fnames = effects[0].feature_names
        self._labels = topic_labels(model)
        self.feature = feature if feature is not None else self._default_feature()

    def _default_feature(self):
        for name in self._fnames:
            if name.lower() not in ("intercept", "(intercept)", "const"):
                return name
        return self._fnames[0]

    def _feature_index(self):
        try:
            return self._fnames.index(self.feature)
        except ValueError:
            raise ValueError(
                f"feature {self.feature!r} not in {self._fnames}"
            ) from None

    def to_frame(self):
        import numpy as np
        import pandas as pd

        j = self._feature_index()
        rows = []
        for topic in sorted(self._effects):
            effect = self._effects[topic]
            se = float(effect.se[j])
            row = {
                "topic": topic,
                "label": (
                    self._labels[topic] if topic < len(self._labels)
                    else f"topic_{topic}"
                ),
                "feature": self.feature,
                "coef": float(effect.coef[j]),
                "se": se,
                "reliable": not np.isnan(se),
            }
            if self.has_ci:
                row["ci_low"] = float(effect.ci_low[j])
                row["ci_high"] = float(effect.ci_high[j])
            rows.append(row)
        return pd.DataFrame(rows)

    def _figsize(self):
        return (7.1, max(3.0, 0.46 * len(self._effects) + 1.65))

    def _draw(self, fig, *, sort=True):
        import numpy as np

        t = theme.tokens()
        df = self.to_frame()
        if sort:
            df = df.sort_values("coef").reset_index(drop=True)
        k = len(df)
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        y = np.arange(k)
        for i in range(k):
            if i % 2 == 0:
                ax.axhspan(i - 0.44, i + 0.44, color=t["surface_alt"], zorder=0, lw=0)
        color = t["primary"]
        extent = [0.0]
        for i, (_, row) in enumerate(df.iterrows()):
            coef = float(row["coef"])
            extent.append(coef)
            draw_band = self.has_ci and row["reliable"]
            if draw_band:
                lo, hi = float(row["ci_low"]), float(row["ci_high"])
                extent.extend([lo, hi])
                ax.plot(
                    [lo, hi], [i, i], color=color, lw=2.3, alpha=0.82,
                    solid_capstyle="round", zorder=2,
                )
                ax.plot(
                    coef, i, "o", color=color, ms=6.4, mec=t["surface"],
                    mew=1.0, zorder=3,
                )
            else:
                ax.plot(
                    coef, i, "o", mfc=t["surface"], mec=color, mew=1.8,
                    ms=6.4, zorder=3,
                )
        xmin, xmax = float(min(extent)), float(max(extent))
        span = max(xmax - xmin, 1e-9)
        ax.set_xlim(xmin - span * 0.08, xmax + span * 0.22)
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        for i, (_, row) in enumerate(df.iterrows()):
            coef = float(row["coef"])
            anchor = coef
            if self.has_ci and row["reliable"]:
                anchor = max(abs(float(row["ci_high"])), abs(coef))
                if float(row["ci_high"]) < 0:
                    anchor = float(row["ci_high"])
                else:
                    anchor = float(row["ci_high"])
            ax.text(
                anchor + span * 0.035, i, f"{coef:+.3f}", va="center", ha="left",
                fontsize=9.8, color=t["muted"],
            )
        def _row_label(topic, label):
            tid = int(topic)
            if theme.is_default_topic_label(tid, label):
                return str(tid)
            return f"{tid} · {_short(label)}"

        ax.set_yticks(y)
        ax.set_yticklabels(
            [_row_label(row["topic"], row["label"]) for _, row in df.iterrows()],
            fontsize=10.6, color=t["ink_soft"],
        )
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_ylim(-0.6, k - 0.4)
        ax.set_xlabel(theme.tr("Effect of {f} on topic proportion", "{f}对主题占比的效应", f=self.feature))
        pct = int(round(self.ci_level * 100))
        if self.has_ci:
            unc = _posterior_label(self.uncertainty, theme.get_language())
            title = theme.tr("Effect of {f} on topic prevalence", "{f}对主题流行率的效应", f=self.feature)
            subtitle = theme.tr("{pct}% CI · {unc}", "{pct}%置信区间 · {unc}", pct=pct, unc=unc)
            if not bool(df["reliable"].all()):
                subtitle += theme.tr(
                    " · hollow markers have unreliable intervals",
                    " · 空心点表示区间不可靠",
                )
        else:
            title = theme.tr("Effect of {f} on topic prevalence", "{f}对主题流行率的效应", f=self.feature)
            subtitle = (
                theme.tr(
                    "Point estimates only · {m} exposes no theta posterior",
                    "仅点估计 · {m}不提供θ后验",
                    m=self.cap.name,
                )
                + theme.tr(
                    " · pass method='bootstrap' for intervals",
                    " · 传入method='bootstrap'可获得区间",
                )
            )
        theme.left_title(ax, title, subtitle)