"""Cross-validation diagnostics for topic and supervised paths."""

from __future__ import annotations

from . import theme
from .base import Panel

def _topic_metrics():
    return [
        ("perplexity", theme.tr("Held-out perplexity", "留出困惑度"),
         theme.tr("lower is better", "越低越好")),
        ("coherence", theme.tr("Coherence", "一致性"),
         theme.tr("higher is better", "越高越好")),
        ("exclusivity", theme.tr("Exclusivity", "排他性"),
         theme.tr("higher is better", "越高越好")),
    ]


class CrossValidationPlot(Panel):
    """Per-fold cross-validation diagnostics produced by :func:`tbci.viz.plot_cv`."""

    title = "Cross-validation"

    def __init__(self, result):
        self._result = result
        self._kind = getattr(result, "kind", "topic")

    def to_frame(self):
        return self._result.to_frame()

    def _topic_metric_values(self):
        out = []
        for key, label, hint in _topic_metrics():
            values = [
                row[key] for row in self._result.per_fold
                if isinstance(row.get(key), (int, float))
                and not isinstance(row.get(key), bool)
            ]
            if values:
                out.append((key, label, hint, values))
        return out

    def _has_covariate(self):
        return getattr(self._result, "covariate_stability", None) is not None

    def _figsize(self):
        if self._kind == "supervised":
            return (9.6, 4.35)
        count = max(1, len(self._topic_metric_values()))
        height = 4.1 + (3.0 if self._has_covariate() else 0.0)
        return (3.55 * count, height)

    def _figure(self, *, figsize=None, **kwargs):
        if self._kind != "supervised" and self._has_covariate():
            from .base import _require

            plt = _require("matplotlib.pyplot", "viz")
            theme.apply_matplotlib(plt)
            fig = plt.figure(
                figsize=figsize or self._figsize(), layout="constrained",
            )
            self._draw(fig, **kwargs)
            return fig
        return super()._figure(figsize=figsize, **kwargs)

    def _draw(self, fig, **kwargs):
        if self._kind == "supervised":
            self._draw_supervised(fig)
        elif self._has_covariate():
            top, bottom = fig.subfigures(2, 1, height_ratios=[4.0, 3.0])
            self._draw_topic(top)
            self._draw_covariate(bottom)
        else:
            self._draw_topic(fig)
        strategy = self._result.folds.strategy
        folds = len(self._result.per_fold)
        if self._kind == "supervised":
            detail = theme.tr("dots are out-of-fold predictions and folds; accent lines are fits or means", "点为折外预测与各折；强调线为拟合或均值")
        elif self._has_covariate():
            detail = theme.tr("dots are folds; bands show mean ± 1 SD; lower row checks covariate stability", "点为各折；色带为均值±1标准差；下排检查协变量稳定性")
        else:
            detail = theme.tr("dots are folds; line and band show mean ± 1 SD", "点为各折；线与色带为均值±1标准差")
        theme.figure_title(
            fig, theme.tr(self.title, "交叉验证"),
            theme.tr("{n} folds · strategy={s} · {detail}", "{n}折 · 策略={s} · {detail}",
                     n=folds, s=strategy, detail=detail),
            fontsize=10.7,
        )

    def _draw_topic(self, fig):
        import numpy as np

        metrics = self._topic_metric_values()
        if not metrics:
            ax = fig.subplots(1, 1)
            t = theme.tokens()
            ax.text(0.5, 0.5, theme.tr("No per-fold metrics to plot", "没有可绘制的逐折指标"), ha="center",
                    va="center", fontsize=10.6, color=t["muted"])
            ax.set_axis_off()
            return
        axes = fig.subplots(1, len(metrics), squeeze=False)[0]
        agg = self._result.aggregate
        t = theme.tokens()
        for ax, (key, label, hint, values) in zip(axes, metrics):
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            values = np.asarray(values, dtype=float)
            if values.size > 1:
                x = np.linspace(-0.16, 0.16, values.size)
            else:
                x = np.zeros(1)
            point_colors = [
                theme.topic_color(i, n=max(values.size, 1))
                for i in range(values.size)
            ]
            ax.scatter(
                x, values, s=48, c=point_colors, alpha=0.92, zorder=4,
                edgecolor=t["surface"], linewidth=0.9, label=theme.tr("Fold", "折"),
            )
            summary = agg.get(key)
            mean = float(summary["mean"]) if summary else float(values.mean())
            std = float(summary["std"]) if summary else float(values.std())
            ax.axhspan(
                mean - std, mean + std, color=t["accent"], alpha=0.11,
                zorder=1, lw=0,
            )
            ax.axhline(mean, color=t["accent"], lw=1.8, zorder=2)
            ax.text(
                0.43, mean, theme.tr("mean {v:.4g}", "均值 {v:.4g}", v=mean), transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=9.2, color=t["accent"],
                zorder=5,
            )
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([])
            ax.set_title(
                f"{label} · {hint}", loc="center", fontsize=10.6,
                color=t["ink_soft"], pad=8,
            )
            ax.set_ylabel(label, fontsize=10.6, color=t["muted"])
            ax.margins(y=0.2)

    def _draw_covariate(self, fig):
        import numpy as np

        t = theme.tokens()
        stability = self._result.covariate_stability
        if stability.get("effects_near_zero"):
            ax = fig.subplots(1, 1)
            ax.text(
                0.5, 0.5,
                theme.tr("Covariate-effect stability is undefined\nlearned effects are near zero", "协变量效应稳定性无定义\n学习到的效应接近零"),
                ha="center", va="center", fontsize=10.6, color=t["accent"],
            )
            ax.set_axis_off()
            return
        per_feature = stability["per_feature"]
        names = list(per_feature.keys())
        sign = [per_feature[name]["sign_agreement"] for name in names]
        corr = [per_feature[name]["magnitude_correlation"] for name in names]
        axes = fig.subplots(1, 2, squeeze=False)[0]
        y = np.arange(len(names))
        for i in range(len(names)):
            if i % 2 == 0:
                axes[0].axhspan(i - 0.4, i + 0.4, color=t["surface_alt"], zorder=0, lw=0)
                axes[1].axhspan(i - 0.4, i + 0.4, color=t["surface_alt"], zorder=0, lw=0)

        ax = axes[0]
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        sign_values = np.nan_to_num(np.asarray(sign, dtype=float), nan=0.0)
        ax.barh(y, sign_values, height=0.58, color=t["primary"], alpha=0.9, zorder=2)
        ax.axvline(0.5, color=t["zero"], ls=(0, (3, 3)), lw=1.0, zorder=1)
        ax.text(0.5, -0.72, theme.tr("chance 0.5", "随机水平0.5"), ha="center", va="bottom",
                fontsize=9.2, color=t["muted"])
        for yi, value in zip(y, sign):
            label = "n/a" if not np.isfinite(value) else f"{value:.2f}"
            ax.text(
                (sign_values[yi] if np.isfinite(value) else 0.0) + 0.025,
                yi, label, va="center", ha="left", fontsize=9.2, color=t["muted"],
            )
        ax.set_xlim(0, 1.16)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9.8, color=t["ink_soft"])
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xlabel(theme.tr("Sign agreement", "符号一致率"), fontsize=9.8, color=t["muted"])
        ax.set_title(theme.tr("Covariate-effect sign agreement", "协变量效应符号一致率"), loc="center", fontsize=10.6,
                     color=t["ink_soft"], pad=8)

        ax = axes[1]
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        corr_values = np.nan_to_num(np.asarray(corr, dtype=float), nan=0.0)
        colors = [
            t["primary"] if value >= 0 else t["accent"] for value in corr_values
        ]
        ax.barh(y, corr_values, height=0.58, color=colors, alpha=0.9, zorder=2)
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        for yi, value in zip(y, corr):
            if not np.isfinite(value):
                ax.text(0.025, yi, theme.tr("n/a · no variance", "不适用 · 方差为零"), va="center", ha="left",
                        fontsize=9.2, color=t["muted"])
            else:
                offset = 0.04 if value >= 0 else -0.04
                ax.text(
                    value + offset, yi, f"{value:.2f}", va="center",
                    ha="left" if value >= 0 else "right",
                    fontsize=9.2, color=t["muted"],
                )
        ax.set_xlim(-1.12, 1.12)
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(theme.tr("Magnitude correlation · Pearson r", "幅度相关 · Pearson r"), fontsize=9.8, color=t["muted"])
        ax.set_title(theme.tr("Covariate-effect magnitude correlation", "协变量效应幅度相关"), loc="center",
                     fontsize=10.6, color=t["ink_soft"], pad=8)
        sub = (
            theme.tr("Covariate-effect stability, not predictive coverage · ", "协变量效应稳定性，非预测覆盖 · ") +
            f"{stability['n_pairs']} fold pairs · feature macro sign "
            f"{stability['sign_agreement']:.2f} and magnitude "
            f"{stability['magnitude_correlation']:.2f}"
        )
        fig.supxlabel(sub, fontsize=9.8, color=t["muted"])

    def _draw_supervised(self, fig):
        import numpy as np

        t = theme.tokens()
        axes = fig.subplots(1, 2, squeeze=False)[0]
        ax = axes[0]
        theme.style_axes(ax, grid="both", spines=("top", "right"))
        table = self._result.calibration_table
        if table is not None and len(table):
            pred = np.asarray(table["mean_pred"], dtype=float)
            obs = np.asarray(table["mean_obs"], dtype=float)
            n = np.asarray(table["n"], dtype=float)
            sizes = 34 + 235 * (n / n.max()) if n.max() > 0 else 65
            lo = float(min(pred.min(), obs.min()))
            hi = float(max(pred.max(), obs.max()))
            pad = 0.06 * (hi - lo + 1e-9)
            ax.plot(
                [lo - pad, hi + pad], [lo - pad, hi + pad], ls=(0, (3, 3)),
                color=t["zero"], lw=1.1, label=theme.tr("Perfect · y = x", "理想线 · y = x"), zorder=1,
            )
            ax.scatter(
                pred, obs, s=sizes, color=t["primary"], alpha=0.86, zorder=3,
                edgecolor=t["surface"], linewidth=0.9, label=theme.tr("Bin · size = n", "分箱 · 大小为n"),
            )
            summary = self._result.aggregate
            slope = summary.get("calibration_slope")
            intercept = summary.get("calibration_intercept")
            if slope is not None and np.isfinite(slope):
                xs = np.array([lo - pad, hi + pad])
                ax.plot(
                    xs, intercept + slope * xs, color=t["accent"], lw=1.9, zorder=2,
                    label=theme.tr("Fit · slope {s:.2f}", "拟合 · 斜率{s:.2f}", s=slope),
                )
                ax.text(
                    0.035, 0.955,
                    theme.tr("slope {s:.2f} · intercept {b:.2f}", "斜率{s:.2f} · 截距{b:.2f}", s=slope, b=intercept),
                    transform=ax.transAxes, ha="left", va="top", fontsize=9.8,
                    color=t["ink_soft"], zorder=5,
                    bbox=dict(
                        boxstyle="round,pad=0.32", facecolor=t["surface"],
                        edgecolor=t["border"], linewidth=0.7, alpha=0.95,
                    ),
                )
            ax.set_xlabel(theme.tr("Predicted · out-of-fold", "预测值 · 折外"), fontsize=9.8, color=t["muted"])
            ax.set_ylabel(theme.tr("Observed", "观测值"), fontsize=9.8, color=t["muted"])
            ax.set_title(theme.tr("Out-of-fold calibration", "折外校准"), loc="center", fontsize=10.6,
                         color=t["ink_soft"], pad=8)
            theme.auto_legend(
                ax, frameon=True, facecolor=t["surface"],
                edgecolor=t["border"], framealpha=0.94, fontsize=9.2,
                borderpad=0.55, handlelength=1.0,
            )
            ax.set_aspect("equal", adjustable="box")
        else:
            ax.text(
                0.5, 0.5, theme.tr("No calibration table\nconstant or too few predictions", "无校准表\n预测恒定或数量过少"),
                ha="center", va="center", fontsize=9.8, color=t["muted"],
            )
            ax.set_axis_off()
        self._draw_fold_spread(axes[1])

    def _draw_fold_spread(self, ax):
        import numpy as np

        t = theme.tokens()
        theme.style_axes(ax, grid="y", spines=("top", "right"))
        specs = [
            ("rmse", "RMSE", theme.topic_color(0, n=2)),
            ("r2", "R²", theme.topic_color(1, n=2)),
        ]
        available = []
        for key, label, color in specs:
            values = [
                row[key] for row in self._result.per_fold
                if isinstance(row.get(key), float) and np.isfinite(row[key])
            ]
            if values:
                available.append((label, color, np.asarray(values, dtype=float)))
        if not available:
            ax.text(0.5, 0.5, theme.tr("No per-fold error metrics", "没有逐折误差指标"), ha="center",
                    va="center", fontsize=9.8, color=t["muted"])
            ax.set_axis_off()
            return
        for index, (label, color, values) in enumerate(available):
            if values.size > 1:
                x = index + np.linspace(-0.13, 0.13, values.size)
            else:
                x = np.array([float(index)])
            ax.scatter(
                x, values, s=46, color=color, alpha=0.9, zorder=3,
                edgecolor=t["surface"], linewidth=0.9,
            )
            mean = float(values.mean())
            ax.hlines(mean, index - 0.25, index + 0.25, color=t["accent"],
                      lw=1.8, zorder=2)
            ax.annotate(
                f"{mean:.3g}", (index, mean), textcoords="offset points",
                xytext=(0, 8), fontsize=9.2, ha="center", va="bottom",
                color=t["accent"],
            )
        ax.set_xticks(range(len(available)))
        ax.set_xticklabels([label for label, _, _ in available], fontsize=10.6, color=t["ink_soft"])
        ax.set_xlim(-0.55, len(available) - 0.45)
        ax.set_ylabel(theme.tr("Per-fold value", "逐折取值"), fontsize=9.8, color=t["muted"])
        ax.set_title(theme.tr("Per-fold error spread", "逐折误差分布"), loc="center", fontsize=10.6,
                     color=t["ink_soft"], pad=8)
        ax.margins(y=0.2)