"""Panel: cross-validation results for :func:`tbci.validation.cross_validate`.

The panel has two shapes selected by ``result.kind``:

- topic path: per-fold perplexity, coherence, and exclusivity, with each fold a
  point and the macro mean and standard deviation overlaid;
- supervised path: out-of-fold calibration against the 45-degree line beside the
  per-fold RMSE and R-squared spread.
"""

from __future__ import annotations

from .base import Panel

_C_POINT = "#4C72B0"
_C_MEAN = "#C44E52"
_C_REF = "0.5"

_TOPIC_METRICS = [
    ("perplexity", "held-out perplexity", "lower better"),
    ("coherence", "coherence", "higher better"),
    ("exclusivity", "exclusivity", "higher better"),
]


class CrossValidationPlot(Panel):
    """Per-fold cross-validation diagnostics, produced by :func:`tbci.viz.plot_cv`."""

    title = "Cross-validation"

    def __init__(self, result):
        self._result = result
        self._kind = getattr(result, "kind", "topic")

    def to_frame(self):
        return self._result.to_frame()

    def _topic_metric_values(self):
        out = []
        for key, label, hint in _TOPIC_METRICS:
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
            return (9.0, 4.0)
        count = max(1, len(self._topic_metric_values()))
        height = 4.0 + (3.0 if self._has_covariate() else 0.0)
        return (3.6 * count, height)

    def _figure(self, *, figsize=None, **kwargs):
        if self._kind != "supervised" and self._has_covariate():
            from .base import _require

            plt = _require("matplotlib.pyplot", "viz")
            fig = plt.figure(figsize=figsize or self._figsize(), layout="constrained")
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
        fig.suptitle(
            "%s: %d folds, strategy=%s"
            % (self.title, len(self._result.per_fold), self._result.folds.strategy),
            fontsize=9, y=1.02,
        )

    def _draw_topic(self, fig):
        import numpy as np

        metrics = self._topic_metric_values()
        if not metrics:
            ax = fig.subplots(1, 1)
            ax.text(0.5, 0.5, "no per-fold metrics to plot", ha="center", va="center")
            ax.set_axis_off()
            return
        axes = fig.subplots(1, len(metrics), squeeze=False)[0]
        agg = self._result.aggregate
        for ax, (key, label, hint, values) in zip(axes, metrics):
            values = np.asarray(values, dtype=float)
            x = np.linspace(-0.18, 0.18, values.size) if values.size > 1 else np.zeros(1)
            ax.scatter(
                x, values, s=42, color=_C_POINT, alpha=0.85, zorder=3,
                edgecolor="white", linewidth=0.6, label="fold",
            )
            summary = agg.get(key)
            mean = float(summary["mean"]) if summary else float(values.mean())
            std = float(summary["std"]) if summary else float(values.std())
            ax.axhline(mean, color=_C_MEAN, lw=1.8, zorder=2, label="mean %.4g" % mean)
            ax.axhspan(mean - std, mean + std, color=_C_MEAN, alpha=0.12, zorder=1)
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([])
            ax.set_title("%s\n%s" % (label, hint), fontsize=8)
            ax.set_ylabel(label, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7, loc="best")

    def _draw_covariate(self, fig):
        import numpy as np

        stability = self._result.covariate_stability
        if stability.get("effects_near_zero"):
            ax = fig.subplots(1, 1)
            ax.text(
                0.5, 0.5,
                "covariate-effect stability undefined:\nlearned effects are ~0",
                ha="center", va="center", fontsize=9, color=_C_MEAN,
            )
            ax.set_axis_off()
            return
        per_feature = stability["per_feature"]
        names = list(per_feature.keys())
        sign = [per_feature[name]["sign_agreement"] for name in names]
        corr = [per_feature[name]["magnitude_correlation"] for name in names]
        axes = fig.subplots(1, 2, squeeze=False)[0]
        y = np.arange(len(names))
        ax = axes[0]
        ax.barh(y, np.nan_to_num(sign, nan=0.0), color=_C_POINT, alpha=0.85,
                edgecolor="white")
        ax.axvline(0.5, color=_C_REF, ls="--", lw=1.0, label="chance (0.5)")
        ax.set_xlim(0, 1)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("sign-agreement", fontsize=8)
        ax.set_title("Covariate-effect sign-agreement", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="lower right")
        ax = axes[1]
        values = np.nan_to_num(corr, nan=0.0)
        colors = [_C_MEAN if value < 0 else "#55A868" for value in values]
        ax.barh(y, values, color=colors, alpha=0.85, edgecolor="white")
        ax.axvline(0.0, color=_C_REF, lw=1.0)
        for yi, value in zip(y, corr):
            if not np.isfinite(value):
                ax.text(0.02, yi, "n/a (no variance)", fontsize=6, va="center",
                        color=_C_REF)
        ax.set_xlim(-1, 1)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("magnitude correlation (Pearson r)", fontsize=8)
        ax.set_title("Covariate-effect magnitude correlation", fontsize=8)
        ax.tick_params(labelsize=7)
        sub = (
            "covariate-effect stability, NOT predictive coverage: %d fold pairs, "
            "feature-macro %.2f / %.2f"
            % (stability["n_pairs"], stability["sign_agreement"],
               stability["magnitude_correlation"])
        )
        fig.supxlabel(sub, fontsize=7.5)

    def _draw_supervised(self, fig):
        import numpy as np

        axes = fig.subplots(1, 2, squeeze=False)[0]
        ax = axes[0]
        table = self._result.calibration_table
        if table is not None and len(table):
            pred = np.asarray(table["mean_pred"], dtype=float)
            obs = np.asarray(table["mean_obs"], dtype=float)
            n = np.asarray(table["n"], dtype=float)
            sizes = 30 + 220 * (n / n.max()) if n.max() > 0 else 60
            lo = float(min(pred.min(), obs.min()))
            hi = float(max(pred.max(), obs.max()))
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot(
                [lo - pad, hi + pad], [lo - pad, hi + pad], ls="--",
                color=_C_REF, lw=1.2, label="perfect (y = x)", zorder=1,
            )
            ax.scatter(
                pred, obs, s=sizes, color=_C_POINT, alpha=0.85, zorder=3,
                edgecolor="white", linewidth=0.6, label="bin, size = n",
            )
            summary = self._result.aggregate
            slope = summary.get("calibration_slope")
            intercept = summary.get("calibration_intercept")
            if slope is not None and np.isfinite(slope):
                xs = np.array([lo - pad, hi + pad])
                ax.plot(
                    xs, intercept + slope * xs, color=_C_MEAN, lw=1.6, zorder=2,
                    label="fit, slope %.2f" % slope,
                )
            ax.set_xlabel("predicted (out-of-fold)", fontsize=8)
            ax.set_ylabel("observed", fontsize=8)
            ax.set_title("OOF calibration", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7, loc="best")
        else:
            ax.text(
                0.5, 0.5, "no calibration table\n(constant or too few predictions)",
                ha="center", va="center", fontsize=8,
            )
            ax.set_axis_off()
        self._draw_fold_spread(axes[1])

    def _draw_fold_spread(self, ax):
        import numpy as np

        specs = [("rmse", "RMSE", _C_POINT), ("r2", "R2", "#55A868")]
        available = []
        for key, label, color in specs:
            values = [
                row[key] for row in self._result.per_fold
                if isinstance(row.get(key), float) and np.isfinite(row[key])
            ]
            if values:
                available.append((label, color, np.asarray(values, dtype=float)))
        if not available:
            ax.text(0.5, 0.5, "no per-fold error metrics", ha="center", va="center",
                    fontsize=8)
            ax.set_axis_off()
            return
        for index, (label, color, values) in enumerate(available):
            x = index + (
                np.linspace(-0.14, 0.14, values.size) if values.size > 1 else np.zeros(1)
            )
            ax.scatter(
                x, values, s=42, color=color, alpha=0.85, zorder=3,
                edgecolor="white", linewidth=0.6,
            )
            mean = float(values.mean())
            ax.hlines(mean, index - 0.25, index + 0.25, color=_C_MEAN, lw=1.8, zorder=2)
            ax.annotate(
                "%.3g" % mean, (index, mean), textcoords="offset points",
                xytext=(0, 9), fontsize=7, ha="center", va="bottom",
                color=_C_MEAN,
            )
        ax.set_xticks(range(len(available)))
        ax.set_xticklabels([label for label, _, _ in available], fontsize=8)
        ax.set_xlim(-0.5, len(available) - 0.5)
        ax.set_ylabel("per-fold value", fontsize=8)
        ax.set_title("Per-fold error spread", fontsize=8)
        ax.tick_params(labelsize=7)