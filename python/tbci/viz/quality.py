"""Topic-quality diagnostics: coherence frontier and K selection."""

from __future__ import annotations

from . import theme
from . import adapters
from .base import Panel
from .capability import capabilities


class CoherenceFrontier(Panel):
    """Per-topic coherence against exclusivity; bubble area tracks prevalence."""

    title = "Topic quality"

    def __init__(self, model, texts=None, *, n=10, coherence_type=None):
        import numpy as np

        from ..shared.coherence import coherence, exclusivity
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        ref = texts
        if ref is not None and len(ref) and isinstance(ref[0], str):
            ref = [t.split() for t in ref]
        self.metric = coherence_type or ("c_v" if ref is not None else "u_mass")
        if ref is None:
            method = getattr(model, "coherence", None)
            if method is None:
                raise ValueError(
                    "this model does not cache coherence; pass reference texts"
                )
            try:
                coh = method(coherence_type="u_mass", n=n)
            except TypeError:
                coh = method(n=n)
        else:
            coh = coherence(model, ref, coherence_type=self.metric, n=n)
        values = coh.get("coherence") if isinstance(coh, dict) else coh
        self._coh = np.asarray(values, dtype=float)
        self._excl = np.asarray(exclusivity(model, n=n), dtype=float)
        self._prev = adapters.doc_topic(model).mean(axis=0)
        self._labels = topic_labels(model)

    def to_frame(self):
        import pandas as pd

        k = len(self._coh)
        return pd.DataFrame({
            "topic": list(range(k)),
            "label": [
                self._labels[t] if t < len(self._labels) else f"topic_{t}"
                for t in range(k)
            ],
            "coherence": self._coh,
            "exclusivity": self._excl,
            "prevalence": self._prev,
        })

    def _figsize(self):
        return (6.4, 5.3)

    def _draw(self, fig):
        import numpy as np

        t = theme.tokens()
        df = self.to_frame()
        ax = fig.subplots()
        theme.style_axes(ax, grid="both", spines=("top", "right"))
        pmax = max(float(df["prevalence"].max()), 1e-9)

        def size_of(frac):
            return 90 + 520 * frac

        frac = df["prevalence"] / pmax
        sizes = size_of(frac)
        main = df["topic"].map(lambda x: theme.topic_color(x, n=len(df)))
        ax.scatter(
            df["coherence"], df["exclusivity"], s=sizes, c=main, alpha=0.88,
            edgecolor=t["surface"], linewidth=1.2, zorder=3,
        )
        for _, row in df.iterrows():
            ax.annotate(
                str(int(row["topic"])), (row["coherence"], row["exclusivity"]),
                fontsize=9.2, ha="center", va="center",
                color=theme.readable_ink(
                    theme.topic_color(int(row["topic"]), n=len(df))
                ),
                fontweight=600, zorder=4,
            )

        # Median crosshair turns the cloud into four readable quadrants: the
        # upper-right one is the favorable region on both axes at once.
        if len(df) >= 2:
            mx, my = float(np.median(df["coherence"])), float(np.median(df["exclusivity"]))
            ax.axvline(mx, color=t["zero"], lw=0.9, ls=(0, (3, 3)), zorder=1, alpha=0.75)
            ax.axhline(my, color=t["zero"], lw=0.9, ls=(0, (3, 3)), zorder=1, alpha=0.75)
            ax.text(
                0.985, 0.975, theme.tr("higher coherence · higher exclusivity", "一致性更高 · 排他性更高"),
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9.2, color=t["muted"], alpha=0.9,
            )

        ax.set_xmargin(0.12)
        ax.set_ymargin(0.14)
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        px = (df["coherence"].to_numpy(dtype=float) - x_lo) / max(x_hi - x_lo, 1e-12)
        py = (df["exclusivity"].to_numpy(dtype=float) - y_lo) / max(y_hi - y_lo, 1e-12)
        # Pick the quietest corner for the size legend; the upper-right corner
        # carries the quadrant note, so only the other three are candidates.
        corners = [
            ("lower right", (px > 0.72) & (py < 0.46)),
            ("lower left", (px < 0.28) & (py < 0.46)),
            ("upper left", (px < 0.28) & (py > 0.54)),
        ]
        legend_loc = corners[0][0]
        legend_hits = int(corners[0][1].sum())
        for loc, mask in corners[1:]:
            hits = int(mask.sum())
            if hits < legend_hits:
                legend_loc, legend_hits = loc, hits
        handles = [
            ax.scatter(
                [], [], s=size_of(f), color=t["primary"], alpha=0.55,
                edgecolor=t["surface"], linewidth=1.0, label=f"{f * pmax:.2f}",
            )
            for f in (0.25, 0.5, 1.0)
        ]
        legend = ax.legend(
            handles=handles, title=theme.tr("Prevalence", "流行率"), fontsize=9.2, title_fontsize=9.8,
            loc=legend_loc, labelspacing=1.35, borderpad=0.9, frameon=True,
            facecolor=t["surface"], edgecolor=t["border"], framealpha=0.94,
            handletextpad=0.9,
        )
        legend.get_title().set_color(t["ink_soft"])
        ax.set_xlabel(theme.tr("Semantic coherence · {m}", "语义一致性 · {m}", m=self.metric))
        ax.set_ylabel(theme.tr("Exclusivity", "排他性"))
        ax.ticklabel_format(useOffset=False, style="plain")
        ex = np.asarray(df["exclusivity"], dtype=float)
        lo, hi = float(ex.min()), float(ex.max())
        if hi - lo < 0.02 and hi > 0.9:
            pad = max((hi - lo), 1e-3)
            ax.set_ylim(lo - 3 * pad, min(1.0 + pad, 1.001))
        note = theme.tr("bubble area tracks prevalence; dashed crosshairs mark medians", "气泡面积表示流行率；虚线十字为中位数")
        theme.left_title(ax, theme.tr("Topic quality", "主题质量"), note)


class SearchK(Panel):
    """Coherence, exclusivity and held-out perplexity across K."""

    title = "Choosing K"

    def __init__(self, rows):
        self._rows = list(rows)
        if not self._rows:
            raise ValueError("search_k returned no rows")
        self._best_k = self._pick_k()

    def _pick_k(self):
        import numpy as np

        rows = sorted(self._rows, key=lambda row: row["k"])
        metrics = [("coherence", 1.0), ("exclusivity", 1.0)]
        if any(
            isinstance(row.get("perplexity"), (int, float))
            and np.isfinite(row.get("perplexity"))
            for row in rows
        ):
            metrics.append(("perplexity", -1.0))
        score = np.zeros(len(rows))
        for key, direction in metrics:
            values = np.asarray([
                float(row.get(key, np.nan)) for row in rows
            ], dtype=float)
            if not np.isfinite(values).any():
                continue
            finite = np.isfinite(values)
            fill = float(np.nanmedian(values))
            filled = np.where(finite, values, fill)
            sd = float(np.nanstd(values))
            if sd > 1e-12:
                score += direction * (filled - float(np.nanmean(values))) / sd
        return int(rows[int(np.argmax(score))]["k"])

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self._rows)

    def _metrics(self, df):
        rows = [
            ("coherence", theme.tr("Coherence", "一致性"), theme.tr("higher is better", "越高越好"), "o"),
            ("exclusivity", theme.tr("Exclusivity", "排他性"), theme.tr("higher is better", "越高越好"), "s"),
        ]
        if "perplexity" in df.columns and df["perplexity"].notna().any():
            rows.append(("perplexity", theme.tr("Held-out perplexity", "留出困惑度"), theme.tr("lower is better", "越低越好"), "D"))
        return rows

    def _figsize(self):
        n = len(self._metrics(self.to_frame()))
        return (6.8, 1.72 * n + 0.95)

    def _draw(self, fig):
        import numpy as np

        t = theme.tokens()
        df = self.to_frame().sort_values("k")
        metrics = self._metrics(df)
        axes = fig.subplots(
            len(metrics), 1, sharex=True, squeeze=False,
            gridspec_kw={"hspace": 0.42},
        )[:, 0]
        best_k = self._best_k

        for index, (ax, (column, label, hint, marker)) in enumerate(zip(axes, metrics)):
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            values = df[column].to_numpy(dtype=float)
            ks = df["k"].to_numpy(dtype=float)
            if len(ks) >= 2:
                ax.axvspan(
                    best_k - 0.22, best_k + 0.22, color=t["accent_soft"],
                    alpha=0.85, zorder=0, lw=0,
                )
                ax.axvline(
                    best_k, color=t["accent"], lw=1.3, ls=(0, (3, 2)),
                    zorder=1, alpha=0.9,
                )
            ax.plot(
                ks, values, color=t["primary"], lw=1.9, zorder=2,
                marker=marker, markersize=6.0, markerfacecolor=t["surface"],
                markeredgecolor=t["primary"], markeredgewidth=1.8,
            )
            se_key = column + "_se"
            if se_key in df.columns:
                se = df[se_key].to_numpy(dtype=float)
                valid = np.isfinite(se) & (se > 0)
                if valid.any():
                    ax.errorbar(
                        ks[valid], values[valid], yerr=se[valid], fmt="none",
                        ecolor=t["primary"], elinewidth=1.0, capsize=2.4,
                        alpha=0.65, zorder=1,
                    )
            finite = np.isfinite(values)
            ax.margins(y=0.22)
            y_low, y_high = ax.get_ylim()
            span = max(y_high - y_low, 1e-12)

            def _label_offset(value, x, x_low, x_high):
                # Keep value labels inside the axes; points near the top place
                # their label underneath. Edge points shift inward so the
                # selected-K guide line never runs through the digits.
                frac = (float(value) - y_low) / span
                dy, valign = (-11, "top") if frac > 0.8 else (9, "bottom")
                if x_high > x_low and x >= x_high:
                    return (-7, dy), "right", valign
                if x_high > x_low and x <= x_low:
                    return (7, dy), "left", valign
                return (0, dy), "center", valign

            label_box = dict(
                boxstyle="round,pad=0.16", facecolor=t["surface"],
                edgecolor="none", alpha=0.88,
            )
            if finite.any():
                x_low, x_high = float(np.min(ks[finite])), float(np.max(ks[finite]))
                if finite.sum() <= 8:
                    for x, y in zip(ks[finite], values[finite]):
                        offset, halign, valign = _label_offset(y, x, x_low, x_high)
                        ax.annotate(
                            f"{y:.3g}", (x, y), textcoords="offset points",
                            xytext=offset, ha=halign, va=valign,
                            fontsize=9.2, color=t["muted"], bbox=label_box,
                            zorder=4,
                        )
                else:
                    best_idx = int(np.nanargmax(values)) if column != "perplexity" \
                        else int(np.nanargmin(values))
                    offset, halign, valign = _label_offset(
                        values[best_idx], ks[best_idx], x_low, x_high,
                    )
                    ax.annotate(
                        f"{values[best_idx]:.3g}",
                        (ks[best_idx], values[best_idx]),
                        textcoords="offset points", xytext=offset,
                        ha=halign, va=valign, fontsize=9.2,
                        color=t["ink_soft"], bbox=label_box, zorder=4,
                    )
            ax.set_ylabel(label, fontsize=10.6, color=t["ink_soft"])
            ax.set_title(
                f"{label} · {hint}", loc="center", fontsize=10.6,
                color=t["muted"], pad=8,
            )

        axes[-1].set_xlabel(theme.tr("Number of topics · K", "主题数 · K"))
        tick_k = [int(value) for value in df["k"]]
        axes[-1].set_xticks(tick_k)
        axes[-1].set_xticklabels([str(value) for value in tick_k], fontsize=9.8)
        metric = self._rows[0].get("coherence_metric", "u_mass")
        theme.figure_title(
            fig, theme.tr("Choosing K", "主题数选择"),
            theme.tr("Coherence = {m} · highlighted column marks the composite frontier pick at K = {k}",
                     "一致性指标 = {m} · 高亮列标记综合前沿选择K = {k}", m=metric, k=best_k),
        )


def coherence_frontier(model, texts=None, *, n=10, coherence_type=None):
    return CoherenceFrontier(model, texts, n=n, coherence_type=coherence_type)


def search_k(rows):
    return SearchK(rows)