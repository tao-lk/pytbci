"""Panel 1: per-topic coherence versus exclusivity."""

from __future__ import annotations

from .base import Panel
from .capability import capabilities


class CoherenceFrontier(Panel):
    """Per-topic coherence vs exclusivity; size encodes prevalence."""

    title = "Topic quality"

    def __init__(self, model, texts=None, *, n=10, coherence_type=None):
        from ..shared.coherence import coherence, exclusivity
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        ref = texts
        if ref is not None and len(ref) and isinstance(ref[0], str):
            ref = [t.split() for t in ref]
        self.metric = coherence_type or ("c_v" if ref is not None else "u_mass")
        if ref is None:
            coh = model.coherence(
                coherence_type="u_mass", n=n,
            )
        else:
            coh = coherence(
                model, ref,
                coherence_type=self.metric,
                n=n,
            )
        if isinstance(coh, dict):
            values = coh.get("coherence")
        else:
            values = coh
        import numpy as np

        self._coh = np.asarray(values, dtype=float)
        self._excl = np.asarray(exclusivity(model, n=n), dtype=float)
        self._prev = np.asarray(model.doc_topic, dtype=np.float64).mean(axis=0)
        self._labels = topic_labels(model)

    def to_frame(self):
        import pandas as pd

        k = len(self._coh)
        return pd.DataFrame({
            "topic": list(range(k)),
            "label": [self._labels[t] if t < len(self._labels) else f"topic_{t}" for t in range(k)],
            "coherence": self._coh,
            "exclusivity": self._excl,
            "prevalence": self._prev,
        })

    def _figsize(self):
        return (6.0, 5.0)

    def _draw(self, fig):
        import numpy as np

        df = self.to_frame()
        ax = fig.subplots()
        pmax = max(df["prevalence"].max(), 1e-9)
        size_of = lambda frac: 40 + 360 * frac
        sizes = size_of(df["prevalence"] / pmax)
        ax.scatter(df["coherence"], df["exclusivity"], s=sizes,
                   color="#4C72B0", alpha=0.75, edgecolor="white", linewidth=0.6)
        handles = [ax.scatter([], [], s=size_of(f), color="#4C72B0", alpha=0.6,
                              edgecolor="white", linewidth=0.6, label=f"{f * pmax:.2g}")
                   for f in (0.25, 0.5, 1.0)]
        ax.legend(handles=handles, title="prevalence", fontsize=6, title_fontsize=7,
                  loc="lower right", labelspacing=1.4, borderpad=0.9, frameon=True,
                  handletextpad=1.0)
        for _, r in df.iterrows():
            ax.annotate(str(int(r["topic"])), (r["coherence"], r["exclusivity"]),
                        fontsize=7, ha="center", va="center", color="white")
        ax.set_xlabel(f"Semantic coherence ({self.metric})")
        ax.set_ylabel("Exclusivity")
        ax.ticklabel_format(useOffset=False, style="plain")
        ex = np.asarray(df["exclusivity"], dtype=float)
        lo, hi = float(ex.min()), float(ex.max())
        note = ""
        if hi - lo < 0.02 and hi > 0.9:
            pad = max((hi - lo), 1e-3)
            ax.set_ylim(lo - 3 * pad, min(1.0 + pad, 1.001))
            note = f"  (exclusivity all near 1: {lo:.3f}–{hi:.3f})"
        ax.set_title(self.title + " (size ∝ prevalence)" + note, fontsize=10)


class SearchK(Panel):
    """Coherence, exclusivity, and held-out perplexity across K.

    Pass the rows from :func:`tbci.select.search_k` or any iterable of dicts with
    a ``k`` column and quality metrics.
    """

    title = "Choosing K"

    def __init__(self, rows):
        self._rows = list(rows)
        if not self._rows:
            raise ValueError("search_k returned no rows")

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self._rows)

    def _metrics(self, df):
        rows = [
            ("coherence", "coherence (higher better)", "-o"),
            ("exclusivity", "exclusivity (higher better)", "-s"),
        ]
        if "perplexity" in df.columns and df["perplexity"].notna().any():
            rows.append(("perplexity", "held-out perplexity (lower better)", "-^"))
        return rows

    def _figsize(self):
        n = len(self._metrics(self.to_frame()))
        return (6.0, 1.6 * n + 0.6)

    def _draw(self, fig):
        df = self.to_frame().sort_values("k")
        metrics = self._metrics(df)
        axes = fig.subplots(len(metrics), 1, sharex=True, squeeze=False)[:, 0]
        for ax, (column, label, marker) in zip(axes, metrics):
            ax.plot(df["k"], df[column], marker, color="#4C72B0")
            if column + "_se" in df.columns:
                ax.errorbar(
                    df["k"], df[column], yerr=df[column + "_se"],
                    fmt="none", ecolor="#4C72B0", elinewidth=1.0, capsize=2,
                )
            ax.set_ylabel(label, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("K (number of topics)")
        tick_k = [int(value) for value in df["k"]]
        axes[-1].set_xticks(tick_k)
        axes[-1].set_xticklabels([str(value) for value in tick_k])
        metric = self._rows[0].get("coherence_metric", "u_mass")
        axes[0].set_title(f"{self.title} (coherence = {metric})", fontsize=10)
