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
