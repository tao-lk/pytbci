"""Dead and duplicate topic diagnostics.

Two failure modes a topic model hides from the headline table: dead topics with
near-zero expected mass and duplicate topics whose word distributions nearly
coincide. The panel flags both from the same surfaces the rest of the toolkit
uses: expected mass for death and phi-cosine nearest neighbors for duplication.
"""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel
from .capability import capabilities
from .terms import _topic_word


def _short(text, limit=38):
    value = str(text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


class TopicHealth(Panel):
    """Per-topic mass share with dead and duplicate topics flagged."""

    title = "Topic health"

    def __init__(self, model, *, min_mass_frac=0.01, dup_threshold=0.9):
        from ..shared.inspect import topic_labels

        self.cap = capabilities(model)
        self.min_mass_frac = float(min_mass_frac)
        self.dup_threshold = float(dup_threshold)

        theta = np.asarray(model.doc_topic, dtype=np.float64)
        mass = theta.sum(axis=0)
        size = np.bincount(
            theta.argmax(axis=1), minlength=theta.shape[1],
        )[: theta.shape[1]]
        sizes = {"size": size.astype(np.int64), "mass": mass, "outliers": 0}
        self._mass = np.asarray(sizes["mass"], dtype=np.float64)
        self._size = np.asarray(sizes["size"], dtype=np.int64)
        self.outliers = int(sizes["outliers"])
        total = max(self._mass.sum(), 1e-12)
        self._share = self._mass / total
        self._labels = topic_labels(model)

        phi = _topic_word(model).astype(np.float64)
        norm = phi / np.clip(np.linalg.norm(phi, axis=1, keepdims=True), 1e-12, None)
        sim = norm @ norm.T
        np.fill_diagonal(sim, -np.inf)
        self._nn = sim.argmax(axis=1)
        self._nn_sim = sim[np.arange(sim.shape[0]), self._nn]

    def _flag(self, topic):
        if self._share[topic] < self.min_mass_frac:
            return "dead"
        if self._nn_sim[topic] >= self.dup_threshold:
            return "duplicate"
        return "ok"

    def to_frame(self):
        import pandas as pd

        k = len(self._mass)
        rows = []
        for topic in range(k):
            rows.append({
                "topic": topic,
                "label": (
                    self._labels[topic] if topic < len(self._labels)
                    else f"topic_{topic}"
                ),
                "mass": float(self._mass[topic]),
                "mass_frac": float(self._share[topic]),
                "hard_count": int(self._size[topic]),
                "nearest_topic": int(self._nn[topic]),
                "nearest_cosine": float(self._nn_sim[topic]),
                "flag": self._flag(topic),
            })
        return pd.DataFrame(rows)

    def _figsize(self):
        return (7.0, max(3.0, 0.36 * len(self._mass) + 1.55))

    def _draw(self, fig):
        from matplotlib.patches import Patch
        from matplotlib.ticker import FuncFormatter

        t = theme.tokens()
        df = self.to_frame().sort_values("mass_frac", ascending=True).reset_index(drop=True)
        k = len(df)
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        y = np.arange(k)
        palette = {
            "ok": t["primary"],
            "dead": t["dead"],
            "duplicate": t["duplicate"],
        }
        colors = [palette[flag] for flag in df["flag"]]
        ax.barh(y, df["mass_frac"], color=colors, height=0.66, zorder=2)
        ax.axvline(
            self.min_mass_frac, color=t["zero"], lw=1.0, ls=(0, (3, 3)), zorder=1,
        )
        xmax = max(
            float(df["mass_frac"].max()) if len(df) else 0.0,
            self.min_mass_frac,
        )
        ax.set_xlim(0, xmax * 1.38)
        for i, row in df.iterrows():
            suffix = f"{row['mass_frac']:.1%}"
            if row["flag"] == "duplicate":
                suffix += f"  near topic {int(row['nearest_topic'])}"
            elif row["flag"] == "dead":
                suffix += "  low mass"
            ax.text(
                float(row["mass_frac"]) + xmax * 0.018, i, suffix,
                va="center", ha="left", fontsize=7.4, color=t["muted"], zorder=4,
            )
        ax.set_yticks(y)
        def _row_label(row):
            tid = int(row["topic"])
            if theme.is_default_topic_label(tid, row["label"]):
                return str(tid)
            return f"{tid} · {_short(row['label'])}"

        ax.set_yticklabels(
            [_row_label(row) for _, row in df.iterrows()],
            fontsize=8.3, color=t["ink_soft"],
        )
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_ylim(-0.6, k - 0.25)
        # Put the largest share at the top so the eye lands on the strong topics.
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("Expected mass share")
        ax.set_ylabel("topic")
        n_dead = int((df["flag"] == "dead").sum())
        n_dup = int((df["flag"] == "duplicate").sum())
        counts = [f"{n_dead} below floor", f"{n_dup} near-duplicate"]
        if self.outliers:
            counts.append(f"{self.outliers} outlier documents")
        subtitle = (
            " · ".join(counts)
            + f" · dashed rule marks floor {self.min_mass_frac:.0%}"
            + f" · duplicates flagged at phi-cosine ≥ {self.dup_threshold:g}"
        )
        legend = ax.legend(
            handles=[
                Patch(facecolor=t["primary"], label="healthy"),
                Patch(facecolor=t["dead"], label="dead"),
                Patch(facecolor=t["duplicate"], label="duplicate"),
            ],
            loc="lower right", frameon=True, facecolor=t["surface"],
            edgecolor=t["border"], framealpha=0.94, fontsize=7.4,
            borderpad=0.6, handlelength=0.9,
        )
        legend.get_frame().set_linewidth(0.6)
        theme.left_title(ax, "Topic health", subtitle)

    def duplicates(self):
        """Near-duplicate topic pairs as ``[(a, b, cosine), ...]``."""
        seen = set()
        pairs = []
        for topic in range(len(self._mass)):
            if self._nn_sim[topic] >= self.dup_threshold:
                a, b = sorted((topic, int(self._nn[topic])))
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append((a, b, float(self._nn_sim[topic])))
        return sorted(pairs, key=lambda pair: -pair[2])