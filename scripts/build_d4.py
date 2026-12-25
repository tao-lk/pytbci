"""Rewrite the viz subpackage for the tbci public surface."""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dutil import DST

VIZ = os.path.join(DST, "viz")


def read(name):
    return open(os.path.join(VIZ, name), encoding="utf-8").read()


def save(name, text):
    path = os.path.join(VIZ, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote viz/" + name)


# base.py
base = read("base.py").replace("topica[", "pytbci[")
save("base.py", base)

# capability.py
save("capability.py", '''"""Per-model capability descriptor for the visualization toolkit."""

from __future__ import annotations

from dataclasses import dataclass

_CONTENT_COVARIATE = {"STM", "STS", "SAGE"}
_NO_THETA_POSTERIOR = {"DTM", "DETM", "TopicsOverTime", "Scholar"}
_WORD_MODES = ["prob", "frex", "lift", "score", "relevance"]


@dataclass(frozen=True)
class Capabilities:
    """What a fitted model supports, so panels disable or relabel off it."""

    name: str
    content_covariate: bool
    theta_posterior: str

    @property
    def prob_simplex_words(self) -> bool:
        return True

    @property
    def soft_theta(self) -> bool:
        return True

    @property
    def word_weight_label(self) -> str:
        return "P(w | topic)"

    @property
    def word_modes(self) -> list:
        return list(_WORD_MODES)


def capabilities(model) -> Capabilities:
    """Infer the capability descriptor for a fitted model."""
    name = type(model).__name__
    return Capabilities(
        name=name,
        content_covariate=name in _CONTENT_COVARIATE,
        theta_posterior="none" if name in _NO_THETA_POSTERIOR else "posterior",
    )
''')

# embedding_map.py
save("embedding_map.py", '''"""The document map: a 2-D view of the document cloud colored by dominant topic."""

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
    """A 2-D map of the document cloud, colored by dominant topic."""

    title = "Document map"
    interactive = True

    def __init__(self, model, doc_embeddings=None, *, highlight_topic=None,
                 max_points=20000, seed=0):
        self.cap = capabilities(model)
        self.highlight_topic = None if highlight_topic is None else int(highlight_topic)
        self.seed = int(seed)

        theta = np.asarray(model.doc_topic, dtype=np.float64)
        self._dominant = theta.argmax(axis=1)

        if doc_embeddings is not None:
            coords = np.asarray(doc_embeddings, dtype=np.float64)
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError(
                    "doc_embeddings must have shape (D, 2); got "
                    f"{tuple(coords.shape)}"
                )
            self.source = "document embeddings"
            self.var_explained = None
            xy = coords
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
            self.source = "topic proportions (CLR-PCA)"

        if xy.shape[0] != self._dominant.shape[0]:
            raise ValueError("doc_embeddings must have one row per document")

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
        if self.var_explained is not None:
            tail = f"CLR-PCA, {self.var_explained:.0%} of variance in 2 axes"
        else:
            tail = "document embeddings"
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
''')

# quality.py
save("quality.py", '''"""Panel 1: per-topic coherence versus exclusivity."""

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
        coh = coherence(
            model, ref,
            coherence_type=self.metric if ref is not None else "u_mass",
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
''')

# crossval removal
cv = os.path.join(VIZ, "crossval.py")
if os.path.exists(cv):
    os.remove(cv)
    print("removed viz/crossval.py")

# __init__.py
init = read("__init__.py")
init = init.replace("topica.viz", "tbci.viz")
init = init.replace("from .quality import CoherenceFrontier, SearchK", "from .quality import CoherenceFrontier")
init = init.replace("from .crossval import CrossValidationPlot, plot_cv\n", "")
init = init.replace("from .crossval import CrossValidationPlot\n", "")
lines = init.splitlines()
out = []
skip = False
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("def search_k(") or ln.startswith("def plot_cv("):
        i += 1
        while i < len(lines) and (lines[i].startswith(" ") or lines[i].strip() == ""):
            i += 1
        continue
    if any(tok in ln for tok in ('"SearchK"', '"search_k"', '"CrossValidationPlot"', '"plot_cv"')):
        i += 1
        continue
    out.append(ln)
    i += 1
init = "\n".join(out) + "\n"
save("__init__.py", init)

# import rewrites for other modules
def repl(name, pairs):
    s = read(name)
    for a, b in pairs:
        s = s.replace(a, b)
    return s

save("content.py", repl("content.py", [
    ("from ..analysis import topic_labels", "from ..shared.inspect import topic_labels"),
]))
save("correlation.py", repl("correlation.py", [
    ("from ..analysis import topic_labels", "from ..shared.inspect import topic_labels"),
]))
corr = read("correlation.py")
corr = corr.replace("""        if not self.cap.soft_theta:
            raise ValueError(
                f"{self.cap.name} has degenerate (hard cluster) theta; topic "
                "correlation is not defined. Use the document map instead."
            )
""", "")
save("correlation.py", corr)
save("groups.py", repl("groups.py", [
    ("from ..analysis import topic_labels", "from ..shared.inspect import topic_labels"),
    ("from ..keyatm import by_strata", "from ..shared.effects import by_strata"),
]))
save("inspector.py", repl("inspector.py", [
    ("from ..analysis import topic_labels", "from ..shared.inspect import topic_labels"),
    ("from ..validation import find_thoughts", "from ..shared.inspect import find_thoughts"),
]))
save("temporal.py", repl("temporal.py", [
    ("from ..analysis import topic_labels, topics_over_time",
     "from ..shared.inspect import topic_labels, topics_over_time"),
    ("from ..keyatm import time_prevalence_ci", "from ..core.keyatm import time_prevalence_ci"),
    ("from ..keyatm import by_strata", "from ..shared.effects import by_strata"),
]))
save("terms.py", repl("terms.py", [
    ("from ..coherence import _as_topic_word", "from ..shared.coherence import _as_topic_word"),
    ("from ..validation import frex, relevance, label_topics",
     "from ..shared.inspect import frex, relevance, label_topics"),
    ("from ..effects import standard_errors", "from ..shared.effects import standard_errors"),
    ("from ..analysis import topic_labels", "from ..shared.inspect import topic_labels"),
]))

# health.py: inline topic_sizes replacement
h = read("health.py")
h = h.replace("from ..analysis import topic_labels, topic_sizes",
              "from ..shared.inspect import topic_labels")
h = h.replace("        sizes = topic_sizes(model)", """        theta = np.asarray(model.doc_topic, dtype=np.float64)
        mass = theta.sum(axis=0)
        size = np.bincount(theta.argmax(axis=1), minlength=theta.shape[1])[: theta.shape[1]]
        sizes = {"size": size.astype(np.int64), "mass": mass, "outliers": 0}""")
save("health.py", h)

# effect.py
e = read("effect.py")
e = e.replace("from ..stm import estimate_effect", "from ..shared.effects import estimate_effect")
e = e.replace("from ..effects import standard_errors", "from ..shared.effects import standard_errors")
e = e.replace("from ..analysis import topic_labels", "from ..shared.inspect import topic_labels")
e = e.replace('''            degenerate = "" if self.cap.soft_theta else (
                " — and on near-degenerate (hard cluster) theta, so even the points "
                "may mislead"
            )
            self.note = (
                f"{self.cap.name} has no theta posterior; showing point estimates"
                f"{degenerate}. Pass method='bootstrap' for intervals."
            )''', '''            self.note = (
                f"{self.cap.name} has no theta posterior; showing point estimates. "
                "Pass method='bootstrap' for intervals."
            )''')
save("effect.py", e)

# dashboard.py
d = read("dashboard.py")
d = d.replace("from .embedding_map import DocumentMap\n", "")
d = d.replace("        if self.cap.soft_theta:  # the compositionally-aware correlation layer, where theta is real\n            self._try(\"correlation\", lambda: TopicCorrelation(model))",
              "        self._try(\"correlation\", lambda: TopicCorrelation(model))")
d = d.replace("        if doc_embeddings is not None:  # supplement: the document cloud in 2-D\n            self._try(\"document_map\", lambda: DocumentMap(model, doc_embeddings))",
              "        if doc_embeddings is not None:  # supplement: the document cloud in 2-D\n            from .embedding_map import DocumentMap\n            self._try(\"document_map\", lambda: DocumentMap(model, doc_embeddings))")
d = d.replace("topica report", "tbci report")
save("dashboard.py", d)

import py_compile
bad = []
for fn in os.listdir(VIZ):
    if fn.endswith(".py"):
        try:
            py_compile.compile(os.path.join(VIZ, fn), doraise=True)
        except Exception as exc:
            bad.append((fn, str(exc)))
print("viz compile bad:", bad)