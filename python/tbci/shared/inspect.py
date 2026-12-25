"""Reading and describing fitted topics: labels, FREX, tables, representative documents.

Split out of the former monolithic ``tbci.validation`` (issue #757). The names
here are also re-exported from :mod:`tbci.validation` (a compatibility shim) and
from the workflow namespace :mod:`tbci.inspect`.
"""

from __future__ import annotations

import html as _html
import inspect
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from .coherence import (
    _as_topic_word, _as_doc_topic, _vocabulary_of, _rbo, _ref_corpus,
    coherence as _coherence, exclusivity as _exclusivity,
)

__all__ = [
    "PyLDAvisInputs",
    "TopicCorrelation",
    "TopicLabels",
    "TopicTable",
    "find_thoughts",
    "find_thoughts_html",
    "frex",
    "label_topics",
    "mmr",
    "prepare_pyldavis",
    "relevance",
    "topic_correlation",
    "topic_table",
    "topics_for_term",
    "check_residuals",
    "ResidualCheck",
    "align_topics",
    "AlignmentResult",
    "topic_stability",
    "topic_labels",
    "set_topic_labels",
    "topics_over_time",
    "representative_docs",
]





# ---------------------------------------------------------------------------
# labelTopics: prob / FREX / lift / score
# ---------------------------------------------------------------------------

def _counts_from(word_counts, corpus):
    """Resolve ``word_counts`` / ``corpus`` to a counts array, or ``None``.

    Pass at most one. A ``corpus`` contributes its ``word_counts`` (empirical
    corpus frequencies, aligned to the vocabulary the model was fit on).
    """
    if word_counts is not None and corpus is not None:
        raise ValueError("pass either word_counts= or corpus=, not both")
    if corpus is not None:
        wc = getattr(corpus, "word_counts", None)
        if wc is None:
            raise ValueError(
                "corpus= must be a tbci.Corpus (it exposes word_counts)"
            )
        return np.asarray(wc, dtype=np.float64)
    return None if word_counts is None else np.asarray(word_counts, dtype=np.float64)



def _resolve_word_counts(word_counts, V):
    """Validate ``word_counts`` to a length-``V`` list of ints, or ``[]`` if None."""
    if word_counts is None:
        return []
    wc = np.asarray(word_counts, dtype=np.float64)
    if wc.shape != (V,):
        raise ValueError(f"word_counts must have length {V} (the vocabulary size)")
    if np.any(wc < 0) or not np.all(np.isfinite(wc)):
        raise ValueError("word_counts must be finite and non-negative")
    return [int(round(c)) for c in wc]



def frex(topic_word, vocabulary=None, *, w=0.5, n=10, word_counts=None, corpus=None):
    """FREX (FRequency–EXclusivity) top words per topic.

    For each topic, words are scored by the weighted harmonic mean of the rank of
    their probability (frequency) and the rank of their exclusivity
    ``φ_{t,v} / Σ_k φ_{k,v}`` — stm's ``calcfrex``. ``w`` weights frequency vs
    exclusivity. Returns a list (per topic) of ``(word, frex)``.

    The scores come from the single, stm-faithful implementation in tbci's Rust
    core (``tbci-core``'s ``inspect`` module — the same one faSTM and the Stata
    plugin use), so the FREX definition can never drift between languages.

    Pass ``word_counts`` (a length-``V`` array of corpus word frequencies) or
    ``corpus`` (a :class:`tbci.Corpus`, whose word counts are read for you) to
    apply stm's James-Stein exclusivity shrinkage, which is stm's default; it damps
    the exclusivity of rare words that appear in only one topic by chance. Without
    either (the default here) no shrinkage is applied.

    `topic_word` is a fitted model (uses its ``topic_word`` and ``vocabulary``)
    or a ``(K, V)`` array, in which case pass ``vocabulary``.
    """
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"w (frequency weight) must be in [0, 1], got {w!r}")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    from ._tbci import inspect_frex_scores

    vocabulary = _vocabulary_of(topic_word, vocabulary)
    phi = _as_topic_word(topic_word)
    K, V = phi.shape
    wc = _resolve_word_counts(_counts_from(word_counts, corpus), V)
    scores = np.asarray(inspect_frex_scores(phi.tolist(), wc, float(w)))

    results = []
    for t in range(K):
        idx = np.argsort(scores[t])[::-1][:n]
        results.append([(vocabulary[i], float(scores[t][i])) for i in idx])
    return results



def mmr(topic_word, word_embeddings, vocabulary=None, *, n=10, diversity=0.3, n_candidates=None):
    """Maximal-marginal-relevance top words, to cut redundant near-synonyms.

    For each topic, take the top ``n_candidates`` words by ``topic_word`` weight
    and greedily reselect ``n`` of them, each pick maximizing

        ``(1 - diversity) * relevance(word) - diversity * max_cos(word, picked)``

    where relevance is the (per-topic, max-normalized) ``topic_word`` weight and the
    redundancy term is the cosine between word embeddings. ``diversity=0`` returns
    the plain top words; higher trades relevance for variety, like BERTopic's
    ``MaximalMarginalRelevance(diversity=...)``.

    Parameters
    ----------
    topic_word : a fitted model (uses its ``topic_word`` and ``vocabulary``) or a
        ``(K, V)`` array, in which case pass ``vocabulary``.
    word_embeddings : a ``(V, E)`` matrix aligned to the vocabulary — the word
        vectors (for Top2Vec, the ones you fit with; otherwise embed the vocabulary
        with your embedding model, as BERTopic's MMR does internally).
    n : words returned per topic.
    diversity : in ``[0, 1]``; 0 is the plain top words, higher is more diverse.
    n_candidates : how many top words to rerank (default ``max(5 * n, n)``).

    Returns
    -------
    A list per topic of ``(word, topic_word_weight)`` pairs, like ``top_words``.
    """
    if not 0.0 <= diversity <= 1.0:
        raise ValueError("diversity must be in [0, 1]")
    vocabulary = _vocabulary_of(topic_word, vocabulary)
    phi = _as_topic_word(topic_word)
    k, v = phi.shape
    emb = np.asarray(word_embeddings, dtype=np.float64)
    if emb.shape[0] != v:
        raise ValueError(
            f"word_embeddings has {emb.shape[0]} rows but the vocabulary has {v}"
        )
    embn = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    n_cand = n_candidates or max(5 * n, n)

    out = []
    for t in range(k):
        cand = np.argsort(phi[t])[::-1][: min(n_cand, v)]
        rel = phi[t, cand].astype(np.float64)
        rel = rel / (rel.max() if rel.max() > 0 else 1.0)
        sims = embn[cand] @ embn[cand].T  # candidate-candidate cosine
        picked = [0]                       # seed with the most relevant word
        rest = list(range(1, len(cand)))
        while rest and len(picked) < n:
            scores = [(1.0 - diversity) * rel[r] - diversity * sims[r, picked].max()
                      for r in rest]
            best = rest[int(np.argmax(scores))]
            picked.append(best)
            rest.remove(best)
        out.append([(vocabulary[cand[i]], float(phi[t, cand[i]])) for i in picked])
    return out



class TopicLabels(dict):
    """One topic's stm-style labels: a dict with keys ``prob``, ``frex``,
    ``lift``, ``score``, each a list of ``(word, value)`` pairs.

    A ``dict`` subclass, so ``labels["frex"]`` works as always. It only adds two
    guard rails, because the nested shape is easy to misread: an ``int`` index
    (``labels[0]``, or unpacking it as if it were a word list) raises a directive
    error naming the real access, and the repr shows the shape instead of dumping
    every word."""

    __slots__ = ()

    def __repr__(self):
        keys = ", ".join(self.keys())
        return f"TopicLabels({keys}); e.g. this['frex'] -> [(word, score), ...]"

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            raise TypeError(
                "a topic's labels are a dict keyed by 'prob'/'frex'/'lift'/'score', "
                "not a word list, so an integer index is undefined. Use "
                "labels['frex'] for the (word, score) pairs, e.g. "
                "[w for w, _ in labels['frex']]. label_topics returns one such "
                "dict per topic."
            )
        return super().__getitem__(key)



def label_topics(topic_word, vocabulary=None, *, n=10, word_counts=None, corpus=None):
    """stm-style topic labels: prob, FREX, lift, and score word lists per topic.

    Returns a list with one :class:`TopicLabels` per topic. Each is a dict with
    keys ``prob``, ``frex``, ``lift``, ``score``, and each value is a list of
    ``(word, value)`` pairs — so select a labeling before reading words::

        labels = tbci.inspect.label_topics(model)     # one TopicLabels per topic
        frex_words = [w for w, _ in labels[0]["frex"]]   # top FREX words of topic 0
        prob_score = labels[0]["prob"]                   # [(word, prob), ...]

    Iterating a topic directly (``for w in labels[0]``) yields the dict *keys*
    (``'prob'``, ``'frex'``, ...), not words — a common first-timer trap, so an
    integer index on a topic raises a directive error. (For a table of bare word
    strings instead of pairs, use :func:`topic_table`.) FREX, lift, and score all
    come from the single stm-faithful implementation in tbci's Rust core
    (``tbci-core``'s ``inspect``), so they cannot drift from faSTM / the Stata
    plugin.

    ``lift`` is stm's lift, ``log P(w|topic) − log P(w)``, where ``P(w)`` is the
    empirical word frequency. Pass ``word_counts`` (a length-``V`` array) or
    ``corpus`` (a :class:`tbci.Corpus`, whose word counts are read for you) for
    the exact value; without either, ``P(w)`` is estimated from the topic-word
    matrix's column marginal (lift depends only on relative word frequency, so the
    ranking matches). ``word_counts`` / ``corpus`` also enable stm's James-Stein
    FREX shrinkage (see :func:`frex`).

    `topic_word` is a fitted model (uses its ``topic_word`` and ``vocabulary``)
    or a ``(K, V)`` array, in which case pass ``vocabulary``.
    """
    from ._tbci import inspect_lift_scores, inspect_score_scores

    vocabulary = _vocabulary_of(topic_word, vocabulary)
    phi = _as_topic_word(topic_word)
    if phi.ndim != 2 or phi.shape[0] == 0:
        raise ValueError(
            "the model has no topics (empty topic_word). For BERTopic/Top2Vec this "
            "means clustering found no clusters — lower min_cluster_size, add data, "
            "or check the scale of your embeddings."
        )
    K, V = phi.shape
    word_counts = _counts_from(word_counts, corpus)

    if word_counts is None:
        # Estimate P(w) from the column marginal. Lift depends only on count
        # ratios, so any common scale works; this yields log(beta) - log(marginal).
        marginal = phi.mean(axis=0)
        lift_counts = [max(int(round(m * 1e6)), 1) for m in marginal]
    else:
        lift_counts = _resolve_word_counts(word_counts, V)
    lift_mat = np.asarray(inspect_lift_scores(phi.tolist(), lift_counts))
    score_mat = np.asarray(inspect_score_scores(phi.tolist()))

    frex_words = frex(topic_word, vocabulary, n=n, word_counts=word_counts)
    out = []
    for t in range(K):
        prob_idx = np.argsort(phi[t])[::-1][:n]
        lift_idx = np.argsort(lift_mat[t])[::-1][:n]
        score_idx = np.argsort(score_mat[t])[::-1][:n]
        out.append(TopicLabels({
            "prob": [(vocabulary[i], float(phi[t, i])) for i in prob_idx],
            "frex": frex_words[t],
            "lift": [(vocabulary[i], float(lift_mat[t, i])) for i in lift_idx],
            "score": [(vocabulary[i], float(score_mat[t, i])) for i in score_idx],
        }))
    return out



class TopicTable(list):
    """The :func:`topic_table` result: a ``list`` of per-topic dict rows, with a
    ``.to_frame()`` for the one-line jump to a pandas DataFrame.

    It is a ``list`` subclass, so it iterates, indexes, and hands to
    ``pandas.DataFrame(...)`` exactly like the plain list it always returned.
    ``.to_frame()`` is the same tidy shape :func:`search_k` and the effect /
    robustness results expose, so you do not have to remember which helpers wrap
    their output and which do not.
    """

    def to_frame(self):
        """The per-topic rows as a pandas DataFrame, one row per topic (raises if
        pandas is absent)."""
        import pandas as pd

        return pd.DataFrame(list(self))

    def __repr__(self):
        """A readable aligned table (topic, prevalence, top FREX words) instead of the
        raw ``list`` of dicts. Still a ``list`` underneath, so indexing/iteration and
        ``.to_frame()`` are unchanged."""
        if not self:
            return "TopicTable([])"
        rows = list(self)
        # FREX is usually the better label; fall back to prob words if a row lacks it.
        def words(r):
            w = r.get("frex") or r.get("prob") or []
            return ", ".join(map(str, w))
        tw = max(len(str(r.get("topic", i))) for i, r in enumerate(rows))
        tw = max(tw, len("topic"))
        header = f"{'topic':>{tw}}  {'prev':>6}  words"
        lines = [header, "-" * len(header)]
        for i, r in enumerate(rows):
            t = str(r.get("topic", i))
            prev = r.get("prevalence")
            # coerce via float() so numpy scalars (float32, which does not subclass float) format too
            try:
                pcol = f"{float(prev):6.3f}"
            except (TypeError, ValueError):
                pcol = f"{'':>6}"
            lines.append(f"{t:>{tw}}  {pcol}  {words(r)}")
        return "\n".join(lines)

    __str__ = __repr__



def topic_table(model, vocabulary=None, *, doc_topic=None, n=7, weights=False):
    """A publication-ready topic table: one row per topic with its prevalence and
    its top probability and FREX words.

    Returns a :class:`TopicTable` (a ``list`` subclass) of dicts with ``topic``,
    ``prevalence`` (mean θ), ``prob`` (the top-`n` highest-probability words), and
    ``frex`` (the top-`n` FREX words — usually the better label). Call
    ``.to_frame()`` for the pandas DataFrame that goes in a results section, or
    hand the object straight to ``pandas.DataFrame`` (either works).

    Note the word shape differs from :func:`label_topics`: here ``prob`` and
    ``frex`` are **bare word strings** (ready to drop straight into a DataFrame
    cell), whereas ``label_topics`` returns ``(word, score)`` tuples. So
    ``", ".join(row["frex"])`` is correct on a ``topic_table`` row, while the
    ``", ".join(w for w, _ in ...)`` idiom you would use on ``label_topics`` output
    raises here.

    Pass ``weights=True`` to also carry the numbers behind the words — two extra
    columns ``prob_weights`` and ``frex_weights`` (``list[float]``, aligned with
    ``prob`` / ``frex``) so you can print ``"war (0.03)"``-style cells without a
    separate call. ``prob_weights`` are the topic-word probabilities φ (the same
    numbers :meth:`top_words(n, weights=True) <>` returns). ``frex_weights`` are
    the FREX **scores** from :func:`frex`, not probabilities: a bounded quantile
    score in ``[0, 1]`` (stm's ECDF FREX), so the top word sits near ``1.0`` and
    the values fall off by rank — they rank a topic's words, they are not a
    distribution and do not sum to one.

    Accepts either a **fitted model** (uses its ``topic_word``, ``doc_topic``, and
    ``vocabulary``) or a bare ``(K, V)`` **topic-word array**, matching the sibling
    helpers :func:`frex` / :func:`relevance`::

        topic_table(model)                      # from a fitted model
        topic_table(model.topic_word, vocab)    # from matrices

    With a bare array, pass ``vocabulary``; prevalence needs the document-topic
    matrix, so pass ``doc_topic=`` to get it, otherwise the ``prevalence`` column
    is ``None``.
    """
    phi = _as_topic_word(model)
    vocab = _vocabulary_of(model, vocabulary)
    if doc_topic is not None:
        prevalence = np.asarray(doc_topic, dtype=np.float64).mean(axis=0)
    elif hasattr(model, "doc_topic") and not isinstance(model, np.ndarray):
        prevalence = _as_doc_topic(model).mean(axis=0)
    else:
        prevalence = None  # a bare topic-word array carries no prevalence
    labels = label_topics(phi, vocab, n=n)
    rows = []
    for t in range(len(labels)):
        row = {
            "topic": t,
            "prevalence": float(prevalence[t]) if prevalence is not None else None,
            "prob": [w for w, _ in labels[t]["prob"]],
            "frex": [w for w, _ in labels[t]["frex"]],
        }
        if weights:
            row["prob_weights"] = [float(s) for _, s in labels[t]["prob"]]
            row["frex_weights"] = [float(s) for _, s in labels[t]["frex"]]
        rows.append(row)
    return TopicTable(rows)


def _model_topic_table(self, vocabulary=None, *, doc_topic=None, n=7, weights=False):
    """A publication-ready topic table for this fitted model.

    Method form of :func:`tbci.inspect.topic_table`, so ``m.topic_table()`` works by
    analogy with ``m.top_words()`` / ``m.coherence()``. Equivalent to
    ``tbci.inspect.topic_table(m, ...)``; see that function for the full argument and
    return description.
    """
    return topic_table(self, vocabulary, doc_topic=doc_topic, n=n, weights=weights)


def _bind_topic_table_method(classes):
    """Attach a ``.topic_table(...)`` method to each model class that exposes
    ``top_words`` (issue #758).

    The method/function split is a coin-flip a newcomer loses: they reach for
    ``m.topic_table()`` by analogy with ``m.top_words()``. Bind the method form
    onto every topic-word model so both spellings work. Classes without a
    ``top_words`` accessor (scaling / embedding models with no topic-word matrix)
    are skipped, matching what the top-level :func:`topic_table` already accepts.
    """
    _model_topic_table.__name__ = "topic_table"
    _model_topic_table.__qualname__ = "topic_table"
    for cls in classes:
        if cls is None or not hasattr(cls, "top_words"):
            continue
        # Time-sliced models (e.g. DTM) expose ``topic_word`` as a method that
        # takes a time index rather than a plain ``(K, V)`` property, so a single
        # flat topic table is ill-defined; skip them rather than binding a method
        # that could only ever raise. ``tbci.inspect.topic_table(m.topic_word(t), vocab)``
        # remains the per-slice route.
        if callable(getattr(cls, "topic_word", None)):
            continue
        if "topic_table" in vars(cls):  # already a real (Rust) method; leave it
            continue
        try:
            cls.topic_table = _model_topic_table
        except (TypeError, AttributeError):
            pass  # a class that refuses attribute assignment keeps the function form



def topics_for_term(topic_word, terms, vocabulary=None, *, top_n=5, per_term=False,
                    normalize=False, with_labels=False, label_n=5):
    """The inverse of "top words for a topic": the top topics for a term.

    Given the topic-word matrix φ, rank topics by the weight they place on a
    queried term (or terms) — "which topics is ``'immigration'`` important in, and
    how strongly?". Where :func:`label_topics` / :func:`frex` go *topic → words*,
    this goes *word → topics*, which is handy for corpus exploration and for
    checking where a seed/anchor word actually landed after fitting.

    Parameters
    ----------
    topic_word : a fitted model (uses its ``topic_word`` and ``vocabulary``) or a
        ``(K, V)`` array, in which case pass ``vocabulary``.
    terms : str or sequence of str
        A single term, or several. Terms are matched against ``vocabulary``
        exactly — a topic model's vocabulary is its *processed* tokens (usually
        lowercased, often stemmed), so query the stored form (``"immigr"``), not
        the surface word (``"Immigration"``). A term absent from the vocabulary is
        dropped with a warning; if *every* term is absent a ``ValueError`` is
        raised. Duplicate terms are collapsed to their first occurrence.
    vocabulary : sequence of str, optional
        Required only when ``topic_word`` is a bare array with no vocabulary.
    top_n : int or None, default 5
        How many topics to return, highest-weighted first. ``None`` returns all
        topics ranked. Ties are broken by ascending topic id.
    per_term : bool, default False
        Ignored for a single term. For several terms, ``False`` (the default)
        pools the terms — topics are ranked by the **summed** weight across the
        queried terms — and returns one ranked list. ``True`` instead returns a
        ``dict`` mapping each (found) term to its own ranked list, in the order
        the terms were given.
    normalize : bool, default False
        How each term's per-topic weight is defined. ``False`` uses the raw φ
        entry, ``P(word | topic)`` — directly "what share of this topic's mass is
        this word". Because φ columns are not comparable across words (a frequent
        word carries more mass everywhere), raw weights and the raw pooled sum are
        dominated by the most frequent term. ``True`` instead column-normalizes
        each term to ``P(topic | word) = φ[:, w] / Σ_t φ[t, w]`` — "what share of
        *this word* lives in each topic" — which is comparable across terms and
        frequency-robust, so pooling weights terms equally. This is a distribution
        only for a nonnegative φ; on a signed-axis model (S³, an ideal-point model)
        ``normalize=True`` raises rather than return meaningless ratios, so leave it
        off there.
    with_labels : bool, default False
        When ``True``, each ranked entry gains a third element: the topic's
        ``label_n`` highest-probability words (from φ), so the result reads on its
        own without a manual join back to :func:`label_topics`. Entries become
        ``(topic_id, weight, top_words)`` where ``top_words`` is a ``list[str]``.
    label_n : int, default 5
        How many words to attach per topic when ``with_labels=True``.

    Returns
    -------
    For a single term, or several terms with ``per_term=False``: a list of
    ``(topic_id, weight)`` pairs sorted by descending weight. With several terms
    and ``per_term=True``: a ``dict`` ``{term: [(topic_id, weight), ...]}``. When
    ``with_labels=True`` every pair is instead a ``(topic_id, weight, top_words)``
    triple.

    Examples
    --------
    >>> topics_for_term(model, "immigr", top_n=5)
    [(12, 0.031), (4, 0.018), ...]
    >>> topics_for_term(model, ["immigr", "border"], per_term=True)
    {"immigr": [...], "border": [...]}
    >>> topics_for_term(model, "immigr", top_n=2, with_labels=True)
    [(12, 0.031, ["immigr", "border", "illeg", ...]), (4, 0.018, [...])]
    """
    single = isinstance(terms, str)
    term_list = [terms] if single else list(terms)
    if not term_list:
        raise ValueError("terms is empty; pass a term or a non-empty list of terms")
    if not all(isinstance(t, str) for t in term_list):
        raise ValueError("terms must be a string or a sequence of strings")
    # Collapse to plain str, first occurrence wins. This keeps the pooled sum from
    # double-counting a repeated term and the per_term dict from silently dropping
    # one (dict keys are unique), so both modes see the same term set.
    term_list = list(dict.fromkeys(str(t) for t in term_list))
    # bool is an int subclass; reject it so top_n=True isn't silently read as 1.
    if top_n is not None and (
        isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n < 1
    ):
        raise ValueError(f"top_n must be a positive integer or None, got {top_n!r}")
    if with_labels and (
        isinstance(label_n, bool) or not isinstance(label_n, (int, np.integer))
        or label_n < 1
    ):
        raise ValueError(f"label_n must be a positive integer, got {label_n!r}")

    vocabulary = _vocabulary_of(topic_word, vocabulary)
    phi = _as_topic_word(topic_word)
    if phi.ndim != 2 or phi.shape[0] == 0:
        raise ValueError(
            "the model has no topics (empty topic_word). For BERTopic/Top2Vec this "
            "means clustering found no clusters — lower min_cluster_size, add data, "
            "or check the scale of your embeddings."
        )
    K, V = phi.shape
    if len(vocabulary) != V:
        raise ValueError(
            f"vocabulary length ({len(vocabulary)}) does not match the number of "
            f"topic_word columns ({V}); pass the vocabulary aligned to this φ."
        )
    # normalize forms P(topic | word) = φ[:, w] / Σ_t φ[t, w], which is a
    # distribution only for a nonnegative φ. On a signed-axis surface (S³, an
    # ideal-point model) the column sum can be near zero or negative, so the ratio
    # silently returns negative / >1 / enormous "weights". Reject it up front rather
    # than hand back nonsense. Tolerate float-noise negatives (e.g. an LSA/NMF
    # surface reconstructing to ~-1e-16); genuine signed axes carry values of order
    # 0.1–1, far past this floor.
    signed_tol = -1e-8 * max(1.0, float(np.abs(phi).max())) if phi.size else 0.0
    if normalize and phi.size and phi.min() < signed_tol:
        raise ValueError(
            "normalize=True forms P(topic | word) = φ[:, w] / Σ_t φ[t, w], which "
            "assumes a nonnegative topic-word matrix; this φ has negative entries "
            "(a signed-axis model like S³ or an ideal-point model). Leave normalize "
            "off for signed models, or pass a nonnegative φ."
        )
    index = {w: i for i, w in enumerate(vocabulary)}

    found = [(t, index[t]) for t in term_list if t in index]
    missing = [t for t in term_list if t not in index]
    if missing:
        if not found:
            raise ValueError(
                f"none of the requested terms are in the vocabulary: {missing!r}. "
                "The vocabulary holds the model's processed tokens (usually "
                "lowercased, often stemmed) — query that form, not the surface word."
            )
        warnings.warn(
            f"terms not in the vocabulary, dropped: {missing!r}",
            stacklevel=2,
        )

    limit = K if top_n is None else min(int(top_n), K)

    # Each topic's top-probability words, only when labels are asked for. Built
    # once (K is small) and shared across every ranked list. Match label_topics's
    # "prob" ordering exactly (np.argsort ascending, then reversed) so the attached
    # words agree with label_topics(...)[t]["prob"] word-for-word, ties included.
    labels = None
    if with_labels:
        labels = [
            [vocabulary[i] for i in np.argsort(phi[t])[::-1][:label_n]]
            for t in range(K)
        ]

    def _col(j):
        col = phi[:, j]
        if normalize:
            total = col.sum()
            return col / total if total != 0 else np.zeros_like(col)
        return col

    def _rank(weights):
        # Descending by weight; np.argsort is stable, so equal weights keep
        # ascending topic-id order — a deterministic tie-break.
        order = np.argsort(-weights, kind="stable")[:limit]
        if with_labels:
            return [(int(t), float(weights[t]), labels[t]) for t in order]
        return [(int(t), float(weights[t])) for t in order]

    if single:
        return _rank(_col(found[0][1]))
    if per_term:
        return {t: _rank(_col(j)) for t, j in found}
    # Pool the terms: rank topics by their summed (per-term normalized, if asked)
    # weight over the queried terms.
    pooled = np.sum([_col(j) for _, j in found], axis=0)
    return _rank(pooled)



# ---------------------------------------------------------------------------
# topicCorr: topic-correlation network
# ---------------------------------------------------------------------------

@dataclass
class TopicCorrelation:
    cor: np.ndarray
    adjacency: np.ndarray
    edges: list[tuple[int, int, float]] = field(default_factory=list)



def topic_correlation(doc_topic, *, threshold=0.05):
    """Topic-correlation network (≈ stm's ``topicCorr`` "simple" method).

    Correlates topic proportions across documents; topic pairs whose correlation
    exceeds ``threshold`` become network edges. Returns a
    :class:`TopicCorrelation` with the correlation matrix, a 0/1 adjacency
    matrix (zero diagonal), and the edge list.

    This is the raw across-document theta correlation, matching ``stm``'s
    ``topicCorr`` default ("simple") method. Raw theta correlation is
    compositionally biased (the simplex constraint induces spurious negative
    correlation); for the closure-corrected alternatives use
    ``viz.topic_correlation(model, method="clr")`` (the viz layer's default) or
    ``method="partial"``/``"eta"``.

    `doc_topic` is a fitted model (uses its ``doc_topic``) or a ``(D, K)`` array.
    """
    theta = _as_doc_topic(doc_topic)
    cor = np.corrcoef(theta.T)
    cor = np.nan_to_num(cor)
    K = cor.shape[0]
    adj = (cor > threshold).astype(int)
    np.fill_diagonal(adj, 0)
    edges = [
        (i, j, float(cor[i, j]))
        for i in range(K)
        for j in range(i + 1, K)
        if cor[i, j] > threshold
    ]
    return TopicCorrelation(cor=cor, adjacency=adj, edges=edges)



# ---------------------------------------------------------------------------
# findThoughts: representative documents per topic
# ---------------------------------------------------------------------------

def _thoughts_theta(obj):
    """The per-document topic rows to rank exemplars by. SITS's ``doc_topic`` gives
    every turn of a segment the same row, so its exemplars rank by ``turn_topic``
    (each turn's own mix) instead."""
    if not hasattr(obj, "shape") and hasattr(obj, "turn_topic"):
        return np.asarray(obj.turn_topic, dtype=np.float64)
    return _as_doc_topic(obj)


def find_thoughts(doc_topic, texts=None, *, topic, n=3):
    """The `n` documents most associated with `topic` (≈ stm's ``findThoughts``).

    Returns a list of ``(doc_index, proportion, text)`` sorted by descending
    topic proportion; ``text`` is ``None`` when ``texts`` is not supplied.

    `doc_topic` is a fitted model (uses its ``doc_topic``; for SITS, its
    ``turn_topic``) or a ``(D, K)`` array.
    `texts` is a sequence of the documents' texts, or a :class:`~tbci.Corpus`.
    A Corpus only retains tokens, so its ``text`` field comes back as the
    space-joined *processed* tokens (lowercased, stopword-stripped), not the
    original prose; to read the raw documents, pass your original text sequence
    indexed by ``corpus.kept_indices`` (pruning may have dropped some rows).
    """
    theta = _thoughts_theta(doc_topic)
    # Accept a Corpus for `texts` (recover its token lists), so the natural
    # find_thoughts(model, corpus, topic=...) call works instead of raising an
    # opaque "not subscriptable" error. Join the tokens back into a display string
    # so the returned `text` is a string for every input type, matching
    # find_thoughts_html and the list-of-strings path (#717).
    if texts is not None and hasattr(texts, "documents") and callable(getattr(texts, "documents")):
        texts = [" ".join(d) for d in texts.documents()]
    if topic < 0 or topic >= theta.shape[1]:
        raise ValueError(f"topic {topic} out of range (num_topics={theta.shape[1]})")
    if texts is not None and len(texts) != theta.shape[0]:
        raise ValueError(
            f"texts has {len(texts)} entries but doc_topic has {theta.shape[0]} "
            "rows; pass texts aligned to the kept documents (corpus.kept_indices), "
            "not the original documents — pruning may have dropped some."
        )
    col = theta[:, topic]
    # argpartition for the top-n (O(D)) then sort just those n, rather than a full
    # O(D log D) argsort of every document.
    n_eff = min(n, col.shape[0])
    part = np.argpartition(col, -n_eff)[-n_eff:]
    idx = part[np.argsort(col[part])[::-1]]
    out = []
    for i in idx:
        text = texts[i] if texts is not None else None
        out.append((int(i), float(theta[i, topic]), text))
    return out





# ---------------------------------------------------------------------------
# LDAvis relevance + pyLDAvis export
# ---------------------------------------------------------------------------

def relevance(topic_word, vocabulary=None, *, topic=None, lam=0.6, n=10, term_frequency=None):
    """LDAvis *relevance* of words to topics (Sievert & Shirley 2014):

    ``relevance(w | t) = λ·log p(w|t) + (1-λ)·log[p(w|t) / p(w)]``

    λ=1 ranks by probability; λ=0 by lift (exclusivity); the LDAvis default 0.6
    balances them. ``p(w)`` is the corpus word marginal — pass ``term_frequency``
    (word counts in `vocabulary` order) for the empirical marginal, else the
    topic-averaged φ is used. Returns ``(word, relevance)`` lists per topic, or
    for one ``topic``.

    `topic_word` is a fitted model (uses its ``topic_word`` and ``vocabulary``)
    or a ``(K, V)`` array, in which case pass ``vocabulary``.
    """
    vocabulary = _vocabulary_of(topic_word, vocabulary)
    phi = _as_topic_word(topic_word)
    k, _ = phi.shape
    if term_frequency is not None:
        tf = np.asarray(term_frequency, dtype=np.float64)
        pw = tf / tf.sum()
    else:
        pw = phi.mean(axis=0)
    pw = np.clip(pw, 1e-12, None)
    log_phi = np.log(np.clip(phi, 1e-12, None))
    rel = lam * log_phi + (1.0 - lam) * (log_phi - np.log(pw))  # (K, V)

    def top(t):
        idx = np.argsort(rel[t])[::-1][:n]
        return [(vocabulary[i], float(rel[t, i])) for i in idx]

    if topic is not None:
        if topic < 0 or topic >= k:
            raise ValueError(f"topic {topic} out of range (num_topics={k})")
        return top(topic)
    return [top(t) for t in range(k)]



@dataclass
class PyLDAvisInputs:
    """The five arrays ``pyLDAvis.prepare`` needs, for when pyLDAvis is not
    installed. ``pyLDAvis.prepare(*inputs.unpack())`` reconstructs the view."""

    topic_term_dists: np.ndarray
    doc_topic_dists: np.ndarray
    doc_lengths: np.ndarray
    vocab: list
    term_frequency: np.ndarray

    def unpack(self):
        return (self.topic_term_dists, self.doc_topic_dists, self.doc_lengths,
                self.vocab, self.term_frequency)



def prepare_pyldavis(model, docs, **kwargs):
    """Build the LDAvis intertopic-distance visualization for a fitted model.

    `docs` are the tokenized training documents (``list[list[str]]``), used for
    document lengths and term frequencies. If ``pyLDAvis`` is installed this
    returns its ``PreparedData`` (pass to ``pyLDAvis.display`` / ``save_html``);
    otherwise it returns a :class:`PyLDAvisInputs` you can feed to
    ``pyLDAvis.prepare`` later. Extra ``kwargs`` go to ``pyLDAvis.prepare``
    (e.g. ``sort_topics=False``).
    """
    # Accept a Corpus directly (recover its token lists), so a corpus built via
    # from_dataframe does not need re-tokenizing from the original text.
    if hasattr(docs, "documents") and callable(getattr(docs, "documents")):
        docs = docs.documents()
    phi = np.asarray(model.topic_word, dtype=np.float64)
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    vocab = list(model.vocabulary)
    if len(docs) != theta.shape[0]:
        raise ValueError(
            f"docs has {len(docs)} entries but doc_topic has {theta.shape[0]} rows; "
            "pass the same documents used to fit the model"
        )
    vindex = {w: i for i, w in enumerate(vocab)}
    tf = np.zeros(len(vocab))
    doc_lengths = np.zeros(len(docs), dtype=np.int64)
    for d, doc in enumerate(docs):
        for w in doc:
            i = vindex.get(w)
            if i is not None:
                tf[i] += 1.0
                doc_lengths[d] += 1
    inputs = PyLDAvisInputs(phi, theta, doc_lengths, vocab, tf)
    try:
        import pyLDAvis
    except ImportError:
        return inputs
    return pyLDAvis.prepare(phi, theta, doc_lengths, vocab, tf, **kwargs)



# ---------------------------------------------------------------------------
# Qualitative validation: highlighted close-reading export
# ---------------------------------------------------------------------------

def find_thoughts_html(
    model,
    texts,
    *,
    topics=None,
    n_docs=3,
    n_words=8,
    max_chars=400,
    markdown=False,
):
    """Render each topic's most representative documents for close reading, with
    the topic's top words **highlighted** in the document text.

    Distant reading (top words) is only half of topic validation; the other half
    is reading the actual documents a topic loads on. This builds a self-contained
    HTML snippet (or Markdown) you can ``display`` in a notebook: per topic, its
    top words followed by its `n_docs` highest-θ documents, each truncated to
    ``max_chars`` with the topic's words marked.

    `model` is any fitted model exposing ``topic_word``, ``doc_topic`` and
    ``vocabulary``; `texts` are the original document strings, aligned to the
    rows of ``doc_topic``. A :class:`~tbci.Corpus` is also accepted, in which
    case its tokenized documents are joined back into text for display. Returns a
    string (HTML unless ``markdown=True``).
    """
    phi = _as_topic_word(model)
    theta = _thoughts_theta(model)
    vocab = list(model.vocabulary)
    # Accept a Corpus for `texts`: use its tokenized documents (joined for the
    # highlighter) rather than crashing on the natural (model, corpus) call (#717).
    if hasattr(texts, "documents") and callable(getattr(texts, "documents")):
        texts = [" ".join(d) for d in texts.documents()]
    if len(texts) != theta.shape[0]:
        raise ValueError("texts must be aligned with the model's documents")
    K = phi.shape[0]
    topics = range(K) if topics is None else topics

    blocks = []
    for t in topics:
        top_ids = np.argsort(phi[t])[::-1][:n_words]
        words = [vocab[i] for i in top_ids]
        docs = np.argsort(theta[:, t])[::-1][:n_docs]
        if markdown:
            blocks.append(_thoughts_md(t, words, docs, theta, texts, max_chars))
        else:
            blocks.append(_thoughts_html(t, words, docs, theta, texts, max_chars))
    if markdown:
        return "\n\n".join(blocks)
    return "<div class=\"tt-thoughts\">\n" + "\n".join(blocks) + "\n</div>"



def _keyword_pattern(words):
    # Match the readable surface form of each top word (phrase tokens use "_").
    surfaces = sorted({w.replace("_", " ") for w in words}, key=len, reverse=True)
    surfaces = [re.escape(s) for s in surfaces if s]
    if not surfaces:
        return None
    return re.compile(r"\b(" + "|".join(surfaces) + r")\b", re.IGNORECASE)



def _truncate(text, max_chars):
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut + " …"



def _thoughts_html(t, words, docs, theta, texts, max_chars):
    pat = _keyword_pattern(words)
    head = (f"<h4>Topic {t}</h4>\n<p><em>"
            + ", ".join(_html.escape(w.replace('_', ' ')) for w in words)
            + "</em></p>\n<ul>")
    items = []
    for d in docs:
        body = _html.escape(_truncate(str(texts[d]), max_chars))
        if pat is not None:
            body = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", body)
        items.append(f"<li><small>doc {int(d)} (θ={theta[d, t]:.2f})</small><br>{body}</li>")
    return head + "\n" + "\n".join(items) + "\n</ul>"



def _thoughts_md(t, words, docs, theta, texts, max_chars):
    pat = _keyword_pattern(words)
    lines = [f"### Topic {t}",
             "*" + ", ".join(w.replace("_", " ") for w in words) + "*", ""]
    for d in docs:
        body = _truncate(str(texts[d]), max_chars)
        if pat is not None:
            body = pat.sub(lambda m: f"**{m.group(0)}**", body)
        lines.append(f"- **doc {int(d)}** (θ={theta[d, t]:.2f}): {body}")
    return "\n".join(lines)


def __dir__():
    """Show only the public workflow surface in tab-completion (#757), hiding the
    module's own imports (np, re, dataclass, ...)."""
    return sorted(__all__)


@dataclass
class TopicEffect:
    """OLS of one topic's proportion on the covariates.

    ``coef``/``se``/``z``/``ci_low``/``ci_high``/``pvalue`` are aligned to
    ``feature_names`` **positionally**. With ``add_intercept=True`` (the
    :func:`~tbci.effects.estimate_effect` default) ``feature_names[0]`` is ``"intercept"``,
    so ``coef[0]`` is the baseline constant, *not* your covariate — a common way to
    accidentally report the wrong number. Prefer name-keyed access
    (:meth:`effect_of`, :attr:`by_feature`, :meth:`to_frame`) over positional
    indexing.
    """

    topic: int
    feature_names: list[str]
    coef: np.ndarray
    se: np.ndarray
    z: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    r_squared: float
    vcov: np.ndarray = None  # full (p, p) coefficient covariance (Rubin-pooled)
    varcomp: dict = None  # random-effect variance components (sd), when random= is set
    reliable: bool = True
    message: str = ""

    @property
    def pvalue(self) -> np.ndarray:
        """Two-sided normal p-value per feature, from the Wald statistic ``z``.

        ``P(|Z| > |z|) = erfc(|z| / sqrt(2))``; ``nan`` only where ``z`` is ``nan``
        (e.g. an unreliable bootstrap SE). An infinite ``z`` (a nonzero coefficient
        with a zero SE) gives ``0.0``, consistent with the formula. Aligned to
        :attr:`feature_names`."""
        import math

        z = np.atleast_1d(np.asarray(self.z, dtype=float))
        out = np.full(z.shape, np.nan)
        valid = ~np.isnan(z)  # inf is valid -> erfc(inf)=0.0; only nan stays nan
        out[valid] = [math.erfc(abs(v) / math.sqrt(2.0)) for v in z[valid]]
        return out.reshape(np.shape(self.z))

    def effect_of(self, feature: str) -> dict:
        """Named-feature accessor: the row for ``feature`` as a dict of ``coef``,
        ``se``, ``z``, ``ci_low``, ``ci_high``, ``pvalue``. Raises ``KeyError`` with
        the available names if ``feature`` is not a covariate, or ``ValueError`` if
        the name is not unique (ambiguous) — the safe alternative to guessing a
        positional index (see the class note on the intercept)."""
        names = list(self.feature_names)
        if feature not in names:
            raise KeyError(
                f"{feature!r} is not a covariate of this effect; available: {names}"
            )
        if names.count(feature) > 1:
            raise ValueError(
                f"{feature!r} appears {names.count(feature)} times in feature_names, "
                "so named access is ambiguous; read the row positionally via "
                ".coef/.se/... or .to_frame() instead."
            )
        j = names.index(feature)
        coef = np.atleast_1d(self.coef)
        se = np.atleast_1d(self.se)
        ci_low = np.atleast_1d(self.ci_low)
        ci_high = np.atleast_1d(self.ci_high)
        pval = np.atleast_1d(self.pvalue)
        return {
            "coef": float(coef[j]),
            "se": float(se[j]),
            "z": float(np.atleast_1d(self.z)[j]),
            "ci_low": float(ci_low[j]),
            "ci_high": float(ci_high[j]),
            "pvalue": float(pval[j]),
        }

    @property
    def by_feature(self) -> dict:
        """``{feature_name: effect_of(name)}`` — every covariate keyed by name, so a
        result reads without positional indexing."""
        return {name: self.effect_of(name) for name in self.feature_names}

    def as_dict(self) -> dict:
        pval = self.pvalue
        return {
            "topic": self.topic,
            **{
                f"{name}": {
                    "coef": float(self.coef[j]),
                    "se": float(self.se[j]),
                    "z": float(self.z[j]),
                    "pvalue": float(pval[j]),
                    "ci": (float(self.ci_low[j]), float(self.ci_high[j])),
                }
                for j, name in enumerate(self.feature_names)
            },
            "r_squared": self.r_squared,
        }

    def to_frame(self):
        """Return a tidy pandas DataFrame, one row per feature.

        Columns are ``topic``, ``feature``, ``coef``, ``se``, ``z``, ``pvalue``,
        ``ci_low``, ``ci_high``, and ``r_squared`` (the topic's value, repeated).
        The named ``feature`` column is the safe way to read a specific covariate's
        effect — an ``intercept`` row is present when ``add_intercept=True``. Because
        the ``topic`` column is included, concatenating the frames from a whole
        :func:`estimate_effect` call gives one row per (topic, feature)::

            import pandas as pd
            effects = tbci.effects.estimate_effect(model, X, feature_names=names)
            table = pd.concat([e.to_frame() for e in effects], ignore_index=True)
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "topic": self.topic,
                "feature": list(self.feature_names),
                "coef": np.asarray(self.coef, dtype=float),
                "se": np.asarray(self.se, dtype=float),
                "z": np.asarray(self.z, dtype=float),
                "pvalue": np.asarray(self.pvalue, dtype=float),
                "ci_low": np.asarray(self.ci_low, dtype=float),
                "ci_high": np.asarray(self.ci_high, dtype=float),
                "r_squared": self.r_squared,
            }
        )


class EffectList(list):
    """The result of :func:`estimate_effect`: a ``list`` of per-topic
    :class:`TopicEffect` objects, one per topic.

    It *is* a plain ``list`` (index it, iterate it, ``len()`` it), with one
    convenience the siblings :func:`search_k` / :func:`topic_table` /
    :func:`bootstrap_stability` also give: a container-level :meth:`to_frame`, so
    ``estimate_effect(...).to_frame()`` works without the
    ``pd.concat([e.to_frame() for e in effects])`` boilerplate.

    Use :meth:`to_frame`, not ``pandas.DataFrame(effects)``: the two differ here.
    :meth:`to_frame` gives the tidy long table (one row per topic-feature, named
    columns); ``pandas.DataFrame(effects)`` would build a wide frame of raw
    :class:`TopicEffect` fields (array-valued cells, internal attributes). Unlike
    :func:`topic_table`, whose result hands straight to ``pandas.DataFrame``, an
    ``EffectList`` does not.
    """

    def to_frame(self):
        """One tidy pandas DataFrame for the whole call, one row per
        (topic, feature).

        Concatenates every :meth:`TopicEffect.to_frame`, so the columns are
        ``topic``, ``feature``, ``coef``, ``se``, ``z``, ``pvalue``, ``ci_low``,
        ``ci_high``, ``r_squared`` (see :meth:`TopicEffect.to_frame`). Returns an
        empty DataFrame when there are no effects.
        """
        import pandas as pd

        if not self:
            return pd.DataFrame()
        return pd.concat([e.to_frame() for e in self], ignore_index=True)

    def __repr__(self) -> str:
        if not self:
            return "EffectList([])"
        nfeat = len(getattr(self[0], "feature_names", []) or [])
        return (f"EffectList: {len(self)} topics × {nfeat} features; "
                ".to_frame() for the tidy table")


def _coerce_design(X, feature_names):
    """Coerce a design-matrix argument to a float64 ``(n, p)`` array.

    Accepts a numpy array (any numeric dtype), a numeric pandas/Polars
    DataFrame or Series, or a list of number rows — so callers no longer have to
    pre-cast with ``.to_numpy(float)``. A 1-D input becomes an ``(n, 1)`` column.
    When ``feature_names`` is not given and the input is a DataFrame, the column
    labels are used as feature names. A non-numeric column (strings, a pandas
    ``Categorical``) raises a directive error pointing at
    :func:`tbci.design.design_matrix` / :func:`tbci.design.one_hot` rather than surfacing a
    cryptic numpy cast failure.

    Returns ``(X_float64, names_or_None)``.
    """
    inferred = None
    if hasattr(X, "select_dtypes"):  # pandas DataFrame
        bad = [str(c) for c in X.select_dtypes(exclude="number").columns]
        if bad:
            raise ValueError(
                f"covariate column(s) {bad} are non-numeric and cannot be cast to "
                "float. Encode categorical covariates first with "
                "tbci.design.design_matrix(formula, data) or tbci.design.one_hot(...), then "
                "pass the resulting numeric matrix."
            )
        inferred = [str(c) for c in X.columns]
    elif hasattr(X, "name") and hasattr(X, "to_numpy") and getattr(X, "ndim", None) == 1:
        # pandas/Polars Series: a single named covariate column.
        inferred = [str(X.name)] if X.name is not None else None

    try:
        arr = np.asarray(X, dtype=np.float64)
    except (ValueError, TypeError) as e:
        raise ValueError(
            "could not convert the covariates to a float64 matrix; encode "
            "categorical covariates with tbci.design.design_matrix / tbci.design.one_hot "
            f"first (numpy: {e})"
        ) from e
    if arr.ndim == 1:
        arr = arr[:, None]
    names = list(feature_names) if feature_names is not None else inferred
    return arr, names


@dataclass
class ResidualCheck:
    """Result of :func:`check_residuals`: multinomial residual dispersion."""

    dispersion: float
    pvalue: float
    df: float


def _gammq(a, x):
    """Regularized upper incomplete gamma Q(a, x) (Numerical Recipes)."""
    import math
    if x < 0 or a <= 0:
        return float("nan")
    if x == 0.0:
        return 1.0  # Q(a, 0) = 1
    if x < a + 1.0:  # series for the lower P, then complement
        ap = a
        s = 1.0 / a
        d = s
        for _ in range(500):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    # continued fraction for the upper Q
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _chisq_sf(x, df):
    """Upper-tail (survival) probability of a chi-square with `df` df."""
    if df <= 0:
        return float("nan")
    return _gammq(df / 2.0, x / 2.0)


def check_residuals(model, docs, *, tol=0.01):
    """Residual-dispersion test for whether K is too small (Taddy 2012), a faithful
    port of R ``stm``'s ``checkResiduals``.

    Under a correctly specified model the multinomial residuals have dispersion
    ``σ² = 1``. A dispersion well above 1 (small p-value) is evidence the latent
    topics cannot absorb the overdispersion — i.e. K is too low. Run it alongside
    :func:`search_k`. `docs` are the tokenized training documents aligned to
    ``model.doc_topic``'s rows.

    Returns a :class:`ResidualCheck` with ``dispersion`` (σ²), ``pvalue`` (χ²
    test of σ²=1 vs σ²>1), and ``df``.

    The dispersion, ``df``, and χ² statistic come from the shared ``tbci-core``
    ``inspect::residual_dispersion`` implementation (the same port faSTM and the
    Stata plugin consume), so every host reports one stm-faithful number. Only the
    upper-tail χ² p-value is formed here.
    """
    from ._tbci import inspect_residual_dispersion

    phi = np.asarray(model.topic_word, dtype=np.float64)
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    vocab = list(model.vocabulary)
    n = theta.shape[0]
    if len(docs) != n:
        raise ValueError(
            f"docs has {len(docs)} entries but doc_topic has {n} rows; "
            "pass the same documents used to fit the model"
        )
    vindex = {w: i for i, w in enumerate(vocab)}
    docs_ids = [
        [vindex[w] for w in doc if w in vindex] for doc in docs
    ]

    dispersion, df, _n_params, statistic, _nhat = inspect_residual_dispersion(
        phi.tolist(), theta.tolist(), docs_ids, float(tol)
    )
    pvalue = _chisq_sf(statistic, df) if df > 0 else float("nan")
    return ResidualCheck(dispersion=float(dispersion), pvalue=float(pvalue), df=float(df))


class AlignmentResult(list):
    """Result of cross-model topic alignment.

    Behaves as a list of ``(topic_a, topic_b, distance)`` tuples for backward
    compatibility, but exposes additional attributes for advanced analysis:
    - ``matches``: List of 1-to-1 matched pairs ``(topic_a, topic_b, similarity)`` — the
      Hungarian assignment restricted to pairs that clear ``threshold``.
    - ``splits``: Dictionary mapping ``topic_a -> list of (topic_b, similarity)``
    - ``merges``: Dictionary mapping ``topic_b -> list of (topic_a, similarity)``
    - ``unaligned_a``: List of unmatched topics in Model A
    - ``unaligned_b``: List of unmatched topics in Model B
    - ``similarity_matrix``: Raw pairwise similarity matrix of shape ``(K_A, K_B)``

    ``splits``/``merges`` are a background-relative overlay on the match/unaligned
    partition (issue #642), so a topic that has an extra close partner appears in both
    ``matches`` (or ``unaligned``) and ``splits``/``merges``. Comparing a fit with
    itself yields K matches and no splits/merges for any model whose topics are
    distinct — including correlated-topic families (STM/CTM) whose off-diagonal
    similarities are high. (Two *identical* topics are genuinely interchangeable, so a
    self-alignment of a model that contains exact-duplicate topics reports them as a
    split/merge — an honest signal that the topics cannot be told apart.)
    """
    def __init__(
        self,
        pairs,
        *,
        matches,
        splits,
        merges,
        unaligned_a,
        unaligned_b,
        similarity_matrix,
    ):
        super().__init__(pairs)
        self.matches = matches
        self.splits = splits
        self.merges = merges
        self.unaligned_a = unaligned_a
        self.unaligned_b = unaligned_b
        self.similarity_matrix = similarity_matrix

    def __repr__(self):
        return (
            f"AlignmentResult(matches={len(self.matches)}, "
            f"splits={len(self.splits)}, merges={len(self.merges)}, "
            f"unaligned_a={len(self.unaligned_a)}, unaligned_b={len(self.unaligned_b)})"
        )


def _align_topics_by_documents(a, b, *, threshold=0.3) -> AlignmentResult:
    """Align two fits' topics by the documents that load on them: the cross-fit
    similarity is the correlation between each pair of document-topic columns, then
    Hungarian-matched with the same split/merge overlay as the word-space path.
    Both fits must have been trained on the same documents in the same order.
    """
    for name, obj in (("a", a), ("b", b)):
        if not isinstance(obj, np.ndarray) and getattr(obj, "doc_topic", None) is None:
            raise ValueError(
                "document-based alignment needs live fitted models with a "
                f"document-topic matrix; {name} has none (manifests store only top "
                "words, so pass by='words')"
            )
    ta = np.asarray(_as_doc_topic(a), dtype=np.float64)  # (D, Ka)
    tb = np.asarray(_as_doc_topic(b), dtype=np.float64)  # (D, Kb)
    if not (np.isfinite(ta).all() and np.isfinite(tb).all()):
        raise ValueError(
            "document-topic matrix has non-finite values; cannot align by documents "
            "(a non-converged or unstable fit can carry NaN theta)"
        )
    if ta.shape[0] != tb.shape[0]:
        raise ValueError(
            "document-based alignment needs both fits on the same documents in the "
            f"same order (got {ta.shape[0]} vs {tb.shape[0]} documents)"
        )
    # Each topic's feature vector is its column of theta (its loading over documents),
    # centered so the similarity is the correlation across documents rather than a
    # mean-dominated cosine (raw non-negative theta columns sit near 1 for every pair,
    # which would make the match threshold and split/merge overlay inert). This is the
    # document-topic-column correlation the topic-stability literature uses.
    fa = ta.T - ta.T.mean(axis=1, keepdims=True)  # (Ka, D)
    fb = tb.T - tb.T.mean(axis=1, keepdims=True)  # (Kb, D)
    an = fa / np.clip(np.linalg.norm(fa, axis=1, keepdims=True), 1e-12, None)
    bn = fb / np.clip(np.linalg.norm(fb, axis=1, keepdims=True), 1e-12, None)
    similarity_matrix = np.clip(an @ bn.T, 0.0, 1.0)
    legacy_pairs = [
        (i, j, float(1.0 - similarity_matrix[i, j]))
        for (i, j) in _hungarian(1.0 - similarity_matrix)
    ]
    hungarian_pairs = [(i, j) for (i, j, _d) in legacy_pairs]
    matches, splits, merges, unaligned_a, unaligned_b = _classify_alignment(
        similarity_matrix, hungarian_pairs, threshold
    )
    return AlignmentResult(
        legacy_pairs,
        matches=matches,
        splits=splits,
        merges=merges,
        unaligned_a=unaligned_a,
        unaligned_b=unaligned_b,
        similarity_matrix=similarity_matrix,
    )


def align_topics(
    a,
    b,
    *,
    by="words",
    metric="cosine",
    threshold=0.3,
    depth=50,
    p=0.9,
    word_embeddings=None,
) -> AlignmentResult:
    """Match the topics of two fits one-to-one by minimal total distance
    (Hungarian on the cross-fit distance matrix). Use it to compare
    runs across seeds, across K, or train vs. resample.

    `by` chooses the space the topics are matched in:

    - ``"words"`` (default): match by each topic's **word** distribution, so two
      topics align when they use the same vocabulary. `a`, `b` are fitted models or
      K×V topic-word arrays (same vocabulary order, or automatically intersected if
      `.vocabulary` is available), and `metric` selects the word-space distance.
    - ``"documents"``: match by each topic's **document** loading, so two topics
      align when the same documents load on them, even if their top words differ.
      This requires both fits to have been trained on the *same documents in the
      same order*; the similarity is the correlation between the two topics' columns
      of the document-topic matrix (each column centered across documents, so a shared
      baseline prevalence does not inflate the match; `metric` is ignored). Complements
      :func:`tbci.agreement`, which scores the two fits' hard document partitions
      as a whole (ARI/NMI) rather than topic-by-topic.

    `metric` (word space only) is ``"cosine"``, ``"js"`` (Jensen-Shannon), ``"rbo"``
    (Rank-biased overlap), or ``"emd"``/``"ot"`` (Earth Mover's Distance). In every
    space the tuple carries a **distance** (``1 - similarity``), while
    ``similarity_matrix`` holds the **similarity**; lower tuple values are closer.
    Returns an `AlignmentResult` object which behaves as a list of ``(topic_a, topic_b, distance)``
    tuples sorted by ``topic_a``, but exposes additional attributes: ``matches``, ``splits``,
    ``merges``, ``unaligned_a``, ``unaligned_b``, and ``similarity_matrix``.

    ``matches`` is the Hungarian assignment restricted to pairs above ``threshold``;
    ``splits``/``merges`` are a background-relative overlay calibrated to the fit's own
    cross-topic similarity, so ``align_topics(tw, tw)`` returns K matches and no
    splits/merges for any model with distinct topics — including correlated-topic
    families (STM/CTM) whose off-diagonal cosines are high (issue #642); exact-duplicate
    topics are the honest exception (they report as a split/merge, being interchangeable).
    ``threshold`` sets the one-to-one match cut; the split/merge overlay self-calibrates
    and does not depend on it.
    """
    from . import effects as _effects

    if by == "documents":
        return _align_topics_by_documents(a, b, threshold=threshold)
    if by != "words":
        raise ValueError(f"by must be 'words' or 'documents', got {by!r}")

    A = _as_topic_word(a)
    B = _as_topic_word(b)

    vocab_a = getattr(a, "vocabulary", None)
    vocab_b = getattr(b, "vocabulary", None)

    # 1. Align vocabularies if available
    if vocab_a is not None and vocab_b is not None:
        vocab_a = list(vocab_a)
        vocab_b = list(vocab_b)
        common_vocab = sorted(list(set(vocab_a).intersection(set(vocab_b))))
        if len(common_vocab) == 0:
            raise ValueError("The two fits share no common vocabulary terms.")
        
        idx_map_a = {w: i for i, w in enumerate(vocab_a)}
        idx_map_b = {w: i for i, w in enumerate(vocab_b)}
        
        idx_a = [idx_map_a[w] for w in common_vocab]
        idx_b = [idx_map_b[w] for w in common_vocab]
        
        A_proj = A[:, idx_a]
        B_proj = B[:, idx_b]
        
        A = A_proj / np.clip(A_proj.sum(axis=1, keepdims=True), 1e-12, None)
        B = B_proj / np.clip(B_proj.sum(axis=1, keepdims=True), 1e-12, None)
    else:
        if A.shape[1] != B.shape[1]:
            raise ValueError("the two fits must share a vocabulary (same V)")
        common_vocab = [str(i) for i in range(A.shape[1])]

    # Normalize word_embeddings to a matrix aligned to common_vocab
    embeddings_matrix = None
    if word_embeddings is not None:
        if isinstance(word_embeddings, dict):
            first_val = next(iter(word_embeddings.values()))
            dim = len(first_val) if hasattr(first_val, "__len__") else 1
            embeddings_matrix = np.zeros((len(common_vocab), dim))
            for i, w in enumerate(common_vocab):
                if w in word_embeddings:
                    embeddings_matrix[i] = word_embeddings[w]
        elif isinstance(word_embeddings, np.ndarray) or hasattr(word_embeddings, "__len__"):
            word_embeddings = np.asarray(word_embeddings)
            if word_embeddings.shape[0] == len(vocab_a) if vocab_a else False:
                idx_map_a = {w: i for i, w in enumerate(vocab_a)}
                idx_a = [idx_map_a[w] for w in common_vocab]
                embeddings_matrix = word_embeddings[idx_a]
            elif word_embeddings.shape[0] == len(vocab_b) if vocab_b else False:
                idx_map_b = {w: i for i, w in enumerate(vocab_b)}
                idx_b = [idx_map_b[w] for w in common_vocab]
                embeddings_matrix = word_embeddings[idx_b]
            elif word_embeddings.shape[0] == len(common_vocab):
                embeddings_matrix = word_embeddings
            else:
                raise ValueError(
                    f"word_embeddings shape {word_embeddings.shape} is not compatible with vocabulary size."
                )

    # 2. Get top word indices (descending order of probability)
    top_indices_a = [np.argsort(A[i])[::-1] for i in range(A.shape[0])]
    top_indices_b = [np.argsort(B[j])[::-1] for j in range(B.shape[0])]

    words_a = [[common_vocab[idx] for idx in top_indices_a[i]] for i in range(A.shape[0])]
    words_b = [[common_vocab[idx] for idx in top_indices_b[j]] for j in range(B.shape[0])]

    # 3. Calculate similarity matrix
    if metric == "cosine":
        an = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-12, None)
        bn = B / np.clip(np.linalg.norm(B, axis=1, keepdims=True), 1e-12, None)
        similarity_matrix = an @ bn.T
    elif metric == "js":
        dist = np.zeros((A.shape[0], B.shape[0]))
        for i in range(A.shape[0]):
            pi = A[i]
            for j in range(B.shape[0]):
                qj = B[j]
                mm = 0.5 * (pi + qj)
                dist[i, j] = 0.5 * _kl(pi, mm) + 0.5 * _kl(qj, mm)
        similarity_matrix = np.clip(1.0 - dist, 0.0, 1.0)
    elif metric == "rbo":
        similarity_matrix = np.zeros((A.shape[0], B.shape[0]))
        for i in range(A.shape[0]):
            for j in range(B.shape[0]):
                similarity_matrix[i, j] = _rbo(words_a[i], words_b[j], p, depth)
    elif metric in ("emd", "ot"):
        similarity_matrix = np.zeros((A.shape[0], B.shape[0]))
        for i in range(A.shape[0]):
            for j in range(B.shape[0]):
                similarity_matrix[i, j] = _emd_similarity(
                    A[i], B[j], top_indices_a[i], top_indices_b[j],
                    embeddings_matrix, depth
                )
    else:
        raise ValueError("metric must be 'cosine', 'js', 'rbo', or 'emd'/'ot'")

    # 4. Generate legacy pairs (Hungarian matching)
    legacy_pairs = []
    for i, j in _hungarian(1.0 - similarity_matrix):
        if metric == "js":
            legacy_dist = float(dist[i, j])
        else:
            legacy_dist = float(1.0 - similarity_matrix[i, j])
        legacy_pairs.append((i, j, legacy_dist))

    # 5. Hungarian-anchored classification (issue #642). Matches are the Hungarian
    #    1-to-1 pairs above threshold; splits/merges are a background-relative overlay
    #    that stays empty on a correlated-topic self-alignment. The old fixed-threshold
    #    adjacency mislabelled correlated models (STM/CTM) as near-total splits/merges.
    hungarian_pairs = [(i, j) for (i, j, _d) in legacy_pairs]
    matches, splits, merges, unaligned_a, unaligned_b = _classify_alignment(
        similarity_matrix, hungarian_pairs, threshold
    )

    return AlignmentResult(
        legacy_pairs,
        matches=matches,
        splits=splits,
        merges=merges,
        unaligned_a=unaligned_a,
        unaligned_b=unaligned_b,
        similarity_matrix=similarity_matrix,
    )


def topic_stability(runs, *, num_topics=None, k=None, seeds=None, model_factory=None,
                    topn=10, metric="cosine", per_topic=False, fit_kwargs=None,
                    **extra_fit_kwargs):
    """Term-centric stability of topics across multiple fits (Greene, O'Callaghan
    & Cunningham 2014): a "how robust is this K?" score.

    Two call shapes:

    - **From fitted runs** (the base form): ``runs`` is a list of fitted models
      or topic-word arrays over the *same* vocabulary (e.g. fits at different
      seeds, or on bootstrap resamples). You control exactly what is compared.
    - **From a corpus** (the convenience overload, matching
      :func:`bootstrap_stability`'s ``docs`` + ``num_topics`` convention): pass
      the corpus as ``runs`` together with ``num_topics=`` (``k=`` is accepted as
      an alias, matching :func:`bootstrap_stability`) and/or ``seeds=``, and it
      fits one model per seed for you (``LDA(num_topics=k, seed=s)`` by default, or
      your ``model_factory``) before scoring. ``seeds`` defaults to ``range(5)``;
      extra keywords / ``fit_kwargs=`` forward to each ``fit``.

    Either way, each later run's topics are matched to the first run's, and
    stability is the mean Jaccard overlap of their top-`topn` words. Returns a
    float in ``[0, 1]``; higher means more reproducible topics. Pass
    ``per_topic=True`` for the per-topic vector instead — one matched-Jaccard mean
    per reference topic (index-aligned to ``runs[0]``), so you can see *which*
    topics are fragile rather than only the corpus-wide average (#775 T3.3).

    If every run is bit-identical to the first, a stability of 1.0 is
    meaningless — the runs never varied. This most often bites when the runs are
    the *same* deterministic fit repeated: models with a deterministic
    initialization (e.g. ``NMF``/``LSA`` with the default ``init="nndsvd"``)
    ignore ``seed``, so ``[NMF(seed=s).fit(docs) for s in range(5)]`` is five
    copies of one fit. A ``UserWarning`` is emitted in that case; refit with
    ``init="random"`` (which does respond to ``seed``) or measure stability on
    bootstrap resamples of the documents instead.
    """
    # k= is bootstrap_stability's name for the topic count; accept it here too so
    # the two robustness siblings share one convention (issue #755 follow-up).
    if k is not None:
        if num_topics is not None and int(k) != int(num_topics):
            raise ValueError(
                f"pass either k= or num_topics=, not both with different values "
                f"(k={k}, num_topics={num_topics}); they are aliases for the topic count")
        num_topics = k
    corpus_mode = (num_topics is not None or seeds is not None
                   or model_factory is not None)
    fit_kwargs = {**(fit_kwargs or {}), **extra_fit_kwargs}
    if corpus_mode:
        from ..measure.blind import LDA  # local import to avoid a cycle at module load

        # Guard the footgun of passing fitted runs *and* num_topics=/seeds= (which
        # trips corpus mode and then tries to .fit() the model list). A fitted
        # model exposes topic_word/num_topics; a corpus is a Corpus or token lists.
        if not hasattr(runs, "documents"):
            first = next(iter(runs), None)
            if first is not None and (hasattr(first, "topic_word")
                                      or hasattr(first, "num_topics")):
                raise TypeError(
                    "topic_stability got a list of fitted models together with "
                    "num_topics=/seeds=/model_factory=, which only apply to the "
                    "corpus overload. For already-fitted runs, drop those keywords: "
                    "topic_stability([m1, m2, ...]). To fit from a corpus, pass the "
                    "corpus as the first argument instead of models.")
        corpus = runs.documents() if hasattr(runs, "documents") else runs
        if model_factory is None and num_topics is None:
            raise ValueError(
                "topic_stability(corpus, ...) needs num_topics= (the topic count) "
                "or a model_factory=")
        factory = model_factory or (lambda s: LDA(num_topics=num_topics, seed=s))
        seed_list = list(range(5)) if seeds is None else list(seeds)
        if len(seed_list) < 2:
            raise ValueError("need at least two seeds to measure stability")
        runs = [factory(s).fit(corpus, **fit_kwargs) for s in seed_list]
    elif fit_kwargs:
        raise TypeError(
            "topic_stability got fit keyword(s) "
            f"{sorted(fit_kwargs)} but no num_topics=/seeds=/model_factory=, so it "
            "is in from-fitted-runs mode where the first argument must be a list of "
            "already-fitted models, not a corpus. Either pass fitted runs "
            "(topic_stability([m1, m2, ...])) or use the corpus overload "
            "(topic_stability(docs, num_topics=K, seeds=[...])).")
    else:
        corpus_hint = (
            "To measure stability from a corpus, use the overload "
            "topic_stability(docs, num_topics=K, seeds=[...]), or fit the models "
            "yourself and pass them: "
            "topic_stability([LDA(K, seed=s).fit(docs) for s in range(5)]).")
        # A Corpus passed without num_topics=/seeds= isn't corpus-mode; catch it
        # before the peek (a Corpus is not iterable) and steer to the overload.
        if hasattr(runs, "documents"):
            raise TypeError(
                "topic_stability got a Corpus but no num_topics=/seeds=, so it is "
                "in from-fitted-runs mode (the first argument must be a list of "
                f"already-fitted models). {corpus_hint}")
        # Materialize before the peek so a generator of runs isn't partly consumed
        # (next(iter(...)) would drop run 0 and silently score the rest).
        runs = list(runs)
        # Directive error for the intuitive-but-wrong topic_stability(docs) call:
        # in from-fitted-runs mode each element must be a model / topic-word array,
        # not a document (a list/tuple of tokens or ids, or a raw string).
        first = runs[0] if runs else None
        if isinstance(first, str) or (
            isinstance(first, (list, tuple))
            and (len(first) == 0
                 or isinstance(first[0], (str, int, np.integer)))
        ):
            raise TypeError(
                "topic_stability's first argument is a list of already-fitted "
                "models (or topic-word arrays), but you passed what looks like a "
                f"corpus (documents of tokens). {corpus_hint}")
    mats = [_as_topic_word(r) for r in runs]
    if len(mats) < 2:
        raise ValueError("need at least two runs to measure stability")
    ref = mats[0]
    if all(m.shape == ref.shape and np.array_equal(m, ref) for m in mats[1:]):
        warnings.warn(
            f"topic_stability: all {len(mats)} runs are identical, so the score "
            "is a trivial 1.0 that says nothing about robustness. Deterministic "
            "initializations ignore the seed (e.g. NMF/LSA with init='nndsvd'), "
            "so repeating the same fit at different seeds gives identical runs. "
            "Refit with init='random' (which responds to seed) or measure "
            "stability on bootstrap resamples of the documents.",
            UserWarning,
            stacklevel=2,
        )
    k = ref.shape[0]
    ref_top = [set(np.argsort(ref[t])[::-1][:topn]) for t in range(k)]
    # Accumulate per reference topic (i) across the other runs, so we can report a
    # per-topic vector as well as the overall mean (#775 T3.3).
    per = [[] for _ in range(k)]
    for mat in mats[1:]:
        for i, j, _ in align_topics(ref, mat, metric=metric):
            other = set(np.argsort(mat[j])[::-1][:topn])
            union = ref_top[i] | other
            per[i].append(len(ref_top[i] & other) / len(union) if union else 0.0)
    if per_topic:
        # One matched-Jaccard mean per reference topic, index-aligned to runs[0].
        return np.array([float(np.mean(s)) if s else float("nan") for s in per])
    scores = [s for topic_scores in per for s in topic_scores]
    return float(np.mean(scores)) if scores else float("nan")


_LABELS: dict[int, dict[int, str]] = {}


def _doc_topic(model) -> np.ndarray:
    return np.asarray(model.doc_topic, dtype=np.float64)


def _has_labels(model) -> bool:
    """Whether the model carries hard ``labels`` (the clustering models do)."""
    labels = getattr(model, "labels", None)
    return labels is not None and len(labels) > 0


def set_topic_labels(model, mapping: dict) -> None:
    """Store custom labels for some or all of a model's topics.

    ``mapping`` is ``{topic_id: label}``; labels merge over (and override)
    ``model.topic_names`` everywhere this module reports a topic. The store is
    keyed by ``id(model)`` rather than set on the model, since the compiled model
    classes may not allow attribute assignment.
    """
    store = _LABELS.setdefault(id(model), {})
    for topic, label in mapping.items():
        store[int(topic)] = str(label)


def topic_labels(model) -> list:
    """The effective per-topic labels: any custom labels set via
    :func:`set_topic_labels` override the model's own ``topic_names``."""
    names = list(getattr(model, "topic_names", []))
    k = int(getattr(model, "num_topics", len(names)))
    if len(names) < k:
        names = names + [f"topic_{t}" for t in range(len(names), k)]
    custom = _LABELS.get(id(model), {})
    for topic, label in custom.items():
        if 0 <= topic < len(names):
            names[topic] = label
    return names


def representative_docs(model, texts, *, topic=None, n=5):
    """The documents that load most heavily on a topic, with their text.

    Wraps :func:`tbci.inspect.find_thoughts`, returning ``texts`` for the ``n``
    highest-``doc_topic`` documents. With ``topic`` given, returns that topic's
    list; with ``topic=None`` returns ``{topic_id: [texts]}`` for every topic.
    Each list is ordered by descending topic proportion.
    """
    def docs_for(t):
        thoughts = find_thoughts(model.doc_topic, texts, topic=t, n=n)
        return [text for _, _, text in thoughts]

    if topic is not None:
        return docs_for(topic)
    k = _doc_topic(model).shape[1]
    return {t: docs_for(t) for t in range(k)}


def _top_words(model, t, n):
    """Top-``n`` words for topic ``t`` as a plain list of strings, using the
    model's ``top_words`` method when present and falling back to the raw φ row."""
    method = getattr(model, "top_words", None)
    if callable(method):
        try:
            return list(method(n, topic=t))
        except Exception as exc:
            warnings.warn(
                f"{type(model).__name__}.top_words failed ({type(exc).__name__}: "
                f"{exc}); falling back to raw topic-word rows, which drops any "
                "custom weighting (e.g. FREX) that top_words applies.",
                stacklevel=2,
            )
    phi = np.asarray(model.topic_word, dtype=np.float64)
    vocab = list(model.vocabulary)
    idx = np.argsort(phi[t])[::-1][:n]
    return [vocab[i] for i in idx]


def topics_over_time(model, timestamps, *, normalize=True) -> dict:
    """Mean topic prevalence at each distinct timestamp value.

    ``timestamps`` is one value per document. For each distinct timestamp we
    average ``doc_topic`` over the documents stamped with it, giving a topic
    prevalence trajectory you can plot directly. With ``normalize=True`` each
    row is rescaled to sum to one (so it reads as a topic share at that time).

    Returns ``{"labels": [sorted distinct timestamps], "prevalence": (T, K)
    array}``.
    """
    theta = _doc_topic(model)
    stamps = np.asarray(list(timestamps))
    if stamps.shape[0] != theta.shape[0]:
        raise ValueError("timestamps must have one value per document")
    levels = sorted(np.unique(stamps), key=lambda v: str(v))
    prevalence = np.zeros((len(levels), theta.shape[1]), dtype=np.float64)
    for i, level in enumerate(levels):
        prevalence[i] = theta[stamps == level].mean(axis=0)
    if normalize:
        totals = prevalence.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        prevalence = prevalence / totals
    labels = [lv.item() if hasattr(lv, "item") else lv for lv in levels]
    return {"labels": labels, "prevalence": prevalence}
