"""Topic coherence and diversity diagnostics.

Windowed PMI-based coherence measures (Röder, Both & Hinneburg, *Exploring the
Space of Topic Coherence Measures*, WSDM 2015) alongside UMass (Mimno et al.
2011) and topic diversity (Dieng, Ruiz & Blei 2020), exposed through a single
gensim-style ``coherence_type=`` switch:

- ``"u_mass"``  — document co-occurrence, intrinsic; range roughly ``(-inf, 0]``.
- ``"c_uci"``   — pairwise PMI over a sliding window (Newman et al. 2010).
- ``"c_npmi"``  — pairwise normalized PMI; range ``[-1, 1]``.
- ``"c_v"``     — the indirect-cosine/NPMI measure that correlates best with human
  judgements in Röder et al.; range roughly ``[0, 1]``.

Every measure scores each topic's top words against a *reference corpus* of
tokenized documents. By default that is your training corpus, but — as with
gensim's :class:`CoherenceModel` — you can pass any external reference (e.g. a
Wikipedia dump) via ``texts`` for a more human-aligned signal. ``topic_diversity``
reports the fraction of unique words across all topics' top-N, the standard
companion to coherence in modern topic-model papers.

These are pure-Python/numpy and work with any model here: pass a fitted model
(its top words are read automatically) or an explicit list of word lists.
"""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

# Default sliding-window widths, following gensim's conventions.
_DEFAULT_WINDOW = {"c_v": 110, "c_uci": 10, "c_npmi": 10, "u_mass": None}
_VALID = ("u_mass", "c_uci", "c_npmi", "c_v")


# ---------------------------------------------------------------------------
# Topic extraction
# ---------------------------------------------------------------------------

def _strip_pairs(result, weights):
    """Post-filter a ``top_words`` tuple result to honor ``weights=False``.

    Mirrors the Rust bindings for the pure-Python model wrappers: when
    ``weights`` is false, replace each ``(word, score)`` pair with its bare word,
    preserving the nesting (flat for a single ``topic=``, nested for all topics).
    """
    if weights or not result:
        return result
    if isinstance(result[0], tuple):
        return [w for w, _ in result]
    return [[w for w, _ in row] for row in result]


def _extract_topics(topics, topn):
    """Normalize `topics` to a list of word lists, truncated to `topn`.

    Accepts a fitted model (its ``top_words(topn)`` is read; if absent, the top
    words are derived from ``topic_word`` + ``vocabulary``), a list of word
    lists, or a list of ``(word, prob)`` lists.
    """
    if hasattr(topics, "top_words") and not isinstance(topics, (list, tuple)):
        try:
            rows = topics.top_words(topn)
            return [[w[0] if isinstance(w, tuple) else w for w in row] for row in rows]
        except (TypeError, ValueError):
            # Some models' top_words takes extra positionals (SAGE's `topic`,
            # DTM's `time`), so top_words(topn) misfires. Fall through to the
            # topic_word + vocabulary contract below.
            pass
    # A model exposing the analysis contract (topic_word + vocabulary) but no
    # usable top_words(n): derive the top words from the matrix, so any conforming
    # model works with coherence/topic_diversity.
    if (hasattr(topics, "topic_word") and hasattr(topics, "vocabulary")
            and not isinstance(topics, (list, tuple, np.ndarray))):
        phi = _as_topic_word(topics)
        vocab = _as_vocabulary(topics)
        n = topn or phi.shape[1]
        return [[vocab[i] for i in np.argsort(row)[::-1][:n]] for row in phi]
    if isinstance(topics, np.ndarray):
        raise ValueError(
            "topics must be a fitted model or a list of word lists, not a raw "
            "topic_word matrix; for a (K, V) matrix pass it through "
            "label_topics(topic_word, vocabulary) or frex(topic_word, vocabulary) first."
        )
    out = []
    for row in topics:
        words = [item[0] if isinstance(item, (tuple, list)) else item for item in row]
        out.append(words[:topn] if topn else list(words))
    return out


# ---------------------------------------------------------------------------
# Co-occurrence accumulation (restricted to the relevant words)
# ---------------------------------------------------------------------------

def _doc_occurrence(texts, vocab):
    """Document frequencies and pairwise document co-occurrence over the
    relevant words (for UMass). Returns (occ[R], co[R,R])."""
    r = len(vocab)
    occ = np.zeros(r)
    co = np.zeros((r, r))
    for doc in texts:
        present = {vocab[w] for w in doc if w in vocab}
        pl = list(present)
        for a in pl:
            occ[a] += 1.0
        for x in range(len(pl)):
            for y in range(x + 1, len(pl)):
                a, b = pl[x], pl[y]
                co[a, b] += 1.0
                co[b, a] += 1.0
    return occ, co


def _window_occurrence(texts, vocab, window):
    """Boolean sliding-window word and pairwise co-occurrence counts over the
    relevant words. Returns (occ[R], co[R,R], n_windows).

    A window of width `window` slides one token at a time; a document shorter
    than the window contributes a single window spanning the whole document.
    Counting is incremental (O(1) per step) and restricted to relevant words,
    which are sparse, so the per-window work is tiny.
    """
    r = len(vocab)
    occ = np.zeros(r)
    co = np.zeros((r, r))
    n_windows = 0

    def emit(present):
        for a in present:
            occ[a] += 1.0
        for x in range(len(present)):
            for y in range(x + 1, len(present)):
                a, b = present[x], present[y]
                co[a, b] += 1.0
                co[b, a] += 1.0

    for doc in texts:
        ids = [vocab.get(w, -1) for w in doc]
        length = len(ids)
        if length == 0:
            continue
        w = window if (window and window > 0) else length
        if length <= w:
            present = list({i for i in ids if i >= 0})
            emit(present)
            n_windows += 1
            continue
        cnt = defaultdict(int)
        for p in range(w):
            if ids[p] >= 0:
                cnt[ids[p]] += 1
        emit([k for k, v in cnt.items() if v > 0])
        n_windows += 1
        for s in range(1, length - w + 1):
            out_i = ids[s - 1]
            in_i = ids[s + w - 1]
            if out_i >= 0:
                cnt[out_i] -= 1
                if cnt[out_i] == 0:
                    del cnt[out_i]
            if in_i >= 0:
                cnt[in_i] += 1
            emit([k for k, v in cnt.items() if v > 0])
            n_windows += 1
    return occ, co, n_windows


# ---------------------------------------------------------------------------
# Per-topic scoring
# ---------------------------------------------------------------------------

def _idx(topic, vocab):
    return [vocab[w] for w in topic if w in vocab]


def _score_umass(topic, vocab, occ, co, eps):
    idx = _idx(topic, vocab)
    if len(idx) < 2:
        return float("nan")
    total = 0.0
    n = 0
    for i in range(1, len(idx)):
        for j in range(i):
            a, b = idx[i], idx[j]  # a follows b in the ranked list
            # If the conditioning word b never appears in the reference corpus,
            # skip this pair rather than using eps as denominator, which would
            # produce a spuriously large positive score.
            if occ[b] == 0:
                continue
            total += math.log((co[a, b] + 1.0) / occ[b])
            n += 1
    # UMass is the SUM of the pairwise log-ratios (Mimno et al. 2011), matching
    # tbci's Rust `umass_coherence` used by every model's `.coherence()`. (This
    # is the one place the two implementations must agree; do not average here.)
    return total if n else float("nan")


def _pair_npmi(pi, pj, pij, eps):
    pi = max(pi, eps)
    pj = max(pj, eps)
    if pij <= 0.0:
        pij = eps
    if pij >= 1.0:
        return 1.0
    return math.log(pij / (pi * pj)) / (-math.log(pij))


def _score_uci(topic, vocab, p, co, nw, eps):
    idx = _idx(topic, vocab)
    if len(idx) < 2:
        return float("nan")
    total = 0.0
    n = 0
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            a, b = idx[i], idx[j]
            pij = co[a, b] / nw
            total += math.log((pij + eps) / (max(p[a], eps) * max(p[b], eps)))
            n += 1
    return total / n if n else float("nan")


def _score_npmi(topic, vocab, p, co, nw, eps):
    idx = _idx(topic, vocab)
    if len(idx) < 2:
        return float("nan")
    total = 0.0
    n = 0
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            a, b = idx[i], idx[j]
            total += _pair_npmi(p[a], p[b], co[a, b] / nw, eps)
            n += 1
    return total / n if n else float("nan")


def _score_cv(topic, vocab, p, co, nw, eps):
    idx = _idx(topic, vocab)
    n = len(idx)
    if n < 2:
        return float("nan")
    # NPMI matrix over the topic's words (diagonal = 1, since P(w,w) = P(w)).
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                m[i, j] = 1.0
            else:
                a, b = idx[i], idx[j]
                m[i, j] = _pair_npmi(p[a], p[b], co[a, b] / nw, eps)
    # Indirect cosine: each word's context vector (its row) vs. the set vector
    # (column sums), averaged (Röder et al. 2015, "C_v").
    set_vec = m.sum(axis=0)
    sn = np.linalg.norm(set_vec)
    sims = []
    for i in range(n):
        rn = np.linalg.norm(m[i])
        sims.append(float(m[i] @ set_vec / (rn * sn)) if rn > 0 and sn > 0 else 0.0)
    return float(np.mean(sims))


# ---------------------------------------------------------------------------
# Fast co-occurrence (Rust core) with a pure-Python fallback
# ---------------------------------------------------------------------------

_SENTINEL = (1 << 32) - 1  # marks a non-relevant token for the Rust core


class _CoLookup:
    """Pairwise co-occurrence backed by the Rust core's flat, pair-indexed
    counts. Supports ``co[a, b]`` for any (a, b), returning 0 for pairs that
    were never requested (the scorers only ask for within-topic pairs)."""

    __slots__ = ("_d",)

    def __init__(self, pairs, counts):
        self._d = {pair: counts[i] for i, pair in enumerate(pairs)}

    def __getitem__(self, key):
        a, b = key
        if a > b:
            a, b = b, a
        return self._d.get((a, b), 0.0)


def _needed_pairs(tops, vocab):
    """The set of within-topic word-id pairs (a < b) that any scorer will read."""
    pairs = set()
    for t in tops:
        ids = [vocab[w] for w in t if w in vocab]
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                pairs.add((a, b) if a < b else (b, a))
    return sorted(pairs)


def _occurrences(texts, vocab, tops, window):
    """Return (occ, co, n_windows) for the relevant words, using the Rust core
    when available and falling back to the pure-Python scan otherwise. A
    ``window`` of 0 requests document-level co-occurrence (UMass)."""
    try:
        from .._tbci import window_cooccurrence
    except ImportError:
        window_cooccurrence = None

    if window_cooccurrence is not None:
        pairs = _needed_pairs(tops, vocab)
        docs_ids = [[vocab.get(w, _SENTINEL) for w in d] for d in texts]
        occ, counts, nw = window_cooccurrence(docs_ids, len(vocab), pairs, int(window))
        return np.asarray(occ), _CoLookup(pairs, counts), nw

    # Fallback: dense R×R matrices.
    if window == 0:
        occ, co = _doc_occurrence(texts, vocab)
        return occ, co, float(len(texts))
    occ, co, nw = _window_occurrence(texts, vocab, window)
    return occ, co, nw


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _as_reference(texts):
    """Normalize a coherence reference corpus to ``list[list[str]]``.

    Accepts a Corpus, raw strings (split on whitespace), or already-tokenized
    documents. Without this, a list of raw strings would be iterated character by
    character, so every top word misses the vocabulary and the score silently
    degenerates — e.g. ``c_v == 1.0`` for every topic (issue #648). Mirrors
    ``validation._ref_corpus`` so ``coherence`` and ``diagnostics`` agree on input.

    A fitted model passed as the reference (the usual ``topics``/``texts`` argument
    slip) is rejected with a directive error rather than a cryptic failure.
    """
    if hasattr(texts, "documents"):
        return texts.documents()
    if hasattr(texts, "topic_word") or hasattr(texts, "doc_topic"):
        raise TypeError(
            "texts looks like a fitted model, not a reference corpus. Pass the model "
            "as the first argument (topics/model) and the corpus — a tbci.Corpus, "
            "raw-string documents, or list[list[str]] — as texts."
        )
    try:
        texts = list(texts)
    except TypeError as e:
        raise TypeError(
            "texts must be a tbci.Corpus, raw-string documents, or a list of "
            f"tokenized documents (list[list[str]]); got {type(texts).__name__}"
        ) from e
    if texts and isinstance(texts[0], str):
        return [t.split() for t in texts]
    return [list(t) for t in texts]


def _warn_if_non_distributional(topics):
    """Warn when ``topics`` is a model whose ``topic_word`` rows are not a word
    distribution (LSA's signed SVD loadings; any matrix with negative entries).

    Coherence still scores that model's top words, but the number is not on the
    same footing as a probabilistic model's, so ranking model *families* by
    coherence (e.g. NMF vs a signed factorization) is misleading. Coherence
    compares topics *within* a model; this flags the cross-family trap."""
    tw = getattr(topics, "topic_word", None)
    if tw is None:
        return
    try:
        if float(np.asarray(tw).min()) < -1e-9:
            warnings.warn(
                "coherence: this model's topic_word has negative entries, so its "
                "rows are not a word distribution (e.g. LSA's signed SVD loadings). "
                "Coherence still ranks topics within this model, but the value is "
                "not comparable across model families — do not use it to choose "
                "between, say, NMF and a signed factorization. Compare recovery "
                "against known labels or held-out likelihood instead.",
                UserWarning,
                stacklevel=3,
            )
    except (TypeError, ValueError):
        pass  # exotic topic_word; skip the check rather than fail coherence


def coherence(topics, texts, *, coherence_type="c_v", metric=None, n=10, topn=None, window_size=None, epsilon=1e-12, progress=None):
    """Per-topic coherence against a reference corpus.

    Parameters
    ----------
    topics : a fitted model, or a list of topics (each a list of words, or of
        ``(word, prob)`` pairs).
    texts : the reference corpus, as a :class:`Corpus`, a list of raw-string
        documents (split on whitespace), or already-tokenized documents
        (``list[list[str]]``). Pass your training documents, or an external corpus.
        (Raw strings are tokenized for you — passing them is not silently scored
        character-by-character; see issue #648.)
    coherence_type : one of ``"u_mass"``, ``"c_uci"``, ``"c_npmi"``, ``"c_v"``
        (default ``"c_v"``). ``metric=`` is accepted as an alias (issue #732).
    n : number of top words per topic to score (default 10). ``n`` is tbci's
        canonical top-words name, shared with ``model.coherence(n=...)`` and
        ``top_words(n)``; ``topn`` is accepted as an alias.
    window_size : sliding-window width for the windowed measures; ``None`` uses
        the per-measure default (110 for ``c_v``, 10 for ``c_uci``/``c_npmi``).
        Ignored by ``u_mass``.

    Returns
    -------
    numpy.ndarray of shape ``(num_topics,)`` — the coherence of each topic, aligned
    to topic index; higher is more coherent. Take ``.mean()`` for an overall score.

    Notes
    -----
    This is the same computation a fitted model exposes as
    ``model.coherence(n=..., coherence_type=...)``: ``model.coherence(coherence_type=ct)``
    equals ``coherence(model, training_texts, coherence_type=ct)``. ``c_v`` lies in
    ``[0, 1]``.

    **Default note (issue #742):** this function defaults to ``c_v`` while the
    model method ``model.coherence()`` defaults to ``u_mass``. The difference is
    deliberate: ``u_mass`` is intrinsic (it needs only the model's own corpus), so
    it is the one measure the method can compute without an external reference,
    whereas this function always receives ``texts`` and so can default to the
    stronger sliding-window ``c_v``. Pass ``coherence_type=`` explicitly on both
    sides if you need to compare scores across the two entry points — the measures
    are on different scales.

    ``u_mass`` is the **sum** of the pairwise log-ratios, the original Mimno et al.
    (2011) definition, matching the model method. gensim's ``u_mass`` reports the
    *mean* of the same per-pair scores, so tbci's values differ from gensim's by the
    pairwise-count factor ``n·(n-1)/2`` at a fixed ``n`` — but because that is a
    constant divisor, the two rank topics identically; only the absolute scale differs.
    """
    if metric is not None:
        # `metric=` is an intuitive alias two independent users reached for (#732).
        if coherence_type != "c_v" and metric != coherence_type:
            raise ValueError(
                f"pass either coherence_type= or metric=, not both with different "
                f"values (coherence_type={coherence_type!r}, metric={metric!r}); "
                "they are aliases"
            )
        coherence_type = metric
    ct = coherence_type.lower()
    if ct not in _VALID:
        raise ValueError(f"coherence_type/metric must be one of {_VALID}, got {coherence_type!r}")
    topn = n if topn is None else topn  # `topn` is the back-compatible alias for `n`
    if not isinstance(topn, (int, np.integer)) or topn < 1:
        raise ValueError(f"n must be a positive integer, got {topn!r}")
    texts = _as_reference(texts)
    if len(texts) == 0:
        raise ValueError("texts is empty; pass the reference corpus as list[list[str]]")
    _warn_if_non_distributional(topics)
    tops = _extract_topics(topics, topn)
    relevant = sorted({w for t in tops for w in t})
    vocab = {w: i for i, w in enumerate(relevant)}
    from .progress import resolve_progress, report
    reporter = resolve_progress(progress, "coherence")
    steps = len(tops) + 1
    report(reporter, 0, steps)

    if ct == "u_mass":
        # window=0 → document-level co-occurrence.
        occ, co, _ = _occurrences(texts, vocab, tops, 0)
        report(reporter, 1, steps)
        out = []
        for i, t in enumerate(tops, 2):
            out.append(_score_umass(t, vocab, occ, co, epsilon))
            report(reporter, i, steps)
        return np.array(out)

    win = window_size if window_size is not None else _DEFAULT_WINDOW[ct]
    occ, co, nw = _occurrences(texts, vocab, tops, int(win) if win else 0)
    if nw == 0:
        report(reporter, steps, steps)
        return np.full(len(tops), float("nan"))
    p = occ / nw
    scorer = {"c_uci": _score_uci, "c_npmi": _score_npmi, "c_v": _score_cv}[ct]
    report(reporter, 1, steps)
    out = []
    for i, t in enumerate(tops, 2):
        out.append(scorer(t, vocab, p, co, nw, epsilon))
        report(reporter, i, steps)
    return np.array(out)


@dataclass
class CoherenceCI:
    """Per-topic coherence with a bootstrap standard error and interval.

    ``estimate``/``se``/``ci_low``/``ci_high`` are each ``(num_topics,)`` arrays:
    the coherence on the full reference corpus, the bootstrap standard error, and
    the lower/upper percentile bounds.
    """

    estimate: np.ndarray
    se: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray


def coherence_ci(
    topics,
    texts,
    *,
    coherence_type="c_v",
    topn=10,
    window_size=None,
    n_boot=200,
    ci=0.9,
    seed=0,
    epsilon=1e-12,
    progress=None,
):
    """Bootstrap standard errors and a credible interval for topic coherence.

    Coherence is a corpus statistic with no model likelihood or posterior behind
    it, so its uncertainty is obtained by bootstrap: hold each topic's top words
    fixed, resample the reference documents with replacement ``n_boot`` times,
    recompute coherence on each resample, and report the per-topic standard error
    and percentile interval. The topics never change, so there is no refit and no
    topic-alignment step — the interval reflects how much a topic's coherence score
    would wobble under a different sample of the reference corpus, the right answer
    to "is topic A's coherence reliably higher than topic B's?".

    ``estimate`` is the coherence on the full corpus (the conventional point
    summary); because resampling documents estimates the sampling distribution of
    that same statistic, the percentile interval is centered on it (unlike the
    posterior-draw intervals elsewhere).

    Parameters
    ----------
    topics : a fitted model, or a list of topics (each a list of words / ``(word,
        prob)`` pairs). The top words are extracted once and held fixed.
    texts : the reference corpus to resample — a :class:`Corpus`, raw-string
        documents, or tokenized documents (as in :func:`coherence`). A fitted model
        passed here (the ``topics``/``texts`` arguments swapped) is rejected with a
        clear error.
    coherence_type, topn, window_size, epsilon : as in :func:`coherence`.
    n_boot : number of bootstrap resamples (each recomputes co-occurrence, so this
        is O(n_boot x corpus size); the windowed measures (``c_v`` etc.) are the
        costliest).
    ci : central interval mass (default 0.9 for a 90% interval).
    seed : seed for the document resampling.

    Returns
    -------
    CoherenceCI
        ``(estimate, se, ci_low, ci_high)``, each ``(num_topics,)``.
    """
    texts = _as_reference(texts)
    if len(texts) == 0:
        raise ValueError("texts is empty; pass the reference corpus as list[list[str]]")
    # Fix the top words once; pass them as the `topics` argument on every resample
    # so the coherence is recomputed for the same words against new corpora.
    tops = _extract_topics(topics, topn)
    common = dict(coherence_type=coherence_type, topn=topn, window_size=window_size,
                  epsilon=epsilon, progress=False)
    estimate = coherence(tops, texts, **common)
    from .progress import resolve_progress, report
    reporter = resolve_progress(progress, "coherence_ci")
    steps = int(n_boot) + 1
    report(reporter, 0, steps)
    # The point estimate on the full corpus is the first completed step.
    report(reporter, 1, steps)

    d = len(texts)
    k = len(tops)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, k), dtype=float)
    for b in range(n_boot):
        picks = rng.integers(0, d, size=d)
        boot = [texts[i] for i in picks]
        draws[b] = coherence(tops, boot, **common)
        report(reporter, b + 2, steps)

    lo_q, hi_q = (1.0 - ci) / 2.0, 1.0 - (1.0 - ci) / 2.0
    se = np.full(k, np.nan)
    ci_low = np.full(k, np.nan)
    ci_high = np.full(k, np.nan)
    for t in range(k):
        col = draws[:, t]
        col = col[np.isfinite(col)]
        if col.size >= 2:
            se[t] = col.std(ddof=1)
            ci_low[t], ci_high[t] = np.quantile(col, [lo_q, hi_q])
    return CoherenceCI(np.asarray(estimate, dtype=float), se, ci_low, ci_high)


def topic_diversity(topics, topn=25, *, rank="prob", w=0.5):
    """Fraction of unique words across all topics' top-`topn` words (Dieng,
    Ruiz & Blei 2020). 1.0 means every top word is unique to its topic; low
    values indicate topics that recycle the same words.

    `topics` is a fitted model or a list of word lists.

    `rank` selects each topic's top-`topn` words: ``"prob"`` (raw ``P(w | topic)``,
    the default) or ``"frex"`` (FREX = frequency-exclusivity, STM's word ranking).
    Ranking by probability floats the corpus's shared high-frequency words into
    every topic's list, so it penalizes shrinkage models (ReplyTM/CTM/STM) for a
    measurement artifact rather than a topic-quality defect; FREX ranking measures
    diversity over each topic's *distinctive* vocabulary instead (issue #844, and
    STM's own coherence/exclusivity-frontier framing, Roberts et al. 2014). ``w``
    is the FREX frequency weight in ``[0, 1]`` (used only when ``rank="frex"``).
    ``rank="frex"`` needs a fitted model or a ``(K, V)`` topic_word matrix (its
    ranking is model-derived), not a pre-extracted list of word lists.
    """
    if not isinstance(topn, (int, np.integer)) or topn < 1:
        raise ValueError(f"topn must be a positive integer, got {topn!r}")
    if rank not in ("prob", "frex"):
        raise ValueError(f'rank must be "prob" or "frex", got {rank!r}')
    if rank == "frex":
        # Validate w up front so a bad-weight error is not masked by the
        # "needs a fitted model" message the try/except below reports.
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"w (frequency weight) must be in [0, 1], got {w!r}")
        from .inspect import frex as _frex_words
        try:
            rows = _frex_words(topics, w=w, n=topn)
        except (AttributeError, TypeError, ValueError) as e:
            raise ValueError(
                'topic_diversity(rank="frex") needs a fitted model whose FREX ranking '
                "is derived from its topic_word matrix, not a pre-extracted list of word "
                "lists; for a raw (K, V) matrix call tbci.inspect.frex(matrix, vocabulary) "
                "and pass its word lists with rank=\"prob\""
            ) from e
        tops = [[wd for wd, _ in row] for row in rows]
    else:
        tops = _extract_topics(topics, topn)
    seen = set()
    total = 0
    for t in tops:
        for w_ in t[:topn]:
            seen.add(w_)
            total += 1
    return len(seen) / total if total else float("nan")


def topic_semantic_diversity(topics, topn=25):
    """Fraction of unique top-word *pairs* across all topics (Wu, Nguyen & Luu
    2024, "A Survey on Neural Topic Models", Eq. 18). Where `topic_diversity`
    counts unique single words, this counts unique *pairs* drawn from each
    topic's top-`topn` words: a pair occurrence is "unique" when that unordered
    pair appears in exactly one topic's top words. 1.0 means every top-word pair
    is unique to its topic; higher = more diverse. A pair disambiguates word
    sense, so this is "semantic-aware" — no embeddings are needed.

    `topics` is a fitted model or a list of word lists. `topn` must be an
    integer >= 2 (pairs require at least two words).
    """
    if not isinstance(topn, (int, np.integer)) or topn < 2:
        raise ValueError(f"topn must be an integer >= 2, got {topn!r}")
    tops = _extract_topics(topics, topn)
    # Per-topic unordered pairs (top words within a topic are distinct).
    topic_pairs = [
        {frozenset(p) for p in combinations(t[:topn], 2)} for t in tops
    ]
    # How many topics contain each unordered pair.
    global_count = Counter()
    for pairs in topic_pairs:
        for p in pairs:
            global_count[p] += 1
    total = 0
    unique = 0
    for pairs in topic_pairs:
        for p in pairs:
            total += 1
            if global_count[p] == 1:
                unique += 1
    return unique / total if total else float("nan")


# ---------------------------------------------------------------------------
# Embedding-space coherence + rank-biased-overlap diversity
#
# Two metrics that need neither a reference corpus (unlike the PMI measures
# above) nor an LLM (unlike tbci.llm.*): coherence measured as top-word
# proximity in a word-embedding space, and diversity measured as rank-weighted
# overlap between topics' top-word rankings.
# ---------------------------------------------------------------------------

def _embedding_lookup(word_embeddings, vocabulary):
    """Normalize either supported ``word_embeddings`` form to a
    ``{word: raw_vector}`` dict. Accepts a ``dict {word: vector}`` (matched by
    word, robust to any `topics` form) or a ``(V, E)`` matrix aligned to
    `vocabulary`. A word whose vector is non-finite (NaN/inf) or has zero norm
    carries no usable direction, so it is *dropped* — the cosine metrics then
    treat it exactly like an out-of-vocabulary word, rather than silently
    reading it as cosine ~0 against everything.

    Vectors are returned *raw* (not unit-normalized): pairwise cosine normalizes
    per word (scale-invariant either way), but the centroid variant sums the raw
    vectors before normalizing — matching OCTIS ``we_centroid`` — so magnitudes
    must survive to that point."""
    if isinstance(word_embeddings, dict):
        items = word_embeddings.items()
    else:
        if vocabulary is None:
            raise ValueError(
                "a (V, E) word_embeddings matrix requires vocabulary= to align "
                "its rows to words; pass a {word: vector} dict to avoid this."
            )
        mat = np.asarray(word_embeddings, dtype=np.float64)
        if mat.shape[0] != len(vocabulary):
            raise ValueError(
                f"word_embeddings has {mat.shape[0]} rows but vocabulary has "
                f"{len(vocabulary)} words"
            )
        items = zip(vocabulary, mat)
    lookup = {}
    for w, v in items:
        v = np.asarray(v, dtype=np.float64)
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm == 0.0:
            continue  # no usable direction — drop, don't corrupt
        lookup[w] = v
    return lookup


def embedding_coherence(topics, word_embeddings, vocabulary=None, *,
                        topn=10, method="pairwise"):
    """Per-topic coherence measured as top-word proximity in a word-embedding
    space. For each topic's top-`topn` words, either the mean pairwise cosine
    similarity (``method="pairwise"``, OCTIS ``we_pairwise``; Belford & Greene
    2019) or the mean cosine to the topic's word centroid (``method="centroid"``,
    OCTIS ``we_centroid``; Ding, Nallapati & Xiang 2018). **Higher = more
    coherent** for both methods. Unlike :func:`coherence` it needs no reference
    corpus, and unlike :func:`tbci.llm.coherence` it needs no LLM.

    Both variants reproduce OCTIS at full top-word coverage. OCTIS reports
    ``we_centroid`` as a cosine *distance* (lower = better); we report the cosine
    *similarity* ``1 - distance`` so the two methods share one direction — the
    centroid itself is built from the raw (un-normalized) top-word vectors,
    exactly as OCTIS builds it, so ``embedding_coherence(..., method="centroid")``
    equals ``1 - OCTIS_we_centroid``.

    `topics` is a fitted model, a ``(K, V)`` topic_word (with `vocabulary`), or
    a list of word lists. `word_embeddings` is either a ``dict {word: vector}``
    (matched by word, robust to any `topics` form) or a ``(V, E)`` matrix
    aligned to `vocabulary`; vectors need not be unit length. No embedder of
    your own? :func:`~tbci.embeddings.llm_embed` builds one::

        emb = tbci.embeddings.llm_embed(model.vocabulary)          # (V, E) matrix
        tbci.evaluate.embedding_coherence(model, emb, model.vocabulary)

    Words with no embedding — including any whose vector is NaN/inf or all-zero —
    are dropped from a topic; a topic left with fewer than two embedded words
    scores ``nan`` and raises a warning naming its coverage. This is a small
    divergence from OCTIS, which instead divides by the fixed ``topn`` count so
    missing words pull the score toward 0; here a partly-covered topic is scored
    on the words it does have.

    Returns a ``(num_topics,)`` array. Aggregate with ``np.nanmean`` (plain
    ``.mean()`` propagates a single ``nan`` topic to the whole corpus score).

    Interpretation: the number is only comparable *across models scored on the
    same embedding* — there is no absolute "good" threshold, and it is not
    centered at 0 (random all-positive vectors already score high). For models
    that learn their own word embeddings (ETM, DETM, IdealPointTM), scoring
    against *those* vectors is circular — the model is graded in the space it
    optimized, so pass an *external* embedding for an honest number.
    """
    if not isinstance(topn, (int, np.integer)) or topn < 2:
        raise ValueError(f"topn must be an integer >= 2, got {topn!r}")
    if method not in ("pairwise", "centroid"):
        raise ValueError(
            f"method must be 'pairwise' or 'centroid', got {method!r}"
        )
    tops = _extract_topics(topics, topn)
    lookup = _embedding_lookup(word_embeddings, vocabulary)
    out = np.full(len(tops), np.nan)
    uncovered = []
    for k, words in enumerate(tops):
        vecs = [lookup[w] for w in words[:topn] if w in lookup]
        if len(vecs) < 2:
            uncovered.append((k, len(vecs), min(topn, len(words))))
            continue
        raw = np.asarray(vecs)                       # raw (un-normalized) rows
        unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        if method == "centroid":
            c = raw.sum(0)                           # centroid of RAW vectors...
            c /= np.linalg.norm(c) + 1e-12           # ...then unit (OCTIS we_centroid)
            out[k] = float((unit @ c).mean())        # = 1 - OCTIS cosine distance
        else:
            sims = unit @ unit.T
            iu = np.triu_indices(len(unit), k=1)
            out[k] = float(sims[iu].mean())
    if uncovered:
        detail = ", ".join(f"topic {k}: {n}/{d} top words embedded"
                           for k, n, d in uncovered)
        warnings.warn(
            f"embedding_coherence: {len(uncovered)} topic(s) scored nan for "
            f"lack of embedded top words ({detail}). Check that the embedding "
            "covers the vocabulary (case, tokenization); aggregate with "
            "np.nanmean.",
            stacklevel=2,
        )
    return out


def _rbo(s, t, p, depth):
    """Rank-Biased Overlap (Webber, Moffat & Zobel 2010) between two ranked
    word lists, truncated to `depth`. `p` is the persistence in ``(0, 1)``."""
    s = s[:depth]
    t = t[:depth]
    h = min(len(s), len(t), depth)
    if h == 0:
        return 0.0

    s_set = set()
    t_set = set()
    rbo_sum = 0.0
    for d in range(1, h + 1):
        s_set.add(s[d - 1])
        t_set.add(t[d - 1])
        overlap = len(s_set.intersection(t_set))
        rbo_sum += (p ** (d - 1)) * (overlap / d)

    overlap_h = len(s_set.intersection(t_set))
    return (1.0 - p) * rbo_sum + (p ** h) * (overlap_h / h)


def inverted_rbo(topics, *, topn=10, p=0.9):
    """Rank-biased-overlap diversity across topics (Bianchi, Terragni & Hovy
    2021, used in OCTIS as ``InvertedRBO``). ``1 - mean pairwise RBO`` over
    every topic pair's top-`topn` word *rankings*. Where :func:`topic_diversity`
    treats top words as an unordered set, RBO weights agreement by rank: two
    topics sharing their #1-#2 words are penalized more than two sharing their
    #9-#10 words. `p` is the RBO persistence (``0 < p < 1``; higher weights
    deeper ranks more). 1.0 means maximally diverse (no rank-weighted overlap);
    lower means topics recycle high-rank words.

    `topics` is a fitted model or a list of word lists. Returns a float, or
    ``nan`` when there are fewer than two topics.
    """
    if not isinstance(topn, (int, np.integer)) or topn < 1:
        raise ValueError(f"topn must be a positive integer, got {topn!r}")
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    tops = [t[:topn] for t in _extract_topics(topics, topn)]
    if len(tops) < 2:
        return float("nan")
    sims = [_rbo(tops[i], tops[j], p, topn)
            for i, j in combinations(range(len(tops)), 2)]
    return 1.0 - (sum(sims) / len(sims))


# ---------------------------------------------------------------------------
# Exclusivity + human-validation intrusion tests
#
# These are general topic-model diagnostics — they operate on any fitted
# model's ``topic_word`` (φ) / ``doc_topic`` (θ), not just STM — so they live
# beside coherence/topic_diversity rather than in the stm toolkit.
# ---------------------------------------------------------------------------

def _as_topic_word(obj):
    """A fitted model (use its ``topic_word``) or a ``(K, V)`` array.

    Two models do not present a plain ``(K, V)`` matrix and are normalized here so
    the whole static topic-word surface (coherence, frex, exclusivity, ...) works
    uniformly: SAGE's ``topic_word`` is ``(K, G, V)`` (per content group), reduced
    to the group-averaged marginal; DTM's ``topic_word`` is time-sliced (a
    ``topic_word(time)`` callable) and has no single static matrix, so it is
    rejected with a clear message rather than coerced into an object array.
    """
    if hasattr(obj, "topic_word") and not isinstance(obj, np.ndarray):
        tw = obj.topic_word
        if callable(tw):
            if hasattr(obj, "word_evolution") and hasattr(obj, "num_times"):
                mats = [
                    np.asarray(tw(t), dtype=np.float64)
                    for t in range(int(getattr(obj, "num_times", 1) or 1))
                ]
                phi = np.mean(mats, axis=0)
            else:
                try:
                    phi = np.asarray(tw(), dtype=np.float64)
                except TypeError:
                    raise ValueError(
                        f"{type(obj).__name__}.topic_word requires a time or "
                        "language argument; pass a single (K, V) slice instead."
                    ) from None
        else:
            phi = np.asarray(tw, dtype=np.float64)
        if phi.ndim == 3:
            # SAGE: (K, G, V). Use the model's group-averaged marginal when it
            # exposes one, else average over the group axis.
            marg = getattr(obj, "topic_word_marginal", None)
            phi = np.asarray(marg, dtype=np.float64) if marg is not None else phi.mean(axis=1)
        return phi
    return np.asarray(obj, dtype=np.float64)


def _ref_corpus(texts):
    """Normalize a coherence reference to ``list[list[str]]``: a Corpus, raw
    strings (split on whitespace), or token lists all work."""
    if hasattr(texts, "documents"):
        return texts.documents()
    if len(texts) and isinstance(texts[0], str):
        return [t.split() for t in texts]
    return [list(t) for t in texts]


def _as_vocabulary(obj):
    """Return a model vocabulary whether it is an array or a method."""
    value = obj.vocabulary
    if callable(value):
        value = value()
    return [str(x) for x in value]


def _as_doc_topic(obj):
    """A fitted model (use its ``doc_topic``) or a ``(D, K)`` array."""
    if hasattr(obj, "doc_topic") and not isinstance(obj, np.ndarray):
        value = obj.doc_topic
        if callable(value):
            value = value()
        return np.asarray(value, dtype=np.float64)
    return np.asarray(obj, dtype=np.float64)


def _vocabulary_of(obj, vocabulary):
    if vocabulary is not None:
        return list(vocabulary)
    if hasattr(obj, "vocabulary"):
        return _as_vocabulary(obj)
    raise ValueError("vocabulary is required when the model/array carries none")


def exclusivity(model_or_phi, *, n=10, w=0.7, rank="prob"):
    """Per-topic exclusivity, shape ``(num_topics,)`` — stm's ``exclusivity``.

    For each topic, the **FREX summary** over its top-``n`` words: the sum of each
    word's frequency–exclusivity score (the rank harmonic mean of probability and
    exclusivity ``φ_{t,v} / Σ_k φ_{k,v}``, weighted by ``w``, stm's default 0.7).
    Higher means the topic's top words are more distinctive. Pair with per-topic
    coherence to make stm's coherence-vs-exclusivity quality plot: good topics sit
    toward the upper-right (coherent *and* distinctive).

    `rank` chooses which top-``n`` words are summed: ``"prob"`` (top-``n`` by raw
    ``P(w | topic)``, stm's exact ``exclusivity``, the default) or ``"frex"`` (top-``n``
    by FREX score). Selecting by probability lets the corpus's shared high-frequency
    words — which every topic's top-probability list carries under a shrinkage prior —
    drag the summary down, penalizing shrinkage models (ReplyTM/CTM/STM) for a
    measurement artifact; ``rank="frex"`` sums each topic's genuinely most distinctive
    words instead (issue #844). Both use the identical FREX scores, so they are on the
    same scale (a sum over ``n`` words, roughly ``[0, n]``) and directly comparable.

    The scores come from the single stm-faithful implementation in tbci's Rust
    core (``tbci-core``'s ``inspect``), shared with faSTM and the Stata plugin.

    `model_or_phi` is a fitted model (uses its ``topic_word``) or a ``(K, V)`` array.
    """
    if rank not in ("prob", "frex"):
        raise ValueError(f'rank must be "prob" or "frex", got {rank!r}')
    phi = _as_topic_word(model_or_phi)
    if rank == "frex":
        # Sum each topic's top-n FREX scores (select by FREX, not probability). Same
        # frex scores stm's `exclusivity` sums, only the word selection differs.
        #
        # stm's two functions weight the harmonic mean with OPPOSITE conventions:
        # `exclusivity`'s `w` weights exclusivity (0.7 = mostly exclusivity), while
        # `frex_scores` (calcfrex)'s `w` weights *frequency*. To sum the identical
        # per-word FREX scores the prob path uses, we pass `1 - w` here so the
        # exclusivity weight lines up (their frequency/exclusivity ranks already
        # match: log is monotone, so beta/colsum and logbeta-lse rank the same).
        from .._tbci import inspect_frex_scores

        scores = np.asarray(
            inspect_frex_scores(phi.tolist(), [], 1.0 - float(w)), dtype=np.float64
        )
        n = int(n)
        return np.array(
            [np.sort(scores[t])[::-1][:n].sum() for t in range(scores.shape[0])],
            dtype=np.float64,
        )
    from .._tbci import inspect_exclusivity

    return np.asarray(
        inspect_exclusivity(phi.tolist(), int(n), float(w)), dtype=np.float64
    )


def semantic_coherence(model_or_phi, texts, vocabulary=None, *, n=10):
    """Per-topic semantic coherence, shape ``(num_topics,)`` — stm's ``semCoh1beta``.

    The UMass document-co-occurrence coherence over each topic's top-``n`` words,
    with stm's 0.01 smoothing (higher = better). This is stm's exact semantic
    coherence, from tbci's Rust core (``tbci-core``'s ``inspect``), shared with
    faSTM and the Stata plugin. For the broader, gensim-aligned coherence measures
    (``c_v``, ``c_npmi``, ``u_mass``) use :func:`coherence` instead.

    `model_or_phi` is a fitted model (uses its ``topic_word`` / ``vocabulary``) or a
    ``(K, V)`` array (then pass ``vocabulary``). ``texts`` is the reference corpus:
    a :class:`tbci.Corpus`, raw-string documents, or a list of token lists (raw
    strings are tokenized, not scored character-by-character; see issue #648).
    """
    from .._tbci import inspect_semantic_coherence

    phi = _as_topic_word(model_or_phi)
    # Fall back to the corpus's own vocabulary when the model/array carries none.
    if vocabulary is None and not hasattr(model_or_phi, "vocabulary") \
            and hasattr(texts, "vocabulary"):
        vocabulary = list(texts.vocabulary)
    vocab_list = _vocabulary_of(model_or_phi, vocabulary)
    vocab = {w: i for i, w in enumerate(vocab_list)}
    docs = _as_reference(texts)  # Corpus / raw strings / token lists -> token lists (#648)
    docs_ids = [[vocab[w] for w in d if w in vocab] for d in docs]
    return np.asarray(
        inspect_semantic_coherence(phi.tolist(), docs_ids, int(n)), dtype=np.float64
    )


def word_intrusion(model_or_phi, vocabulary=None, *, n_words=5, seed=0):
    """Build a *word intrusion* test for human topic validation.

    For each topic, take its top ``n_words`` words and splice in one **intruder**
    — a word that ranks highly in some *other* topic but has low probability in
    this one. A coherent topic is one where a human can reliably spot the
    intruder (Chang et al. 2009, "Reading Tea Leaves"). Returns a list (per
    topic) of dicts with:

    - ``topic`` — the topic index,
    - ``words`` — the ``n_words + 1`` words in shuffled, presentation order,
    - ``intruder`` — the intruder word,
    - ``intruder_index`` — its position in ``words`` (the answer key).

    `model_or_phi` is a fitted model (uses its ``topic_word`` / ``vocabulary``)
    or a ``(K, V)`` array (then pass ``vocabulary``). Deterministic for a fixed
    ``seed``.
    """
    phi = _as_topic_word(model_or_phi)
    vocab = _vocabulary_of(model_or_phi, vocabulary)
    K, V = phi.shape
    if K < 2:
        raise ValueError("word intrusion needs at least 2 topics")
    order = np.argsort(phi, axis=1)[:, ::-1]      # words per topic, best first
    top_sets = [set(order[t, :n_words]) for t in range(K)]
    salient = set().union(*top_sets)              # any topic's top words

    out = []
    for t in range(K):
        rng = np.random.RandomState(seed + t)
        top = list(order[t, :n_words])
        top_set = top_sets[t]
        # Intruder candidates: salient in another topic, not a top word here, and
        # low probability in this topic (below this topic's median word prob).
        median = float(np.median(phi[t]))
        cands = [w for w in salient if w not in top_set and phi[t, w] <= median]
        if not cands:  # fall back to any low-prob word in this topic
            low = order[t, ::-1]
            cands = [int(w) for w in low[: max(1, V // 2)]]
        intruder = int(cands[rng.randint(len(cands))])
        words_idx = top + [intruder]
        perm = rng.permutation(len(words_idx))
        shuffled = [int(words_idx[i]) for i in perm]
        out.append({
            "topic": t,
            "words": [vocab[i] for i in shuffled],
            "intruder": vocab[intruder],
            "intruder_index": int(np.where(perm == n_words)[0][0]),
        })
    return out


def document_intrusion(model_or_theta, texts=None, *, n_docs=3, seed=0):
    """Build a *document intrusion* test for human topic validation.

    For each topic, take the ``n_docs`` documents with the highest proportion of
    that topic and splice in one **intruder** — a document where the topic is
    nearly absent (and another topic dominates). A topic that captures real
    document similarity is one where a human can spot the intruder. Returns a
    list (per topic) of dicts with:

    - ``topic`` — the topic index,
    - ``doc_indices`` — the ``n_docs + 1`` document indices in shuffled order,
    - ``intruder_index`` — the intruder's position in ``doc_indices``,
    - ``texts`` — the corresponding text previews (only if ``texts`` is given).

    `model_or_theta` is a ``(D, K)`` θ array (or a fitted model, whose
    ``doc_topic`` is used). Deterministic for a fixed ``seed``.
    """
    theta = _as_doc_topic(model_or_theta)
    D, K = theta.shape
    if K < 2:
        raise ValueError("document intrusion needs at least 2 topics")
    if D < n_docs + 1:
        raise ValueError(f"need at least {n_docs + 1} documents, got {D}")
    if texts is not None and len(texts) != D:
        raise ValueError(
            f"texts has {len(texts)} entries but doc_topic has {D} rows; pass "
            "texts aligned to the kept documents (corpus.kept_indices), not the "
            "original documents — pruning may have dropped some."
        )
    dominant = theta.argmax(axis=1)

    out = []
    for t in range(K):
        rng = np.random.RandomState(seed + t)
        ranked = np.argsort(theta[:, t])[::-1]
        top = [int(d) for d in ranked[:n_docs]]
        # Intruder: a doc dominated by another topic, drawn from the bottom
        # quartile of this topic's proportion.
        tail = ranked[-max(1, D // 4):]
        cands = [int(d) for d in tail if dominant[d] != t]
        if not cands:
            cands = [int(d) for d in tail]
        intruder = int(cands[rng.randint(len(cands))])
        docs_idx = top + [intruder]
        perm = rng.permutation(len(docs_idx))
        shuffled = [int(docs_idx[i]) for i in perm]
        entry = {
            "topic": t,
            "doc_indices": shuffled,
            "intruder_index": int(np.where(perm == n_docs)[0][0]),
        }
        if texts is not None:
            entry["texts"] = [str(texts[i])[:120] for i in shuffled]
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# LLM-based topic evaluation (Stammbach, Zouhar, Hoyle, Sachan & Ash 2023,
# "Revisiting Automated Topic Model Evaluation with Large Language Models",
# EMNLP; arXiv:2305.12152). An LLM, prompted with the same instructions the
# crowd-workers received, correlates with human judgment better than NPMI / c_v
# -- especially the *rating* task (`llm_coherence`). These are `llm-bounded`: they
# call an external model, so they are NOT bit-deterministic like the rest of the
# coherence suite. Use `temperature=0` (or `n_samples>1` and aggregate) for
# stability, and read the result as a measurement with model-dependent noise.
# ---------------------------------------------------------------------------

# The prompts ARE the method: kept verbatim from the paper for comparability, as a
# module-level overridable dict (pass `prompts=` to override). `{dataset}` is an
# optional dataset-description clause (small reported gains); `{words}` is the
# comma-separated, shuffled word list.
RATING_PROMPT = (
    "You are a helpful assistant evaluating the top words of a topic model output "
    "for a given topic. {dataset}Please rate how related the following words are to "
    'each other on a scale from 1 to 3 ("1" = not very related, "2" = moderately '
    'related, "3" = very related). Reply with a single number, indicating the '
    "overall appropriateness of the topic.\n\n{words}"
)
INTRUSION_PROMPT = (
    "You are a helpful assistant evaluating the top words of a topic model output "
    "for a given topic. {dataset}Select which word is the least related to all other "
    "words. If multiple words do not fit, choose the word that is most out of place. "
    "Reply with a single word.\n\n{words}"
)
LABEL_PROMPT = (
    "You are a helpful assistant labeling documents by their main theme. {dataset}"
    "{research}Read the document below and annotate it with a {granularity} label "
    "naming its single main theme.{examples} Reply with only the label, a single "
    "word or short phrase.\n\nDocument:\n{document}"
)
# Tan & D'Souza (2025, IRCDL; arXiv:2502.07352; repo MIT) extend the suite beyond
# coherence rating: unsupervised outlier detection, repetitiveness, cross-topic
# diversity, topic-document alignment, and gold-free adversarial self-checks.
OUTLIER_PROMPT = (
    "You are a helpful assistant evaluating the top words of a topic model output for "
    "a given topic. {dataset}Identify the words that do not semantically belong to the "
    "same conceptual theme as the others. Reply with a comma-separated list of only "
    'those words, or "none".\n\n{words}'
)
REPETITIVE_RATE_PROMPT = (
    "You are a helpful assistant evaluating the top words of a topic model output for "
    "a given topic. {dataset}Evaluate whether there are semantically equivalent "
    "(redundant) words. Rate the repetitiveness from 1 to 3, where 1 = highly "
    "repetitive with significant semantic overlap and 3 = minimal repetition with "
    "diverse, distinctive words. Reply with a single number.\n\n{words}"
)
DUPLICATE_PROMPT = (
    "You are a helpful assistant evaluating the top words of a topic model output for "
    "a given topic. {dataset}Identify pairs of words that refer to the exact same "
    "concept or idea (not merely related or similar). Reply with a comma-separated "
    'list of pairs like (word1, word2), or "none".\n\n{words}'
)
DIVERSITY_PROMPT = (
    "You are a helpful assistant comparing two topics from a topic model. {dataset}"
    "Rate the thematic distinctiveness between the two groups of words from 1 to 3, "
    "where 1 = partially overlapping themes and 3 = highly distinctive themes. Reply "
    "with a single number.\n\nGroup 1: {words_a}\nGroup 2: {words_b}"
)
ALIGN_IRRELEVANT_PROMPT = (
    "You are a helpful assistant evaluating how well a topic's words describe a "
    "document. {dataset}Identify which of the topic words are NOT relevant to the "
    'document. Reply with a comma-separated list of the irrelevant words, or "none".'
    "\n\nDocument:\n{document}\n\nTopic words: {words}"
)
ALIGN_MISSING_PROMPT = (
    "You are a helpful assistant evaluating how well a topic's words cover a "
    "document's themes. {dataset}Identify significant themes present in the document "
    "that are NOT captured by the topic words. Reply with a comma-separated list of "
    'the missing themes, or "none".\n\nDocument:\n{document}\n\nTopic words: {words}'
)
# Zheng et al. (2025, "Model Directions, Not Words", arXiv:2507.23220) wrap their
# topic models in model-agnostic LLM tools. The topic *judge* (App. G) is the
# flagship: a Chatbot-Arena-style pairwise comparison that scores topic-document fit
# across models with *different* vocabularies (words vs summaries vs features). The
# summary rendering (F.2) is a uniform one-sentence topic description so that
# comparison is apples-to-apples regardless of a model's native representation.
JUDGE_PROMPT = (
    "You are a helpful assistant comparing two topic models by how well their topics "
    "describe a document. {dataset}Below is a document, then two sets of topics (A and "
    "B) that two models assigned to it. Decide which set better captures the "
    "document's main themes. Reply with \"A\", \"B\", or \"tie\" on the first line, then "
    "one sentence of reasoning.\n\nDocument:\n{document}\n\nTopic set A:\n{set_a}\n\n"
    "Topic set B:\n{set_b}"
)
SUMMARY_PROMPT = (
    "You are a helpful assistant summarizing a topic from a topic model. {dataset}"
    "Given the topic's top words, describe its central theme in a single short "
    "sentence. Reply with only that sentence.\n\n{words}"
)
# Post-training top-word cleanup (Zheng et al. 2025, App. A.2 / F.1): flag up to m
# oddly-specific / out-of-place words and drop them, keeping the top n. Applied
# uniformly to every model so coherence is not biased toward any one family.
REFINE_PROMPT = (
    "You are a helpful assistant cleaning up the top words of a topic model output "
    "for a given topic. {dataset}Below are the topic's top words. Identify up to {m} "
    "words that are oddly specific or clearly out of place relative to the rest of the "
    'list. Reply with a comma-separated list of only those words, or "none".\n\n{words}'
)
LLM_EVAL_PROMPTS: dict[str, str] = {
    "rating": RATING_PROMPT, "intrusion": INTRUSION_PROMPT, "label": LABEL_PROMPT,
    "outlier": OUTLIER_PROMPT, "repetitive_rate": REPETITIVE_RATE_PROMPT,
    "duplicate": DUPLICATE_PROMPT, "diversity": DIVERSITY_PROMPT,
    "align_irrelevant": ALIGN_IRRELEVANT_PROMPT, "align_missing": ALIGN_MISSING_PROMPT,
    "judge": JUDGE_PROMPT, "summary": SUMMARY_PROMPT, "refine": REFINE_PROMPT,
}
