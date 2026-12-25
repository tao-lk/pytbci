"""KeyATM, keyword-assisted topic models."""
from __future__ import annotations

from collections import Counter
import warnings

import numpy as np

from .._tbci import KeyATM
from ..shared.effects import model_family

__all__ = ["KeyATM", "visualize_keywords", "time_prevalence_ci", "refine_keywords"]


def _docs_and_vocab(docs):
    """Token lists plus the known vocabulary set (or ``None``).

    Accepts either raw token lists or a built :class:`~tbci.Corpus`. For a
    Corpus we read its *pruned* token lists (``documents()``) and vocabulary, so
    keyword diagnostics reflect exactly what ``fit`` will see — a substantive seed
    word dropped by ``rm_top`` / ``min_doc_freq`` / ``max_doc_fraction`` then
    shows up as absent, instead of being reported from the raw pre-pruning counts
    (issue #743).
    """
    if hasattr(docs, "documents") and hasattr(docs, "vocabulary"):
        return docs.documents(), set(docs.vocabulary)
    return docs, None


def _corpus_counts(docs):
    """(per-word corpus count, per-word document frequency, total tokens)."""
    token_lists, _ = _docs_and_vocab(docs)
    counts = Counter()
    doc_freq = Counter()
    total = 0
    for d in token_lists:
        counts.update(d)
        doc_freq.update(set(d))
        total += len(d)
    return counts, doc_freq, total


def visualize_keywords(docs, keywords):
    """Corpus frequency of each keyword (≈ ``keyATM::visualize_keywords``).

    For every keyword in every set, reports how common it is in ``docs`` so you
    can catch keywords that are too rare to anchor a topic or so frequent they
    dominate it — the diagnostic keyATM asks you to run *before* fitting.

    Pass the **built** :class:`~tbci.Corpus` you will fit, not the raw token
    lists: frequency pruning (``rm_top``, ``min_doc_freq``, ``max_doc_fraction``)
    can drop a substantive seed word from the vocabulary, and ``fit`` then
    silently ignores it. Scoring against the corpus reflects what ``fit`` sees, so
    a pruned seed shows ``count == 0`` and is flagged; scoring against raw docs
    reports the pre-pruning counts and can disagree with the fit (issue #743).

    Returns a :class:`~tbci._results.KeywordDiagnostics` (a ``dict``) mapping
    each keyword-set name to a list of dicts
    ``{"keyword", "count", "proportion", "doc_freq", "in_vocab"}`` sorted by
    descending proportion, where ``proportion`` is the keyword's share of all
    corpus tokens, ``doc_freq`` is the number of documents containing it, and
    ``in_vocab`` is ``False`` for a keyword ``fit`` will not see (count 0). Call
    ``.to_frame()`` for one long DataFrame across all sets (a leading ``set``
    column names each row's keyword set). When a Corpus is passed, keywords absent
    from its vocabulary raise a warning.
    """
    from ..shared.results import KeywordDiagnostics

    counts, doc_freq, total = _corpus_counts(docs)
    _, vocab = _docs_and_vocab(docs)
    total = max(total, 1)
    out = KeywordDiagnostics()
    missing = {}
    for name, words in keywords.items():
        rows = [
            {
                "keyword": w,
                "count": int(counts.get(w, 0)),
                "proportion": counts.get(w, 0) / total,
                "doc_freq": int(doc_freq.get(w, 0)),
                "in_vocab": counts.get(w, 0) > 0,
            }
            for w in words
        ]
        rows.sort(key=lambda r: r["proportion"], reverse=True)
        out[name] = rows
        gone = [w for w in words if counts.get(w, 0) == 0]
        if gone:
            missing[name] = gone
    if missing and vocab is not None:
        # A Corpus was passed, so absent keywords are ones the built vocabulary
        # does not contain — pruned or out-of-vocabulary — and fit will drop them.
        detail = "; ".join(f"{name}: {kw}" for name, kw in missing.items())
        warnings.warn(
            "visualize_keywords: these keywords are not in the corpus vocabulary "
            f"and fit will ignore them (pruned by rm_top/min_doc_freq or "
            f"out-of-vocabulary): {detail}. Adjust the pruning or the seed list.",
            UserWarning,
            stacklevel=2,
        )
    return out


def time_prevalence_ci(model, timestamps, *, ci=0.95, normalize=True):
    """Per-period topic prevalence with credible intervals from the dynamic keyATM posterior.

    .. note::
       This is **dynamic-keyATM only** — it reads that model's retained MCMC draws.
       For prevalence over a time covariate on any other model (LDA, STM, …), use
       :func:`tbci.effects.predicted_prevalence` with a continuous ``year`` (optionally a
       :func:`tbci.design.spline`), which gives the same over-time curve with intervals
       via the method of composition.

    For a dynamic :class:`~tbci.KeyATM` (fit with ``timestamps=`` and
    ``keep_theta_draws=True``), this computes per-period prevalence uncertainty
    directly from the retained MCMC ``theta_draws``. For each posterior draw and
    each time period, the per-draw average of theta over the documents in that
    period is computed, giving a (S, T, K) array of per-draw period-level
    prevalences. The point estimate is the posterior mean over draws; ``ci_low``
    and ``ci_high`` are the empirical (1-ci)/2 and (1+ci)/2 quantiles; ``sd`` is
    the posterior standard deviation.

    The periods are ordered to match ``model.time_labels`` exactly, so the result
    aligns with ``model.time_prevalence``.

    Parameters
    ----------
    model
        A fitted dynamic :class:`~tbci.KeyATM` with non-empty ``time_labels``
        and non-``None`` ``theta_draws``. Refit with ``keep_theta_draws=True``
        (the default) if draws are absent.
    timestamps
        One value per document — the same array passed to ``fit``.
    ci
        Credible interval coverage (default 0.95 gives a 95 percent interval).
    normalize
        When ``True`` (default), each per-draw per-period prevalence row is
        normalized to sum to 1 before computing the summary statistics.

    Returns
    -------
    :class:`~tbci._results.TimePrevalenceCI` (a ``dict``) with keys:
        - ``labels``: list of period labels (equals ``model.time_labels``)
        - ``mean``: ndarray shape (T, K), posterior mean prevalence per period
        - ``ci_low``: ndarray shape (T, K), lower credible bound
        - ``ci_high``: ndarray shape (T, K), upper credible bound
        - ``sd``: ndarray shape (T, K), posterior standard deviation

    Call ``.to_frame()`` for a long tidy DataFrame, one row per (period, topic).
    """
    time_labels = list(getattr(model, "time_labels", []))
    if not time_labels:
        raise ValueError(
            "model does not have time_labels: this helper requires a dynamic KeyATM "
            "(fit with timestamps= and num_states=)"
        )
    theta_draws = getattr(model, "theta_draws", None)
    if theta_draws is None:
        raise ValueError(
            "model.theta_draws is None: refit with keep_theta_draws=True "
            "(the default) to enable per-period posterior credible intervals"
        )
    d = np.asarray(theta_draws).shape[1]
    if len(np.asarray(timestamps)) != d:
        raise ValueError(
            f"timestamps has length {len(np.asarray(timestamps))} but theta_draws has "
            f"{d} documents; timestamps must be one value per document"
        )

    # The aggregation is model-neutral: group the retained theta draws by period
    # and read posterior quantiles off them. The only keyATM-specific parts are
    # requiring the HMM's own draws (above) and pinning the period order to
    # time_labels, so this is a thin wrapper over the general primitive.
    from ..shared.effects import prevalence_ci
    from ..shared.results import TimePrevalenceCI

    return TimePrevalenceCI(
        prevalence_ci(
            model, timestamps, ci=ci, normalize=normalize, labels=time_labels
        )
    )


def refine_keywords(docs, keywords, *, min_count=2, min_doc_freq=1, verbose=False):
    """Drop keywords too rare to anchor a topic (≈ ``keyATM::refine_keywords``).

    Removes any keyword whose corpus count is below ``min_count`` or whose
    document frequency is below ``min_doc_freq`` (so out-of-vocabulary keywords,
    with count 0, always go). Keyword sets that end up empty are dropped, since
    a keyword topic needs at least one surviving keyword.

    As with :func:`visualize_keywords`, pass the **built** :class:`~tbci.Corpus`
    you will fit rather than the raw token lists, so a seed word removed by the
    corpus's frequency pruning (``rm_top`` / ``min_doc_freq`` / ``max_doc_fraction``)
    is refined out here too, instead of surviving on its raw pre-pruning count and
    then being silently dropped by ``fit`` (issue #743).

    Returns ``(refined, dropped)`` where ``refined`` is the cleaned keyword dict
    and ``dropped`` maps each set name to the list of removed keywords. Set
    ``verbose=True`` to print a short report.
    """
    counts, doc_freq, _ = _corpus_counts(docs)
    refined, dropped = {}, {}
    for name, words in keywords.items():
        keep, drop = [], []
        for w in words:
            if counts.get(w, 0) >= min_count and doc_freq.get(w, 0) >= min_doc_freq:
                keep.append(w)
            else:
                drop.append(w)
        if drop:
            dropped[name] = drop
        if keep:
            refined[name] = keep
        if verbose and drop:
            print(f"  {name}: dropped {drop} (below threshold)")
    if verbose:
        gone = [n for n in keywords if n not in refined]
        if gone:
            print(f"  removed empty keyword sets: {gone}")
    return refined, dropped