"""Uniform read access to fitted topic-model outputs for visualization.

Most models expose ``topic_word``, ``doc_topic`` and ``vocabulary`` as plain
arrays. DTM exposes time-sliced callables, while the multilingual models expose
per-language callables with a default language. These helpers keep the generic
panels model-agnostic without duplicating model-specific branches.
"""

from __future__ import annotations

import numpy as np


def call_or_value(obj, name, *args, **kwargs):
    """Return an attribute, calling it when it is a method."""
    value = getattr(obj, name)
    return value(*args, **kwargs) if callable(value) else value


def topic_word(model):
    """Return a static ``(K, V)`` topic-word matrix for visualization.

    DTM's callable ``topic_word(time)`` is averaged over time slices for generic
    static views; time-specific views call the model directly. Multilingual
    models whose callable defaults to the first language use that default view.
    """
    value = getattr(model, "topic_word")
    if callable(value):
        name = type(model).__name__
        if hasattr(model, "word_evolution") and hasattr(model, "num_times"):
            mats = [
                np.asarray(value(t), dtype=np.float64)
                for t in range(int(getattr(model, "num_times", 1) or 1))
            ]
            phi = np.mean(mats, axis=0)
        else:
            try:
                phi = np.asarray(value(), dtype=np.float64)
            except TypeError:
                raise RuntimeError(
                    f"{name}.topic_word requires a time or language argument; "
                    "use a model-specific panel or slice it first"
                ) from None
    else:
        phi = np.asarray(value, dtype=np.float64)
    if phi.ndim == 3:
        marginal = getattr(model, "topic_word_marginal", None)
        phi = (
            np.asarray(marginal, dtype=np.float64)
            if marginal is not None
            else phi.mean(axis=1)
        )
    return phi


def doc_topic(model):
    """Return the ``(N, K)`` document-topic matrix."""
    return np.asarray(call_or_value(model, "doc_topic"), dtype=np.float64)


def vocabulary(model):
    """Return the model vocabulary as a list of strings."""
    value = call_or_value(model, "vocabulary")
    return [str(x) for x in value]


def hard_labels(model):
    """Return hard document cluster assignments when the model exposes them."""
    value = getattr(model, "doc_cluster", None)
    if value is not None:
        arr = np.asarray(value)
        if arr.ndim == 1 and arr.size:
            return arr.astype(int)
    return None


def languages(model):
    """Return per-language names for multilingual models, else an empty list."""
    value = getattr(model, "languages", None)
    if value is None:
        settings = getattr(model, "settings", None)
        if isinstance(settings, dict):
            value = settings.get("languages")
    if value is None:
        return []
    return [str(x) for x in value]


def language_view(model, lang):
    """Return ``(phi_lang, vocab_lang)`` for one language of a multilingual model."""
    tw = getattr(model, "topic_word")
    phi = np.asarray(tw(lang), dtype=np.float64) if callable(tw) else np.asarray(tw, dtype=np.float64)
    voc = getattr(model, "vocabulary")
    if callable(voc):
        words = [str(x) for x in voc(lang)]
    else:
        words = [str(x) for x in voc]
    return phi, words