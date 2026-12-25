"""Mediator role: content-covariate reading of topic wording."""

from __future__ import annotations

from ..shared.content import content_divergence, group_topic_word
from .products import MediatorResult, extract

__all__ = ["topic_mediator"]

_CONTENT_MODELS = ("STM", "STS", "SAGE")


def topic_mediator(
    model,
    *,
    corpus=None,
    anchor_words=None,
    groups=None,
    nsims=25,
    seed=0,
    external_draws=None,
):
    """Read group-specific topic wording as a candidate mediator."""
    measurement = extract(
        model,
        corpus=corpus,
        nsims=nsims,
        seed=seed,
        external_draws=external_draws,
    )
    cls = type(model).__name__
    content_words = None
    word_contrast = None
    if cls in _CONTENT_MODELS:
        levels = groups if cls == "STS" else None
        try:
            content_words = group_topic_word(model, levels=levels)
        except Exception as exc:
            content_words = None
            note = f"content words unavailable: {exc}"
        else:
            note = "content words read from group-specific topic-word structure"
        if cls == "SAGE":
            word_contrast = content_divergence(
                model,
                groups=groups,
                anchor_words=anchor_words,
            )
            note = "SAGE wording contrast from shared.content.content_divergence"
    else:
        note = f"{cls} has no content covariate"
    return MediatorResult(
        measurement=measurement,
        content_words=content_words,
        word_contrast=word_contrast,
        note=note,
    )