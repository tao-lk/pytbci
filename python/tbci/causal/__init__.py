"""Five-role causal adaptation layer over tbci topic measurements."""

from __future__ import annotations

from . import adapters, confounder, exposure, mechanism, mediator, outcome, products
from .products import TopicMeasurement, extract, require_draws, uncertainty_level
from .outcome import topic_outcome
from .mediator import topic_mediator
from .exposure import topic_exposure
from .confounder import adjusted_design, blind_topics, cross_fit_folds
from .mechanism import (
    content_divergence,
    content_trajectory,
    sentiment_profile,
    stratified_effects,
    time_trajectory,
    wording_contrast,
)
from ..shared.effects import by_strata, estimate_effect, model_family, standard_errors

__all__ = [
    "products", "outcome", "mediator", "exposure", "confounder", "mechanism",
    "TopicMeasurement", "extract", "uncertainty_level", "require_draws",
    "topic_outcome", "topic_mediator", "topic_exposure",
    "blind_topics", "cross_fit_folds", "adjusted_design",
    "sentiment_profile", "wording_contrast", "stratified_effects",
    "content_trajectory", "content_divergence", "time_trajectory",
    "estimate_effect", "standard_errors", "by_strata", "model_family",
]