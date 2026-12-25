"""Core supervised and keyword-guided topic models."""

from __future__ import annotations

from . import keyatm, stm, sts
STM = stm.STM
TopicCorrelationCI = stm.TopicCorrelationCI
beta_from_reference = stm.beta_from_reference
topic_correlation_ci = stm.topic_correlation_ci
transform = stm.transform
KeyATM = keyatm.KeyATM
refine_keywords = keyatm.refine_keywords
time_prevalence_ci = keyatm.time_prevalence_ci
visualize_keywords = keyatm.visualize_keywords
STS = sts.STS
sts_joint_samples = sts.sts_joint_samples
sts_sentiment_samples = sts.sts_sentiment_samples
sts_theta_samples = sts.sts_theta_samples
from ..shared.effects import (
    EffectList,
    PredictedPrevalence,
    TopicEffect,
    ame,
    average_marginal_effects,
    by_strata,
    composition_theta,
    dirichlet_theta_samples,
    estimate_effect,
    model_family,
    posterior_theta_samples,
    predicted_prevalence,
    prevalence_ci,
    standard_errors,
    top_topics,
)
from ..shared.design import (
    align_corpus,
    bs,
    design_matrix,
    design_matrix_predict,
    interaction,
    s,
    spline,
)

__all__ = [
    "STM", "KeyATM", "STS",
    "transform", "beta_from_reference", "topic_correlation_ci", "TopicCorrelationCI",
    "time_prevalence_ci", "visualize_keywords", "refine_keywords",
    "sts_theta_samples", "sts_sentiment_samples", "sts_joint_samples",
    "estimate_effect", "EffectList", "TopicEffect", "average_marginal_effects",
    "ame", "posterior_theta_samples", "dirichlet_theta_samples",
    "composition_theta", "predicted_prevalence", "PredictedPrevalence",
    "standard_errors", "prevalence_ci", "by_strata", "top_topics", "model_family",
    "spline", "bs", "s", "interaction", "align_corpus",
    "design_matrix", "design_matrix_predict",
    "stm", "keyatm", "sts",
]