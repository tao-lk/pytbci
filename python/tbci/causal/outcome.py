"""Outcome role: topic prevalence and covariate effects."""

from __future__ import annotations

import numpy as np

from ..shared.effects import estimate_effect
from ..shared.results import FrameDict
from .products import TopicOutcome, extract

__all__ = ["topic_outcome"]


def _prevalence_frame(theta, draws, ci):
    mean = theta.mean(axis=0)
    k = theta.shape[1]
    frame = {"topic": np.arange(k), "mean": mean}
    if draws is not None:
        per_draw = np.asarray(draws, dtype=np.float64).mean(axis=1)
        lo_q = (1.0 - ci) / 2.0
        hi_q = 1.0 - lo_q
        frame["ci_low"] = np.quantile(per_draw, lo_q, axis=0)
        frame["ci_high"] = np.quantile(per_draw, hi_q, axis=0)
    return FrameDict(frame)


def topic_outcome(
    model,
    *,
    corpus=None,
    X=None,
    formula=None,
    data=None,
    feature_names=None,
    nsims=25,
    seed=0,
    ci=0.95,
    external_draws=None,
):
    """Prevalence of each topic plus optional effects on covariates."""
    measurement = extract(
        model,
        corpus=corpus,
        nsims=nsims,
        seed=seed,
        external_draws=external_draws,
    )
    draws = measurement.theta_draws
    prevalence = _prevalence_frame(measurement.theta, draws, ci)

    effects = None
    if X is not None or formula is not None:
        source = draws if draws is not None else measurement.theta
        kwargs = {"ci": ci}
        if X is not None:
            kwargs["X"] = X
            if feature_names is not None:
                kwargs["feature_names"] = feature_names
        if formula is not None:
            kwargs["formula"] = formula
            kwargs["data"] = data
        effects = estimate_effect(source, **kwargs)
        if measurement.uncertainty == "none":
            for eff in effects:
                n = len(eff.feature_names)
                eff.ci_low = np.full(n, np.nan)
                eff.ci_high = np.full(n, np.nan)

    return TopicOutcome(measurement=measurement, prevalence=prevalence, effects=effects)