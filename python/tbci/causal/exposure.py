"""Exposure role: topic exposure, external outcome, and adjusted design."""

from __future__ import annotations

from .confounder import adjusted_design
from .products import ExposureResult, _check_external, extract

__all__ = ["topic_exposure"]

_NO_MI_MODELS = ("DTM", "DETM", "TopicsOverTime", "Scholar")


def topic_exposure(
    model,
    *,
    corpus=None,
    outcome=None,
    covariates=None,
    nsims=25,
    seed=0,
    external_draws=None,
):
    """Topic exposure design without fitting any regression.

    ``outcome`` is stored untouched; callers analyze it elsewhere.
    """
    measurement = extract(
        model,
        corpus=corpus,
        nsims=nsims,
        seed=seed,
        external_draws=external_draws,
    )
    if measurement.theta_draws is None and external_draws is None:
        cls = type(model).__name__
        listed = ", ".join(_NO_MI_MODELS)
        raise ValueError(
            f"{cls} has no theta posterior for multiple imputation of topic exposure; "
            f"models without topic-proportion draws ({listed}) require external_draws "
            "from an external bootstrap"
        )
    if measurement.theta_draws is not None and external_draws is not None:
        _check_external(external_draws, measurement.theta.shape[0], measurement.theta.shape[1])

    design = None
    design_names = None
    if covariates is not None:
        design, design_names = adjusted_design(covariates)
    return ExposureResult(
        measurement=measurement,
        outcome=outcome,
        design=design,
        design_names=design_names,
    )