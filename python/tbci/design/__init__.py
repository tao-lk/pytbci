"""Design-covariate topic models."""

from __future__ import annotations

from . import dmr, gdmr, sage, temporal
from .dmr import DMR
from .gdmr import GDMR
from .sage import SAGE
from .temporal import DETM, DTM, TopicsOverTime
from ..shared.design import (
    align_corpus,
    bs,
    design_matrix,
    design_matrix_predict,
    interaction,
    one_hot,
    s,
    spline,
)
from ..shared.effects import (
    estimate_effect,
    model_family,
    predicted_prevalence,
    standard_errors,
)

__all__ = [
    "DMR", "GDMR", "SAGE", "DTM", "DETM", "TopicsOverTime",
    "dmr", "gdmr", "sage", "temporal",
    "one_hot", "spline", "bs", "s", "interaction", "align_corpus",
    "design_matrix", "design_matrix_predict",
    "estimate_effect", "standard_errors", "predicted_prevalence", "model_family",
]