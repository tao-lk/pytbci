"""DMR, the Dirichlet-multinomial regression topic model."""
from __future__ import annotations

from .._tbci import DMR
from ..shared.design import one_hot

__all__ = ["DMR", "one_hot"]
