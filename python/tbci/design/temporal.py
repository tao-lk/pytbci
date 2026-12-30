"""Temporal topic models: DTM, DETM, and TopicsOverTime."""
from __future__ import annotations

from .._tbci import DETM as _RustDETM, DTM, TopicsOverTime
from .._neural_backend import make_wrapper

DETM = make_wrapper("DETM", _RustDETM)

__all__ = ["DTM", "DETM", "TopicsOverTime"]

