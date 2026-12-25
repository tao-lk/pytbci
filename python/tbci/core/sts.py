"""STS, the sentiment-discourse extension of STM."""
from __future__ import annotations

from .._tbci import STS
from ..shared.effects import (
    composition_theta, posterior_theta_samples,
    sts_joint_samples, sts_sentiment_samples, sts_theta_samples,
)

__all__ = ["STS", "sts_theta_samples", "sts_sentiment_samples",
           "sts_joint_samples", "composition_theta", "posterior_theta_samples"]
