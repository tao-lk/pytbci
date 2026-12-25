"""Per-model capability descriptor for the visualization toolkit."""

from __future__ import annotations

from dataclasses import dataclass

_CONTENT_COVARIATE = {"STM", "STS", "SAGE"}
_NO_THETA_POSTERIOR = {"DTM", "DETM", "TopicsOverTime", "Scholar"}
_WORD_MODES = ["prob", "frex", "lift", "score", "relevance"]


@dataclass(frozen=True)
class Capabilities:
    """What a fitted model supports, so panels disable or relabel off it."""

    name: str
    content_covariate: bool
    theta_posterior: str

    @property
    def prob_simplex_words(self) -> bool:
        return True

    @property
    def soft_theta(self) -> bool:
        return True

    @property
    def word_weight_label(self) -> str:
        return "P(w | topic)"

    @property
    def word_modes(self) -> list:
        return list(_WORD_MODES)


def capabilities(model) -> Capabilities:
    """Infer the capability descriptor for a fitted model."""
    name = type(model).__name__
    return Capabilities(
        name=name,
        content_covariate=name in _CONTENT_COVARIATE,
        theta_posterior="none" if name in _NO_THETA_POSTERIOR else "posterior",
    )
