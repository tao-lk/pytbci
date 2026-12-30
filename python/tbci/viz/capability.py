"""Per-model capability descriptor for the visualization toolkit."""

from __future__ import annotations

from dataclasses import dataclass

_CONTENT_COVARIATE = {"STM", "STS", "SAGE"}
_NO_THETA_POSTERIOR = {
    "DTM", "DETM", "TopicsOverTime", "Scholar",
    "AnchorLDA", "NMF", "GSDMM", "BERTopic", "Top2Vec", "TopicGPT",
    "SemanticSignalSeparation", "KeyNMF",
}
_CTFIDF_WORDS = {"BERTopic", "Top2Vec", "TopicGPT"}
_WORD_MODES = ["prob", "frex", "lift", "score", "relevance"]


@dataclass(frozen=True)
class Capabilities:
    """What a fitted model supports, so panels disable or relabel off it."""

    name: str
    content_covariate: bool
    theta_posterior: str
    word_simplex: bool = True
    hard_cluster: bool = False

    @property
    def prob_simplex_words(self) -> bool:
        return self.word_simplex

    @property
    def soft_theta(self) -> bool:
        return not self.hard_cluster

    @property
    def word_weight_label(self) -> str:
        return "P(w | topic)" if self.word_simplex else "c-TF-IDF weight"

    @property
    def word_modes(self) -> list:
        return list(_WORD_MODES)


def capabilities(model) -> Capabilities:
    """Infer the capability descriptor for a fitted model."""
    name = type(model).__name__
    hard = name == "GSDMM"
    if name == "TopicGPT":
        assignment = getattr(model, "assignment", None)
        hard = str(assignment or "soft").lower() == "hard"
    return Capabilities(
        name=name,
        content_covariate=name in _CONTENT_COVARIATE,
        theta_posterior="none" if name in _NO_THETA_POSTERIOR else "posterior",
        word_simplex=name not in _CTFIDF_WORDS,
        hard_cluster=hard,
    )