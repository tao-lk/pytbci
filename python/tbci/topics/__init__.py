"""Extended topic models ported to tbci.

All models expose the common fitted surface used across tbci: ``fit``,
``topic_word`` and ``doc_topic``. Rust-backed models accept ``Corpus`` data and
support streaming corpus construction through the shared ``from_dataframe``
path.
"""

from __future__ import annotations

from .._tbci import (
    OnlineLDA,
    ProdLDA,
    HDP,
    NMF,
    PolylingualLDA,
    MGLDA,
    TopicalNGrams,
    TensorLDA,
    RTM,
    FactorialLDA,
    AuthorTopic,
    SITS,
    SeededLDA,
    GuidedNMF,
    LabeledLDA,
    DiscLDA,
    GSDMM,
    PT,
    BTM,
    PA,
    ETM,
    GaussianLDA,
    KeyNMF,
    FASTopic,
    CombinedTM,
    ZeroShotTM,
    InfoCTM,
    BERTopic,
    Top2Vec,
    SemanticSignalSeparation,
)
from .anchor import AnchorLDA
from .art import ART, AuthorRecipientTopic
from .topicgpt import TopicGPT

__all__ = [
    "OnlineLDA",
    "ProdLDA",
    "HDP",
    "NMF",
    "AnchorLDA",
    "PolylingualLDA",
    "MGLDA",
    "TopicalNGrams",
    "TensorLDA",
    "RTM",
    "FactorialLDA",
    "AuthorTopic",
    "AuthorRecipientTopic",
    "SITS",
    "SeededLDA",
    "GuidedNMF",
    "LabeledLDA",
    "DiscLDA",
    "GSDMM",
    "PT",
    "BTM",
    "PA",
    "ETM",
    "GaussianLDA",
    "KeyNMF",
    "FASTopic",
    "CombinedTM",
    "ZeroShotTM",
    "InfoCTM",
    "BERTopic",
    "Top2Vec",
    "SemanticSignalSeparation",
    "TopicGPT",
    "ART",
]