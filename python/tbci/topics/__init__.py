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
    MTM,
    RollingLDA,
    ECRTM,
    TSCTM,
    DecTM,
    CFDTM,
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
    "MTM",
    "RollingLDA",
    "ECRTM",
    "TSCTM",
    "DecTM",
    "CFDTM",
]

# Neural models expose an optional lazy-PyTorch backend. The default path
# remains the Rust trainer; backend="torch" resolves device="auto" lazily.
from .._tbci import (
    ProdLDA as _RustProdLDA,
    ETM as _RustETM,
    CombinedTM as _RustCombinedTM,
    ZeroShotTM as _RustZeroShotTM,
    InfoCTM as _RustInfoCTM,
    FASTopic as _RustFASTopic,
    MTM as _RustMTM,
    RollingLDA as _RustRollingLDA,
    ECRTM as _RustECRTM,
    TSCTM as _RustTSCTM,
    DecTM as _RustDecTM,
    CFDTM as _RustCFDTM,
)
from .._neural_backend import make_wrapper

ProdLDA = make_wrapper("ProdLDA", _RustProdLDA)
ETM = make_wrapper("ETM", _RustETM)
CombinedTM = make_wrapper("CombinedTM", _RustCombinedTM)
ZeroShotTM = make_wrapper("ZeroShotTM", _RustZeroShotTM)
InfoCTM = make_wrapper("InfoCTM", _RustInfoCTM)
FASTopic = make_wrapper("FASTopic", _RustFASTopic)
MTM = make_wrapper("MTM", _RustMTM, accepts_backend=True)
RollingLDA = make_wrapper("RollingLDA", _RustRollingLDA, accepts_backend=True)
ECRTM = make_wrapper("ECRTM", _RustECRTM, accepts_backend=True)
TSCTM = make_wrapper("TSCTM", _RustTSCTM, accepts_backend=True)
DecTM = make_wrapper("DecTM", _RustDecTM, accepts_backend=True)
CFDTM = make_wrapper("CFDTM", _RustCFDTM, accepts_backend=True)
