"""tbci: a trimmed topic-modeling toolkit with a Rust core."""

from __future__ import annotations

import importlib

from ._tbci import Corpus, CorpusBuilder, DEFAULT_TOKEN_REGEX, __version__
from ._tbci import tokenize as _rust_tokenize
from .shared.frames import align, from_dataframe
from .shared.progress import progress
from .shared.runtime import (
    blas_thread_count,
    blas_threads,
    available_memory_bytes,
)
from .shared.design import one_hot, spline, interaction
from . import shared, core, design, measure, causal, topics
from .core import STM, KeyATM, STS
from .design import DMR, GDMR, SAGE, DTM, DETM, TopicsOverTime
from .measure import LDA, CTM, Scholar, SupervisedLDA
from .topics import (
    OnlineLDA, ProdLDA, HDP, NMF, AnchorLDA, PolylingualLDA, MGLDA,
    TopicalNGrams, TensorLDA, RTM, FactorialLDA, AuthorTopic, AuthorRecipientTopic,
    SITS, SeededLDA, GuidedNMF, LabeledLDA, DiscLDA, GSDMM, PT, BTM, PA,
    ETM, GaussianLDA, KeyNMF, FASTopic, CombinedTM, ZeroShotTM, InfoCTM,
    MTM, RollingLDA, ECRTM, TSCTM, DecTM, CFDTM,
    BERTopic, Top2Vec, SemanticSignalSeparation, TopicGPT,
)

# 随包分发的 skill 在导入时按版本同步到用户目录，写盘失败不能影响建模
try:
    from ._skill_install import install as _install_skill
    _install_skill(__version__)
except Exception:  # noqa: BLE001
    pass


def tokenize(text, *, lowercase=True, stopwords=None, token_regex=None,
             min_length=1, keep_words=None, custom_stopwords=None,
             domain_dict=None):
    """Tokenize text with optional keep-word, custom stopword, and domain terms.

    ``stopwords`` accepts a language code/name or an iterable of words.
    ``keep_words`` wins over every stopword source, including
    ``custom_stopwords``. A ``domain_dict`` protects the listed terms from being
    split and keeps them in the output. The underlying implementation is
    language-neutral; use :class:`tbci.shared.tokenization.Tokenizer` for full
    Chinese jieba segmentation or a custom backend.
    """
    if domain_dict is not None:
        from .shared.tokenization import Tokenizer
        return Tokenizer(
            backend="regex", stopwords=stopwords,
            custom_stopwords=custom_stopwords, keep_words=keep_words,
            domain_dict=domain_dict, min_length=min_length, lowercase=lowercase,
            token_regex=token_regex,
        )(text)
    if keep_words is not None or custom_stopwords is not None:
        from .shared.stopwords import resolve_stopwords
        effective = resolve_stopwords(
            stopwords, custom_stopwords=custom_stopwords,
            keep_words=keep_words, lowercase=lowercase,
        )
        stopwords = list(effective) if effective is not None else None
    return _rust_tokenize(
        text, lowercase=lowercase, stopwords=stopwords,
        token_regex=token_regex, min_length=min_length,
    )

__all__ = [
    "Corpus", "CorpusBuilder", "tokenize", "DEFAULT_TOKEN_REGEX", "__version__",
    "LDA", "STM", "CTM", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "KeyATM", "STS", "Scholar", "SupervisedLDA",
    "OnlineLDA", "ProdLDA", "HDP", "NMF", "AnchorLDA", "PolylingualLDA",
    "MGLDA", "TopicalNGrams", "TensorLDA", "RTM", "FactorialLDA", "AuthorTopic",
    "AuthorRecipientTopic", "SITS", "SeededLDA", "GuidedNMF", "LabeledLDA",
    "DiscLDA", "GSDMM", "PT", "BTM", "PA", "ETM", "GaussianLDA", "KeyNMF",
    "MTM", "RollingLDA", "ECRTM", "TSCTM", "DecTM", "CFDTM",
    "FASTopic", "CombinedTM", "ZeroShotTM", "InfoCTM", "BERTopic", "Top2Vec",
    "SemanticSignalSeparation", "TopicGPT",
    "from_dataframe", "align", "one_hot", "progress", "blas_threads",
    "blas_thread_count", "available_memory_bytes",
    "core", "design", "measure", "causal", "shared", "topics",
]


def __getattr__(name):
    if name == "viz":
        module = importlib.import_module(".viz", __name__)
        globals()[name] = module
        return module
    if name in ("select", "validation", "export"):
        module = importlib.import_module("." + name, __name__)
        globals()[name] = module
        return module
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}; tbci.viz must be imported "
        "explicitly with `import tbci.viz`"
    )
