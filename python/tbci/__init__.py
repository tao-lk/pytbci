"""tbci: a trimmed topic-modeling toolkit with a Rust core."""

from __future__ import annotations

import importlib

from ._tbci import Corpus, DEFAULT_TOKEN_REGEX, __version__, tokenize
from .shared.frames import align, from_dataframe
from .shared.design import one_hot
from . import shared, core, design, measure, causal
from .core import STM, KeyATM, STS
from .design import DMR, GDMR, SAGE, DTM, DETM, TopicsOverTime
from .measure import LDA, CTM, Scholar, SupervisedLDA

__all__ = [
    "Corpus", "tokenize", "DEFAULT_TOKEN_REGEX", "__version__",
    "LDA", "STM", "CTM", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "KeyATM", "STS", "Scholar", "SupervisedLDA",
    "from_dataframe", "align", "one_hot",
    "core", "design", "measure", "causal", "shared",
]


def __getattr__(name):
    if name == "viz":
        module = importlib.import_module(".viz", __name__)
        globals()[name] = module
        return module
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}; tbci.viz must be imported "
        "explicitly with `import tbci.viz`"
    )