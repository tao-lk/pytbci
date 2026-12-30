"""Public surface contract for the trimmed tbci package."""

from __future__ import annotations

import tbci


EXPECTED_ALL = [
    "Corpus", "CorpusBuilder", "tokenize", "DEFAULT_TOKEN_REGEX", "__version__",
    "LDA", "STM", "CTM", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "KeyATM", "STS", "Scholar", "SupervisedLDA",
    "OnlineLDA", "ProdLDA", "HDP", "NMF", "AnchorLDA", "PolylingualLDA",
    "MGLDA", "TopicalNGrams", "TensorLDA", "RTM", "FactorialLDA",
    "AuthorTopic", "AuthorRecipientTopic", "SITS", "SeededLDA", "GuidedNMF",
    "LabeledLDA", "DiscLDA", "GSDMM", "PT", "BTM", "PA", "ETM",
    "GaussianLDA", "KeyNMF", "MTM", "RollingLDA", "ECRTM", "TSCTM", "DecTM",
    "CFDTM", "FASTopic", "CombinedTM", "ZeroShotTM", "InfoCTM", "BERTopic",
    "Top2Vec", "SemanticSignalSeparation", "TopicGPT",
    "from_dataframe", "align", "one_hot", "progress", "blas_threads",
    "blas_thread_count", "available_memory_bytes",
    "core", "design", "measure", "causal", "shared", "topics",
]


def test_root_all_matches_contract():
    assert tbci.__all__ == EXPECTED_ALL


def test_model_classes_are_same_object_in_root_and_subpackage():
    pairs = [
        (tbci.STM, tbci.core.STM, tbci.core.stm.STM),
        (tbci.KeyATM, tbci.core.KeyATM, tbci.core.keyatm.KeyATM),
        (tbci.STS, tbci.core.STS, tbci.core.sts.STS),
        (tbci.DMR, tbci.design.DMR, tbci.design.dmr.DMR),
        (tbci.GDMR, tbci.design.GDMR, tbci.design.gdmr.GDMR),
        (tbci.SAGE, tbci.design.SAGE, tbci.design.sage.SAGE),
        (tbci.DTM, tbci.design.DTM, tbci.design.temporal.DTM),
        (tbci.DETM, tbci.design.DETM, tbci.design.temporal.DETM),
        (tbci.TopicsOverTime, tbci.design.TopicsOverTime, tbci.design.temporal.TopicsOverTime),
        (tbci.LDA, tbci.measure.LDA, tbci.measure.blind.LDA),
        (tbci.CTM, tbci.measure.CTM, tbci.measure.blind.CTM),
        (tbci.Scholar, tbci.measure.Scholar, tbci.measure.representation.Scholar),
        (tbci.SupervisedLDA, tbci.measure.SupervisedLDA, tbci.measure.representation.SupervisedLDA),
    ]
    for root, sub, mod in pairs:
        assert root is sub is mod


def test_shared_estimate_effect_matches_core():
    assert tbci.shared.estimate_effect is tbci.core.estimate_effect


def test_removed_names_are_absent_from_root():
    for name in ("summary", "guide"):
        assert not hasattr(tbci, name)