"""The public surface of ``tbci``: exact export lists and removed names."""

from __future__ import annotations

import subprocess
import sys

import pytest

import tbci


MODELS = {
    "core": ("STM", "KeyATM", "STS"),
    "design": ("DMR", "GDMR", "SAGE", "DTM", "DETM", "TopicsOverTime"),
    "measure": ("LDA", "CTM", "Scholar", "SupervisedLDA"),
}

ROOT_ALL = [
    "Corpus", "CorpusBuilder", "tokenize", "DEFAULT_TOKEN_REGEX", "__version__",
    "LDA", "STM", "CTM", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "KeyATM", "STS", "Scholar", "SupervisedLDA",
    "OnlineLDA", "ProdLDA", "HDP", "NMF", "AnchorLDA", "PolylingualLDA",
    "MGLDA", "TopicalNGrams", "TensorLDA", "RTM", "FactorialLDA",
    "AuthorTopic", "AuthorRecipientTopic", "SITS", "SeededLDA", "GuidedNMF",
    "LabeledLDA", "DiscLDA", "GSDMM", "PT", "BTM", "PA", "ETM",
    "GaussianLDA", "KeyNMF", "MTM", "RollingLDA", "ECRTM", "TSCTM", "DecTM",
    "CFDTM", "FASTopic", "CombinedTM", "ZeroShotTM", "InfoCTM", "BERTopic",
    "Top2Vec", "SemanticSignalSeparation", "TopicGPT", "from_dataframe",
    "align", "one_hot", "progress", "blas_threads", "blas_thread_count",
    "available_memory_bytes", "core", "design", "measure", "causal", "shared",
    "topics",
]

CORE_ALL = [
    "STM", "KeyATM", "STS",
    "transform", "beta_from_reference", "topic_correlation_ci", "TopicCorrelationCI",
    "time_prevalence_ci", "visualize_keywords", "refine_keywords",
    "sts_theta_samples", "sts_sentiment_samples", "sts_joint_samples",
    "estimate_effect", "EffectList", "TopicEffect", "average_marginal_effects",
    "ame", "posterior_theta_samples", "dirichlet_theta_samples",
    "composition_theta", "predicted_prevalence", "PredictedPrevalence",
    "standard_errors", "prevalence_ci", "by_strata", "top_topics", "model_family",
    "spline", "bs", "s", "interaction", "align_corpus",
    "design_matrix", "design_matrix_predict",
    "stm", "keyatm", "sts",
]

DESIGN_ALL = [
    "DMR", "GDMR", "SAGE", "DTM", "DETM", "TopicsOverTime",
    "dmr", "gdmr", "sage", "temporal",
    "one_hot", "spline", "bs", "s", "interaction", "align_corpus",
    "design_matrix", "design_matrix_predict",
    "estimate_effect", "standard_errors", "predicted_prevalence", "model_family",
]

MEASURE_ALL = [
    "LDA", "CTM", "Scholar", "SupervisedLDA",
    "blind", "representation",
    "estimate_effect", "standard_errors", "predicted_prevalence", "model_family",
]

CAUSAL_ALL = [
    "products", "outcome", "mediator", "exposure", "confounder", "mechanism",
    "TopicMeasurement", "extract", "uncertainty_level", "require_draws",
    "topic_outcome", "topic_mediator", "topic_exposure",
    "blind_topics", "cross_fit_folds", "adjusted_design",
    "sentiment_profile", "wording_contrast", "stratified_effects",
    "content_trajectory", "content_divergence", "time_trajectory",
    "estimate_effect", "standard_errors", "by_strata", "model_family",
]

SHARED_ALL = [
    "effects", "content", "results", "design", "formulas", "frames",
    "inspect", "coherence", "stopwords", "datasets",
    "estimate_effect", "EffectList", "TopicEffect", "average_marginal_effects",
    "ame", "MarginalEffect", "AverageMarginalEffects", "predicted_prevalence",
    "PredictedPrevalence", "PredictedPrevalenceList", "posterior_theta_samples",
    "dirichlet_theta_samples", "composition_theta", "standard_errors",
    "TopicPrevalence", "TopWordUncertainty", "model_family", "prevalence_ci",
    "permutation_test", "PermutationResult", "by_strata", "top_topics",
    "sts_theta_samples", "sts_sentiment_samples", "sts_joint_samples",
    "FrameDict", "KeywordDiagnostics", "TimePrevalenceCI", "StrataPrevalence",
    "one_hot", "spline", "bs", "s", "interaction", "align_corpus",
    "design_matrix", "design_matrix_predict",
    "from_dataframe", "align", "prep_documents",
    "frex", "mmr", "label_topics", "TopicLabels", "topic_table", "TopicTable",
    "topics_for_term", "topic_correlation", "TopicCorrelation", "find_thoughts",
    "find_thoughts_html", "relevance", "PyLDAvisInputs", "prepare_pyldavis",
    "check_residuals", "ResidualCheck", "align_topics", "AlignmentResult",
    "topic_stability", "topic_labels", "set_topic_labels", "topics_over_time",
    "representative_docs",
    "coherence", "coherence_ci", "CoherenceCI", "semantic_coherence",
    "embedding_coherence", "topic_diversity", "topic_semantic_diversity",
    "inverted_rbo", "exclusivity", "word_intrusion", "document_intrusion",
    "stopwords", "stopword_languages", "ENGLISH_STOPWORDS", "SENTIMENT_STOPWORDS",
    "load_gadarian", "Bunch",
]


def test_root_all_matches_contract_in_order():
    assert tbci.__all__ == ROOT_ALL


def test_subpackage_all_lists_match_contract():
    assert tbci.core.__all__ == CORE_ALL
    assert tbci.design.__all__ == DESIGN_ALL
    assert tbci.measure.__all__ == MEASURE_ALL
    assert tbci.causal.__all__ == CAUSAL_ALL
    assert tbci.shared.__all__ == SHARED_ALL


@pytest.mark.parametrize(
    "subpackage,name",
    [(pkg, name) for pkg, names in MODELS.items() for name in names],
)
def test_model_class_is_identical_at_root_and_subpackage(subpackage, name):
    sub = getattr(tbci, subpackage)
    root_cls = getattr(tbci, name)
    assert getattr(sub, name) is root_cls
    assert name in tbci.__all__
    assert name in sub.__all__


def test_model_class_submodule_matches_subpackage():
    from tbci.core import keyatm, stm, sts
    from tbci.design import dmr, gdmr, sage, temporal
    from tbci.measure import blind, representation

    assert stm.STM is tbci.STM
    assert keyatm.KeyATM is tbci.KeyATM
    assert sts.STS is tbci.STS
    assert dmr.DMR is tbci.DMR
    assert gdmr.GDMR is tbci.GDMR
    assert sage.SAGE is tbci.SAGE
    assert temporal.DTM is tbci.DTM
    assert temporal.DETM is tbci.DETM
    assert temporal.TopicsOverTime is tbci.TopicsOverTime
    assert blind.LDA is tbci.LDA
    assert blind.CTM is tbci.CTM
    assert representation.Scholar is tbci.Scholar
    assert representation.SupervisedLDA is tbci.SupervisedLDA


def test_shared_and_causal_reexports_are_identical():
    assert tbci.shared.estimate_effect is tbci.causal.estimate_effect
    assert tbci.causal.standard_errors is tbci.shared.standard_errors
    assert tbci.causal.by_strata is tbci.shared.by_strata
    assert tbci.causal.model_family is tbci.shared.model_family
    assert tbci.causal.content_trajectory is tbci.shared.content_trajectory
    assert tbci.causal.content_divergence is tbci.shared.content_divergence
    assert tbci.one_hot is tbci.shared.one_hot
    assert tbci.from_dataframe is tbci.shared.from_dataframe
    assert tbci.align is tbci.shared.align


def test_removed_package_root_names_are_absent():
    for name in (
        "LSA", "Wordfish", "TreeFieldTM", "summary", "guide", "report",
        "list_models", "enable_experimental", "select_model",
        "bootstrap_stability", "search_k", "quality_frontier", "plot_report",
    ):
        assert not hasattr(tbci, name), name


def test_removed_result_containers_are_absent():
    assert not hasattr(tbci.shared.results, "QualityFrontier")
    assert not hasattr(tbci.shared.results, "BootstrapStability")
    assert not hasattr(tbci.shared.results, "GroupPrevalenceCI")
    assert not hasattr(tbci, "FrameDict")


def test_viz_is_lazy_and_missing_attributes_name_the_explicit_import():
    code = (
        "import sys, tbci\n"
        "assert 'viz' not in tbci.__all__\n"
        "assert 'tbci.viz' not in sys.modules\n"
        "assert 'viz' not in tbci.__dict__\n"
        "viz = tbci.viz\n"
        "assert 'tbci.viz' in sys.modules\n"
        "assert tbci.__dict__['viz'] is viz\n"
        "try:\n"
        "    tbci.definitely_not_a_public_name\n"
        "except AttributeError as exc:\n"
        "    assert 'tbci.viz' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('missing attribute did not raise')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr