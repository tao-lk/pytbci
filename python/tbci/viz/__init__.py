"""tbci.viz -- a disciplined, manuscript-first visualization toolkit.

Each view is a :class:`~tbci.viz.base.Panel`: it reads a model's analysis
surface plus a per-model capability descriptor and exposes three renderers --
``.to_frame()`` (the numbers, always), ``.to_png()`` (matplotlib, for papers), and
``.to_html()`` (Plotly, for the few views interaction genuinely helps). The
statistics and labels switch on the descriptor, so a c-TF-IDF ``topic_word`` is
never mislabeled a probability and a confidence interval is never drawn where
there is no posterior to draw it from.

    import tbci.viz as viz
    viz.coherence_frontier(model, texts).to_png("quality.png")
    viz.effect_plot(model, corpus, formula="~ year", data=meta).to_png("effects.pdf")
    viz.term_barchart(model, topic=3, mode="frex").to_frame()
"""

from __future__ import annotations

from .base import Panel
from .theme import (
    available_languages,
    available_palettes,
    get_language,
    get_palette,
    set_language,
    set_palette,
)
from .publication import (
    ExportResult,
    audit_figure,
    audit_verdict,
    available_journals,
    export_figure,
    journal_spec,
)
from .capability import Capabilities, capabilities
from .quality import CoherenceFrontier, SearchK
from .effect import EffectPlot
from .prevalence import PrevalencePlot
from .terms import TermBarchart, TopicSimilarity, term_topic_browser
from .distributions import (
    WordCloud,
    WordProbabilityHistogram,
    TopicBubble,
    TopicDocumentHistogram,
    word_cloud,
    word_probability_histogram,
    topic_bubble,
    topic_document_histogram,
)
from .model_views import (
    DynamicTermEvolution,
    TopicTimeDensity,
    EffectHeatmap,
    CoefficientBar,
    ContentVariation,
    SentimentWording,
    GDMRResponse,
    DynamicPrevalence,
    dynamic_term_evolution,
    topic_time_density,
    effect_heatmap,
    content_variation,
    sentiment_wording,
    gdmr_response,
    dynamic_prevalence,
)
from .special import (
    CrossLingualTermComparison,
    HierarchicalTopicMatrix,
    cross_lingual_term_comparison as _cross_lingual_term_comparison,
    hierarchical_topic_matrix as _hierarchical_topic_matrix,
)
from .health import TopicHealth
from .groups import PrevalenceHeatmap
from .temporal import TopicsOverTime
from .correlation import TopicCorrelation
from .embedding_map import DocumentMap
from .inspector import DocumentInspector
from .content import ContentCovariate
from .dashboard import Dashboard, dashboard
from .permtest import PermutationTestPlot
from .crossval import CrossValidationPlot
from .causal import (
    BalancePlot,
    CATEPlot,
    CoefPlot,
    EventStudyPlot,
    PropensityOverlapPlot,
    RDPlot,
    SyntheticControlPlot,
    balance_plot,
    cate_plot,
    coef_plot,
    event_study_plot,
    propensity_overlap_plot,
    rd_plot,
    synthetic_control_plot,
)
from .measurement import (
    AttenuationPlot,
    MeasurementErrorSensitivityPlot,
    ReliabilityPlot,
    RubinDiagnosticsPlot,
    ValidationDebiasingPlot,
    attenuation_plot,
    measurement_error_sensitivity_plot,
    reliability_plot,
    rubin_diagnostics_plot,
    validation_debiasing_plot,
)
from .modern_did import ModernDIDPlot, modern_did_plot
from .sem import SEMPathPlot, SEMSummaryPlot, sem_path_plot, sem_summary_plot
from .graph import CausalGraphPlot, causal_graph_plot
from .heterogeneity import HeterogeneityPlot, heterogeneity_plot
from .diagnostics import (
    DesignDiagnosticsPlot,
    EstimatePlot,
    IVDiagnosticsPlot,
    RandomizationBalancePlot,
    RandomizationInferencePlot,
    SensitivityContourPlot,
    SensitivityPlot,
    design_diagnostics_plot,
    estimate_plot,
    iv_diagnostics_plot,
    randomization_balance_plot,
    randomization_inference_plot,
    sensitivity_contour_plot,
    sensitivity_plot,
)


def cross_lingual_term_comparison(model, **kwargs) -> CrossLingualTermComparison:
    """Compare leading words of one aligned topic across languages."""
    return CrossLingualTermComparison(model, **kwargs)


def hierarchical_topic_matrix(model) -> HierarchicalTopicMatrix:
    """Super-topic to sub-topic distribution matrix for PA."""
    return HierarchicalTopicMatrix(model)


def coherence_frontier(model, texts=None, *, n=10, coherence_type=None, **kwargs) -> CoherenceFrontier:
    """Per-topic coherence vs exclusivity (size = prevalence)."""
    return CoherenceFrontier(model, texts, n=n, coherence_type=coherence_type, **kwargs)


def search_k(rows, **kwargs) -> SearchK:
    """Coherence / exclusivity / perplexity across K.

    Pass the rows from :func:`tbci.select.search_k` or any iterable of rows with a
    ``k`` column.
    """
    return SearchK(rows, **kwargs)


def effect_plot(model, corpus=None, **kwargs) -> EffectPlot:
    """One covariate's effect on each topic's prevalence, with well-calibrated CIs."""
    return EffectPlot(model, corpus, **kwargs)


def predicted_prevalence_plot(model, *, results, ci_level=0.95, **kwargs) -> PrevalencePlot:
    """Predicted topic prevalence at covariate values, with simulation-based CIs.

    Pass the output of :func:`tbci.predicted_prevalence` as ``results``.
    Renders a forest plot for ``at`` / ``contrast`` mode and a curve-and-band
    plot for ``continuous`` mode.
    """
    return PrevalencePlot(model, results=results, ci_level=ci_level, **kwargs)


def term_barchart(model, *, topic, mode="prob", n=10, texts=None, error_bars=False, **kwargs) -> TermBarchart:
    """Top words of one topic as a weighted bar chart (mode = prob/frex/lift/...)."""
    return TermBarchart(model, topic=topic, mode=mode, n=n, texts=texts,
                        error_bars=error_bars, **kwargs)


def topic_similarity(model, **kwargs) -> TopicSimilarity:
    """Seriated K x K topic-similarity heatmap (the disciplined pyLDAvis overview)."""
    return TopicSimilarity(model, **kwargs)


def topic_health(model, *, min_mass_frac=0.01, dup_threshold=0.9, **kwargs) -> TopicHealth:
    """Dead (near-zero-mass) and duplicate (near-identical φ) topics, flagged."""
    return TopicHealth(model, min_mass_frac=min_mass_frac,
                       dup_threshold=dup_threshold, **kwargs)


def prevalence_heatmap(model, groups, **kwargs) -> PrevalenceHeatmap:
    """Mean topic prevalence across the levels of a grouping variable."""
    return PrevalenceHeatmap(model, groups, **kwargs)


def topics_over_time(model, timestamps, **kwargs) -> TopicsOverTime:
    """Per-topic prevalence trajectories as small multiples (with optional CIs)."""
    return TopicsOverTime(model, timestamps, **kwargs)


def topic_correlation(model, *, method="clr", **kwargs) -> TopicCorrelation:
    """Compositionally-aware topic correlation (clr / partial / η-space / raw), 0-centered map."""
    return TopicCorrelation(model, method=method, **kwargs)


def document_map(model, doc_embeddings=None, *, method="pca", **kwargs) -> DocumentMap:
    """A 2-D projection of the document cloud.

    ``method`` is ``"pca"``, ``"umap"``, ``"tsne"``, or ``"raw"`` for direct 2-D
    coordinates. Pass ``projection=callable`` to project through an external library.
    """
    return DocumentMap(model, doc_embeddings, method=method, **kwargs)


def document_inspector(model, texts, *, doc, **kwargs) -> DocumentInspector:
    """One document: its θ mixture, words shaded by topic attribution, neighbors."""
    return DocumentInspector(model, texts, doc=doc, **kwargs)


def content_covariate(model, *, topic, n=10, **kwargs) -> ContentCovariate:
    """One topic's wording across STM/SAGE content-covariate groups, p(w|topic,group)."""
    return ContentCovariate(model, topic=topic, n=n, **kwargs)


def permutation_test_plot(results, *, covariate_name=None, **kwargs) -> PermutationTestPlot:
    """Observed effect vs permutation null, one subplot per topic.

    Pass the output of :func:`tbci.permutation_test` as ``results``.
    """
    return PermutationTestPlot(results, covariate_name=covariate_name, **kwargs)


def plot_cv(result, **kwargs) -> CrossValidationPlot:
    """Cross-validation results as a figure.

    Pass the output of :func:`tbci.validation.cross_validate`. Renders per-fold
    quality metrics for the topic path, or out-of-fold calibration plus per-fold
    RMSE and R2 spread for the supervised path.
    """
    return CrossValidationPlot(result, **kwargs)


__all__ = [
    "Panel",
    "available_languages",
    "get_language",
    "set_language",
    "available_palettes",
    "get_palette",
    "set_palette",
    "available_journals",
    "journal_spec",
    "audit_figure",
    "audit_verdict",
    "export_figure",
    "ExportResult",
    "Capabilities",
    "capabilities",
    "CoherenceFrontier",
    "SearchK",
    "EffectPlot",
    "PrevalencePlot",
    "TermBarchart",
    "TopicSimilarity",
    "WordCloud",
    "WordProbabilityHistogram",
    "TopicBubble",
    "TopicDocumentHistogram",
    "word_cloud",
    "word_probability_histogram",
    "topic_bubble",
    "topic_document_histogram",
    "DynamicTermEvolution",
    "TopicTimeDensity",
    "EffectHeatmap",
    "CoefficientBar",
    "ContentVariation",
    "SentimentWording",
    "GDMRResponse",
    "DynamicPrevalence",
    "dynamic_term_evolution",
    "topic_time_density",
    "effect_heatmap",
    "content_variation",
    "sentiment_wording",
    "gdmr_response",
    "dynamic_prevalence",
    "TopicHealth",
    "PrevalenceHeatmap",
    "TopicsOverTime",
    "TopicCorrelation",
    "DocumentMap",
    "DocumentInspector",
    "ContentCovariate",
    "CrossLingualTermComparison",
    "HierarchicalTopicMatrix",
    "coherence_frontier",
    "search_k",
    "effect_plot",
    "predicted_prevalence_plot",
    "term_barchart",
    "topic_similarity",
    "topic_health",
    "prevalence_heatmap",
    "topics_over_time",
    "topic_correlation",
    "document_map",
    "document_inspector",
    "content_covariate",
    "cross_lingual_term_comparison",
    "hierarchical_topic_matrix",
    "term_topic_browser",
    "Dashboard",
    "dashboard",
    "PermutationTestPlot",
    "permutation_test_plot",
    "CrossValidationPlot",
    "plot_cv",
    "CoefPlot",
    "EventStudyPlot",
    "RDPlot",
    "PropensityOverlapPlot",
    "BalancePlot",
    "CATEPlot",
    "SyntheticControlPlot",
    "coef_plot",
    "event_study_plot",
    "rd_plot",
    "propensity_overlap_plot",
    "balance_plot",
    "cate_plot",
    "synthetic_control_plot",
    "ReliabilityPlot",
    "AttenuationPlot",
    "ValidationDebiasingPlot",
    "MeasurementErrorSensitivityPlot",
    "RubinDiagnosticsPlot",
    "reliability_plot",
    "attenuation_plot",
    "validation_debiasing_plot",
    "measurement_error_sensitivity_plot",
    "rubin_diagnostics_plot",
    "ModernDIDPlot",
    "modern_did_plot",
    "SEMPathPlot",
    "SEMSummaryPlot",
    "sem_path_plot",
    "sem_summary_plot",
    "CausalGraphPlot",
    "causal_graph_plot",
    "HeterogeneityPlot",
    "heterogeneity_plot",
    "EstimatePlot",
    "RandomizationInferencePlot",
    "RandomizationBalancePlot",
    "IVDiagnosticsPlot",
    "SensitivityPlot",
    "SensitivityContourPlot",
    "DesignDiagnosticsPlot",
    "estimate_plot",
    "randomization_inference_plot",
    "randomization_balance_plot",
    "iv_diagnostics_plot",
    "sensitivity_plot",
    "sensitivity_contour_plot",
    "design_diagnostics_plot",
]
