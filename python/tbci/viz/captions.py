"""Default bilingual captions for standalone visualization panels."""

from __future__ import annotations

from . import theme

DEFAULT_CAPTIONS = {
    "DocumentInspector": (
        "Topic mix, shaded tokens and nearest documents for one fitted corpus row.",
        "单篇文档的主题构成、词项着色与近邻文档对照。",
    ),
    "EffectPlot": (
        "Topic prevalence coefficients with intervals where the model exposes a posterior.",
        "主题流行率系数与区间，无后验模型只显示点估计。",
    ),
    "TopicCorrelation": (
        "Pairwise theme correlation after ordering topics by hierarchical similarity.",
        "按层次相似度排序后的主题成对相关结构。",
    ),
    "TopicHealth": (
        "Topic mass share and overlap flags identify weak or near-duplicate themes.",
        "主题质量占比与重叠标记用于识别弱主题和近重复主题。",
    ),
    "WordCloud": (
        "Font size scales with within-topic word probability.",
        "字号随主题内词项概率缩放。",
    ),
    "WordProbabilityHistogram": (
        "Word probabilities concentrate in a few terms and leave a long right tail.",
        "主题词概率集中在少数词项，右侧保留长尾。",
    ),
    "TopicBubble": (
        "Bubble position, size and colour summarize topic prevalence and exclusivity.",
        "气泡位置、大小与颜色概括主题流行率和排他性。",
    ),
    "TopicDocumentHistogram": (
        "Document counts by dominant topic; shares sum to one across topics.",
        "按主导主题统计的文档数量，各主题占比合计为一。",
    ),
    "ContentCovariate": (
        "Word distributions within one topic across content covariate groups.",
        "同一主题在不同内容协变量分组中的词项分布。",
    ),
    "PrevalenceHeatmap": (
        "Mean topic share within each group; cell values follow the fitted proportions.",
        "各分组内的主题占比均值，单元格数值来自拟合比例。",
    ),
    "DocumentMap": (
        "Each point is one document positioned by topic geometry or document embeddings.",
        "每个点代表一篇文档，位置来自主题几何或文档嵌入。",
    ),
    "CoherenceFrontier": (
        "Topic coherence, exclusivity and prevalence shown together for quality review.",
        "联合展示主题一致性、排他性与流行率以辅助质量审查。",
    ),
    "SearchK": (
        "Coherence, exclusivity and held-out perplexity across candidate topic counts.",
        "不同候选主题数下的一致性、排他性与留出困惑度。",
    ),
    "TermBarchart": (
        "Bars show within-topic word weight; pale marks compare corpus frequency.",
        "条形表示主题内词项权重，浅色标记对照语料词频。",
    ),
    "TopicSimilarity": (
        "Similarity after hierarchical leaf ordering; darker cells mark closer profiles.",
        "层次聚类排序后的主题相似度，颜色越深表示分布越接近。",
    ),
    "CrossValidationPlot": (
        "Fold-level stability and predictive fit for the fitted topic model.",
        "主题模型在各折上的稳定性与预测表现。",
    ),
    "DynamicTermEvolution": (
        "Within-topic word probabilities tracked across ordered time slices.",
        "主题内词项概率随有序时间切片的演化。",
    ),
    "TopicTimeDensity": (
        "TopicsOverTime Beta densities over the observed time range.",
        "TopicsOverTime在观测时间范围内的Beta时间密度。",
    ),
    "EffectHeatmap": (
        "Signed coefficient matrix; diverging colour marks the direction of each effect.",
        "带符号系数矩阵，发散色带标示各效应的方向。",
    ),
    "CoefficientBar": (
        "Topic coefficients with intervals where available.",
        "主题系数及模型可提供的区间。",
    ),
    "ContentVariation": (
        "Within-topic word shifts across content groups under the fitted model.",
        "拟合模型下同一主题在不同内容分组间的词项变化。",
    ),
    "SentimentWording": (
        "Words associated with high and low topic sentiment levels.",
        "主题高情感与低情感水平对应的代表性词项。",
    ),
    "GDMRResponse": (
        "Topic prevalence as a continuous function of one metadata covariate.",
        "主题流行率随单个连续元数据协变量的变化。",
    ),
    "DynamicPrevalence": (
        "Topic prevalence by time state under the dynamic KeyATM specification.",
        "动态KeyATM设定下各主题在不同时间状态中的流行率。",
    ),
    "CoefPlot": (
        "Model coefficients with confidence intervals and a zero reference line.",
        "模型系数、置信区间与零参考线。",
    ),
    "EventStudyPlot": (
        "Event-time coefficients relative to the reference period.",
        "相对参考期的事件时间系数。",
    ),
    "RDPlot": (
        "Outcome against the running variable with separate fits on each side of the cutoff.",
        "结局变量随运行变量的变化，并在断点两侧分别拟合。",
    ),
    "PropensityOverlapPlot": (
        "Treated and control propensity distributions show the common support region.",
        "处理组与对照组的倾向得分分布展示共同支撑区域。",
    ),
    "BalancePlot": (
        "Standardized mean differences before and after matching.",
        "匹配前后的标准化均值差异。",
    ),
    "CATEPlot": (
        "Estimated conditional treatment effects across the sample and one covariate.",
        "样本内条件处理效应及随单个协变量的变化。",
    ),
    "SyntheticControlPlot": (
        "Observed treated trajectory against the synthetic counterfactual and their gap.",
        "处理单位观测轨迹、合成反事实轨迹与两者差距。",
    ),
    "PrevalencePlot": (
        "Predicted topic prevalence with intervals where the model exposes a posterior.",
        "预测主题流行率与区间，无后验模型只显示点估计。",
    ),
    "TopicsOverTime": (
        "Mean topic share over periods with ribbons or peaks reflecting uncertainty.",
        "各时期主题占比均值，并以条带或峰值显示不确定性。",
    ),
    "PermutationTestPlot": (
        "Observed topic-covariate association against the permutation null.",
        "观测主题协变量关联与置换零分布对照。",
    ),
    "ReliabilityPlot": (
        "Reliability of observed, repeated or text-derived scores against a reference level.",
        "观测评分、重复测量或文本派生评分的信度与参考水平对照。",
    ),
    "AttenuationPlot": (
        "Uncorrected and attenuation-corrected coefficients with intervals.",
        "未校正与衰减校正后的系数及置信区间。",
    ),
    "ValidationDebiasingPlot": (
        "Labeled-only and validation-debiased estimates from external scores.",
        "外部评分在仅用标注样本与验证集纠偏下的估计对照。",
    ),
    "MeasurementErrorSensitivityPlot": (
        "Corrected effects and intervals over a grid of assumed reliability values.",
        "校正后效应与区间随假设信度变化的曲线。",
    ),
    "RubinDiagnosticsPlot": (
        "Within and between variance components plus missing-information shares under Rubin pooling.",
        "Rubin合并下的组内组间方差构成与缺失信息比例。",
    ),
    "ModernDIDPlot": (
        "Event-study paths, cohort estimates or bootstrap draws from modern DID estimators.",
        "现代倍差法估计量的事件研究路径、队列估计或自助抽样分布。",
    ),
    "SEMPathPlot": (
        "Structural paths, measurement loadings and residual covariances in one path diagram.",
        "同一路径图中的结构路径、测量载荷与残差协方差。",
    ),
    "SEMSummaryPlot": (
        "Fit indices, reliability diagnostics and explained variance for structural equation models.",
        "结构方程模型的拟合指标、信效度诊断与解释方差。",
    ),
    "CausalGraphPlot": (
        "Learned directed, undirected and bidirected edges among observed variables.",
        "观测变量之间学习得到的定向、无向与双向边。",
    ),
    "HeterogeneityPlot": (
        "Subgroup, GATES, interaction and BLP summaries of treatment-effect heterogeneity.",
        "处理效应异质性的分组、GATES、交互与BLP摘要。",
    ),
    "EstimatePlot": (
        "Single effect estimate with interval and sample counts.",
        "单个效应估计、置信区间与样本数量。",
    ),
    "RandomizationInferencePlot": (
        "Observed statistic against the permutation or placebo null distribution.",
        "观测统计量与置换或安慰剂零分布的对照。",
    ),
    "RandomizationBalancePlot": (
        "Normalized covariate differences across randomized arms with reference thresholds.",
        "随机化各组协变量的标准化差异与参考阈值。",
    ),
    "IVDiagnosticsPlot": (
        "Instrument strength statistics and weak-instrument-robust confidence sets.",
        "工具变量强度统计量与弱工具稳健置信集。",
    ),
    "SensitivityPlot": (
        "Baseline and bias-adjusted estimates under omitted-variable benchmarking.",
        "遗漏变量基准下的基准估计与偏误调整后估计。",
    ),
    "SensitivityContourPlot": (
        "Adjusted estimates over partial-R2 planes with the sign-reversal contour.",
        "偏R²平面上的调整后估计与方向反转等值线。",
    ),
    "DesignDiagnosticsPlot": (
        "Pre-trend sensitivity, RD density and RD covariate or placebo diagnostics.",
        "事前趋势敏感性、断点密度与断点协变量或安慰剂诊断。",
    ),
}


def _uncertainty_suffix(panel, cls_name, text):
    if cls_name not in (
        "EffectPlot", "PrevalencePlot", "TopicsOverTime", "PrevalenceHeatmap",
    ):
        return text
    level = getattr(panel, "ci_level", None)
    if level is None:
        return text
    has_interval = getattr(
        panel, "has_ci", getattr(panel, "_use_interval", True),
    )
    if has_interval is False:
        return text
    try:
        percentage = f"{float(level):.0%}"
    except (TypeError, ValueError):
        return text
    return text + theme.tr(
        f" Intervals correspond to the {percentage} level.",
        f" 区间对应{percentage}水平。",
    )


def caption_for(panel):
    """Return the localized default caption for a panel instance."""
    for cls in type(panel).__mro__:
        entry = DEFAULT_CAPTIONS.get(cls.__name__)
        if entry is not None:
            text = theme.tr(entry[0], entry[1])
            if cls.__name__ == "SearchK":
                rows = getattr(panel, "_rows", [])
                if rows and any(
                    str(key).endswith("_se") for key in rows[0]
                ):
                    text += theme.tr(
                        " Error bars show one standard error.",
                        " 误差棒表示一个标准误。",
                    )
            return _uncertainty_suffix(panel, cls.__name__, text)
    return ""