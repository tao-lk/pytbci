---
name: tbci
version: 0.4.6
display_name: 文本因果推断与主题测量
display_name_en: Text-Based Causal Inference and Topic Measurement
description: pytbci 文本因果推断主题测量包的使用手册。进行主题建模、53 个内置主题模型的选型与拟合、主题词项表与文档-主题分布读取、结果导出、主题可视化与 Dashboard、五类因果角色模块、外部主题模型转换、计量与因果识别估计、文本测量误差校正、验证集纠偏以及 embedding 或大语言模型打分接入时，应先阅读本文件。用户提到 pytbci、tbci、文本因果推断、主题测量、主题模型结果解读、STM、KeyATM、STS、Scholar、SAGE、DMR、GDMR、DTM、DETM、TopicsOverTime、CTM、SupervisedLDA、主题作为暴露/结局/中介/混杂/机制、因果角色分类、DML、断点回归、合成控制、面板 DiD、衰减偏误、回归校准、测量误差 IV、Rubin 合并、PPI 或 embedding 与 LLM 打分时使用。
description_zh: pytbci 文本因果推断主题测量包的使用手册。覆盖 53 个内置主题模型、文本预处理与停用词、结果矩阵读取、导出、可视化、Dashboard、五类因果角色模块、外部主题模型转换与 tbci.empirical 因果估计器。用户提到 pytbci、tbci、主题测量、主题作为因果变量或因果估计时先阅读本文件。
description_en: Manual for pytbci, a text-based causal inference and topic measurement package with 13 topic models, five causal roles for exposure, outcome, mediator, confounder and mechanism, NumPy empirical estimators, export and visualization. Read first for pytbci, tbci, topic measurement, topics as exposure/outcome/mediator/confounder/mechanism, DML, RD, synthetic control or panel DiD.
---

# tbci 使用手册

`tbci` 是 `pytbci` 包的导入名，面向将文本主题作为暴露、结局、中介、混杂因素或机制的研究流程。核心数值计算由 `tbci-core` 提供，Python 绑定为单一 `cp38-abi3` 扩展，支持 CPython 3.8 至 3.12；运行时必需依赖仅为 NumPy。

三个名称需加以区分：

| 名称 | 用途 |
|---|---|
| `pytbci` | pip 安装名、PyPI 检索名与 wheel 文件名 |
| `tbci` | 代码中的导入名 |
| `tbci-core` | Rust 核心 crate 名，不作为 Python 包导入 |

本文件为总览文档，用于确认分析任务对应的模块、参数定义与最小可运行示例。详细内容按需查阅四份参考文档：

| 文件 | 内容 |
|---|---|
| `references/models.md` | 53 个主题模型的输入、构造函数签名、关键输出与不确定性定义 |
| `references/causal-empirical.md` | 五类因果角色模块、外部主题模型转换与 `tbci.empirical` 估计器 |
| `references/viz-export.md` | 结果导出、`tbci.viz` 面板、主题设置与 Dashboard |
| `references/pitfalls.md` | 常见问题、拒绝条件与诊断顺序 |

## 一、任务类型与对应模块

| 输入数据 | 分析目标 | 对应模块 |
|---|---|---|
| 原始文本 | 主题词项、文档-主题分布 | 预处理后拟合第 4 节模型，读取 `topic_word` 与 `doc_topic` |
| 已拟合的主题模型 | 主题表、结果导出、论文图件 | 第 5 节与 `references/viz-export.md` |
| 主题模型与协变量或时间信息 | 主题流行率效应、分组建模 | 第 4 节数据结构模型，配合 `causal` 或 `viz` |
| 主题测量结果 | 因果设计矩阵、五类因果角色结果 | 第 6 节 `tbci.causal` |
| 外部主题模型结果 | 纳入同一因果角色模块 | `tbci.causal.adapters` |
| 数值变量与面板数据 | 回归、IV、面板、RD、PS、DML、元学习 | 第 7 节 `tbci.empirical` |
| 大语言模型打分、词典分数或 embedding | 测量误差校正、验证集纠偏、作为暴露/结局/协变量/工具变量进入估计 | 第 7 节 `measurement_error` 与 `references/causal-empirical.md` 第 16 节 |
| 需要保存结果 | CSV、JSON、NPZ 与面板表 | `tbci.export.export_model` |
| 仅需主题结果解读与绘图 | 不使用因果估计器 | 第 5 节与第 8 节，可独立使用 |
| 使用因果估计器但不使用内置主题模型 | 外部模型矩阵或转换器 | 第 6.2 节，不要求内置模型类别 |

三条适用范围限制：

- `tbci.topics` 与顶层 `tbci` 提供 40 个扩展主题模型，包含通用概率模型、协变量与结构模型、引导与监督模型、短文本模型、层级与动态模型、嵌入模型，以及 `BERTopic`、`Top2Vec`、`SemanticSignalSeparation` 与 `TopicGPT` 等近似或软概率模型；其中 `TensorLDA` 为补充的在线张量主题模型。嵌入模型接受调用方提供的文档嵌入或词嵌入矩阵，核心包不绑定特定嵌入服务。`BERTopic`、`Top2Vec` 与 `TopicGPT` 的 `topic_word` 是 c-TF-IDF 描述权重而非概率；`GSDMM` 的硬分配读取 `doc_cluster`；`TopicGPT` 默认 hard 分配为 one-hot，仅 `assignment="soft"` 时输出软分布。
- `tbci.viz` 与 `tbci.export` 不随 `import tbci` 自动加载；绘图还要求安装 `viz` 依赖组。
- `tbci.empirical` 对形式上合法但当前不支持的操作返回 `UnsupportedOperation`，不抛出异常，也不生成数值结果或置信区间。

## 二、安装与版本核对

```powershell
pip install pytbci
pip install "pytbci[viz]"
pip install "pytbci[formula,data]"
```

| 依赖组 extra | 用途 |
|---|---|
| `viz` | `matplotlib` 与 `plotly`，用于 `tbci.viz` 绘图 |
| `umap` | `umap-learn>=0.5,<0.7`，用于 `tbci.viz` 的 UMAP 投影 |
| `formula` | `formulaic`，用于公式接口 |
| `data` | `pandas`，用于 DataFrame 输入输出与示例数据加载 |
| `discovery` | `scipy`、`networkx`、`scikit-learn`、`statsmodels` 等，用于 `tbci.causallearn` 因果发现 |
| `discovery-torch` | `torch` 与 `pygam`，用于 CALM、PNL、CAMUV |
| `neural-torch` | `torch`，用于神经主题模型的 PyTorch 可选训练后端 |
| `test` | `pytest` 与 `scipy`，用于测试与 Hungarian 对齐 |

版本核对：

```python
import tbci, sys
print(tbci.__version__, tbci.__file__, sys.executable)
```

从源码目录运行时，将 `python` 目录加入 `PYTHONPATH`，不要将 `python/tbci` 本身加入。安装后可检查 `tbci.__file__` 是否位于 `site-packages`，避免源码目录与已安装版本混用。

### 随包 skill 的同步

本 skill 随 wheel 分发，位于 `python/tbci/skills/tbci`，包含本文件与 `references/` 下四份参考文档。执行 `import tbci` 时，包按 `tbci.__version__` 将 skill 同步至 `~/.agents/skills/tbci`，目标目录已存在相同版本时不覆盖。设置环境变量 `TBCI_NO_SKILL=1` 可关闭同步；修改 skill 但未提升包版本时，可显式刷新：

```python
import tbci
tbci._skill_install.install(tbci.__version__, force=True)
```

写入失败不影响建模，也不改变 `tbci.__all__` 的公共接口范围。

## 三、最小分析示例

```python
import numpy as np
import tbci

docs = [
    ["cat", "dog", "pet"],
    ["cat", "kitten", "vet"],
    ["dog", "puppy", "pet"],
    ["star", "moon", "sky"],
    ["planet", "star", "orbit"],
    ["moon", "sun", "sky"],
    ["cat", "pet", "puppy"],
    ["planet", "orbit", "star"],
]

model = tbci.LDA(num_topics=2, seed=13).fit(docs, iters=200)
print(model.topic_word.shape)
print(model.doc_topic.shape)
print(model.top_words(5))
print(model.model_family)
```

主要结果属性：

| 属性或方法 | 形状或取值 | 含义 |
|---|---|---|
| `topic_word` | `K × V`，按词项概率或经归一化的词项强度 | 每行对应一个主题的词项分布 |
| `doc_topic` | `D × K`，每行和为 1 | 每篇文档的主题比例 |
| `vocabulary` | 长度 `V` | 列对应的词表 |
| `topic_names` | 长度 `K` | 主题名，缺省为 `topic_0` 等 |
| `doc_names` | 长度 `D` | 文档名 |
| `top_words(n)` | 每主题前 `n` 个词项 | 导出与命名主题的依据 |
| `model_family` | `logistic_normal`、`dirichlet` 或 `none` | 决定是否存在主题比例后验抽样 |
| `theta_draws` | 部分模型的 `S × D × K` | 保留的主题比例后验抽样 |

主题解释规范：

- 主题是词项共现的统计模式，不自动等同于理论构念；命名应同时参考主题词项、代表文档与领域知识。
- 报告主题时，应表述为“文档在主题 k 上概率较高”或“主题 k 的高概率词项包括”，不得将排序靠前的词项直接解释为因果结论。
- 同一语料在更换 `K` 或预处理方式后会改变主题边界；`K` 是研究者的粒度选择，不应由单一指标自动决定。
- 应先检查主题健康度、相似度与代表文档，再确定主题命名与是否合并主题。

## 四、53 个内置模型的选择

| 目标 | 首选模型 | 关键输入 | 主题比例不确定性 |
|---|---|---|---|
| 无监督主题探索 | `LDA` | 文档词项列表 | `posterior`，Dirichlet |
| 相关主题结构 | `CTM` | 文档词项列表 | `posterior`，logistic-normal |
| 协变量影响主题流行率 | `STM` | 文档词项列表、`prevalence` | `posterior`，logistic-normal |
| 关键词锚定已知主题 | `KeyATM` | 文档词项列表、`keywords` | `posterior`，Dirichlet |
| 主题话语的情感差异 | `STS` | 文档词项列表、`sentiment_seed` | `posterior`，logistic-normal |
| 离散分组驱动流行率 | `DMR` | 文档词项列表、`features` | `posterior`，Dirichlet |
| 连续元数据光滑响应 | `GDMR` | 文档词项列表、`degrees`、`features` | `posterior`，Dirichlet |
| 分组措辞与内容差异 | `SAGE` | 文档词项列表、`groups` | `posterior`，主题比例有后验抽样，词项分布为变分点估计 |
| 离散时间片主题演化 | `DTM` | 文档词项列表、`times` | `none`，无后验抽样 |
| 嵌入增强动态主题 | `DETM` | 文档词项列表、`word_embeddings`、`vocabulary` | `none`，无后验抽样 |
| 连续时间主题流行率 | `TopicsOverTime` | 文档词项列表、`times` | `none`，无后验抽样 |
| 嵌入正则化主题 | `Scholar` | 文档词项列表、`covariates` 或 `content` | `none`，无后验抽样 |
| 文档级监督结局 | `SupervisedLDA` | 文档词项列表、`y` | `posterior`，Dirichlet |

模型选择原则：

- 需要因果效应或协变量系数时，`STM`、`DMR`、`GDMR`、`SAGE`、`STS` 与 `KeyATM` 更为适用。
- 主题仅作为无监督测量时，`LDA` 或 `CTM` 即可满足需求，不必选择更复杂的模型。
- `DTM`、`DETM`、`TopicsOverTime` 与 `Scholar` 没有主题比例后验抽样；需要区间估计时传入外部自助抽样 `external_draws`，形状为 `S × D × K`，每行非负且和为 1。
- 应固定 `seed` 并在方法部分报告；收敛诊断应检查历史、`converged` 或 `early_stopped` 字段，不得将未收敛拟合作为研究结果。

各模型完整签名、结构矩阵与专属输出见 `references/models.md`。

## 五、文本预处理与停用词

```python
import tbci
from tbci.shared.tokenization import Tokenizer

tokens = tbci.tokenize(
    "国务院发布人工智能政策",
    stopwords="zh",
    custom_stopwords={"发布"},
    keep_words={"国务院"},
    domain_dict=["国务院", "人工智能", "政策"],
)

tok = Tokenizer(
    backend="auto",
    language="zh",
    stopwords="zh",
    keep_words={"基层治理"},
    custom_stopwords={"本文"},
    domain_dict={"基层治理": 50000, "人工智能": 50000},
)
docs = [tok("本文讨论基层治理与人工智能政策")]
```

优先级顺序固定为：保留词命中即保留，其次判断停用词，再进行同义词归一化，最后执行阈值过滤。`keep_words` 的优先级高于内置停用词与 `custom_stopwords`；`domain_dict` 避免领域词被错误切分，并将其加入保留词。`Tokenizer` 的 `backend` 支持 `regex`、`jieba`、`auto` 与可调用对象；未安装 jieba 时，`auto` 退回正则分词。内置合并停用词由 `tbci.shared.stopwords.stopwords("zh")` 或 `stopwords("en")` 读取，`merged=False` 返回 ISO 原词表。

## 六、五类因果角色模块

`tbci.causal` 将 53 个模型的输出整理为五类因果角色的测量结果与设计矩阵：暴露 exposure、结局 outcome、中介 mediator、混杂 confounder 与机制 mechanism。该分类用于组织主题测量在因果分析中的常见用途，不替代识别假设与估计方法。该模块仅提供矩阵、抽样、设计表、折编号与分层结果，不拟合外部因果估计器，也不为无后验抽样的模型生成区间。

```python
import tbci
from tbci import causal

m = tbci.LDA(num_topics=2, seed=13).fit(docs, iters=200)
measurement = causal.extract(m, corpus=docs, nsims=25, seed=0)
print(measurement.uncertainty, measurement.theta.shape, measurement.theta_draws.shape)

outcome = causal.topic_outcome(
    m, corpus=docs, X=[0.0] * 8, feature_names=["x1"], nsims=25, seed=0,
)
print(outcome.to_frame().head())
```

`causal.extract` 的 `uncertainty` 仅取三个值：

| 值 | 含义 | 使用限制 |
|---|---|---|
| `posterior` | 模型自带 Dirichlet 或 logistic-normal 后验抽样 | 可用于方法合成与区间展示 |
| `external_bootstrap` | 调用方提供 `external_draws` 或外部模型自带 `theta_draws` | 记录来源，不视为模型后验抽样 |
| `none` | 无后验抽样可用 | 仅作点估计，不绘制置信带 |

主要函数：

| 目的 | 函数 |
|---|---|
| 抽取主题测量结果 | `causal.extract` |
| 主题作为结局变量 | `causal.topic_outcome` |
| 主题作为中介变量候选 | `causal.topic_mediator` |
| 主题作为暴露变量 | `causal.topic_exposure` |
| 主题作为混杂变量控制 | `causal.blind_topics` |
| 构造平衡交叉拟合折编号 | `causal.cross_fit_folds` |
| 构造协变量设计矩阵 | `causal.adjusted_design` |
| 情感话语剖面 | `causal.sentiment_profile` |
| 措辞对比 | `causal.wording_contrast` |
| 分层与时间轨迹 | `causal.stratified_effects`、`causal.time_trajectory` |
| 内容轨迹与散度 | `causal.content_trajectory`、`causal.content_divergence` |

### 外部主题模型的转换与纳入

外部模型不需要继承或模拟 `tbci` 内部类型。`ExternalTopicModel` 将外部结果转换为统一数据接口后传入 `causal.extract`：

```python
from tbci.causal.adapters import ExternalTopicModel, from_external_topic_model

external = ExternalTopicModel.from_sklearn(
    fitted_model, X, vocabulary=vocab, display_name="external_nmf",
)
measurement = causal.extract(external, nsims=25, seed=0)
```

- 工厂函数包括 `from_matrices`、`from_sklearn`、`from_gensim`、`from_bertopic` 与 `from_external_topic_model`。
- `doc_topic` 为必填项，并按行归一化；`topic_word` 与 `vocabulary` 必须成对提供。
- 传入形状为 `S × D × K` 的 `theta_draws` 时标记为 `external_bootstrap`，未提供时标记为 `none`。
- BERTopic 的 `-1` 离群文档默认丢弃，并记录在 `source["dropped_outliers"]`；`skip_outliers=False` 时遇到 `-1` 抛出 `ValueError`。
- 作为混杂变量控制时，必须声明 `treatment_blind=True`，否则 `causal.blind_topics` 拒绝调用。

## 七、计量与因果识别子包

`tbci.empirical` 独立导入，仅依赖标准库与 NumPy，不调用 SciPy、statsmodels、linearmodels、pandas 或 scikit-learn，也不改变根模块 `tbci.__all__`。

```python
from tbci.empirical import OLS, WLS, IV2SLS, PanelOLS, twfe_did, rdrobust
```

功能范围按任务分组：

- 线性模型与工具变量：`OLS`、`WLS`、`ols`、`wls`、`IV2SLS`、`IVResult`、`FirstStageResults`。
- 面板数据与 DiD：`PanelOLS`、`twfe_did`、`event_study`、`pretrend_test`、`did_imputation`、`wooldridge_did`、`did_multiplegt`、`did_m`、`stacked_did`、`drdid`、`drdid_panel`、`ModernDIDResult`。
- 断点回归：`rdbwselect`、`rdrobust`、`BandwidthResult`、`RDResult`。
- 倾向得分与匹配：`fit_logit`、`fit_probit`、`propensity_score`、`ps_weights`、`ipw`、`aipw`、`nearest_neighbor_match`、`standardized_mean_differences`、`overlap_diagnostics`、`balance_table`。
- 诊断与学习器：`vif`、`condition_number`、`design_diagnostics`、`LinearRegression`、`Ridge`、`LogisticRegression`、`clone_estimator`、`resolve_learner`。
- 双重机器学习：`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM`、`DMLEstimate`。
- 元学习器：`TLearner`、`SLearner`、`XLearner`、`DRLearner`。
- 敏感性与异质性分析：`robustness_value`、`sensitivity_analysis`、`ovb_bounds`、`dml_sensitivity`、`interaction_test`、`subgroup_effects`、`cate_summary`、`gates`、`blp`。
- 安慰剂与随机化推断：`placebo_test`、`negative_control_test`、`permutation_pvalue`。
- 工具变量与 DML-IV 诊断：`first_stage_f`、`effective_f_test`、`ar_test`、`ar_confidence_set`、`sargan_test`、`direct_effect_sensitivity`、`iv_diagnostics`、`dml_iv_diagnostics`、`dml_iv_sensitivity`。
- 设计诊断与 PSM 衔接：`did_pretrend_sensitivity`、`did_placebo_time`、`did_placebo_unit`、`rd_density_test`、`rd_balance_test`、`rd_placebo_test`、`rd_sensitivity`、`matched_sample_data`、`to_semopy_data`、`to_lavaan_csv`。
- 实验随机化：`simple_randomization`、`complete_randomization`、`stratified_randomization`、`block_randomization`、`cluster_randomization`、`randomization_balance`、`randomization_test`、`experiment_effect`。
- 交错 DiD、合成控制与因果发现：`callaway_santanna`、`sun_abraham`、`goodman_bacon`、`synthetic_control`、`pc_algorithm`、`fisher_z_pvalues`、`fisher_z_pvalue`。
- 结构方程模型：`cbsem`、`sem_cb`、`path_analysis`、`plssem`、`sem_pls`、`SEMResult`、`PLSSEMResult`。
- 文本测量误差与验证集纠偏：`reliability_ratio`、`attenuation_correct`、`regression_calibration`、`measurement_error_iv`、`pool_rubin`、`multiple_imputation`、`validation_debias_mean`、`validation_debias_ols`、`measurement_error_sensitivity`、`MeasurementErrorResult`、`ReliabilityResult`、`RubinResult`、`MeasurementErrorSensitivityResult`。
- 因果森林：`CausalForest`、`LinearMomentForest`。
- 外部库结果转换：`as_arrays`、`to_dataframe`、`to_result_dict`、`from_statsmodels_result`、`from_linearmodels_result`、`from_statspai_result`、`to_external_result`、`to_statspai_result`。
- 不支持操作处理：`UnsupportedOperation`、`is_unsupported`；形式上合法但当前不支持的请求返回拒绝对象，`bool(result)` 为 `False`，不抛出异常。

两条必须遵守的规范：

- 输入错误、维度不匹配、缺失值与非有限值仍抛出 `ValueError` 或 `TypeError`；仅模型能力不支持时返回 `UnsupportedOperation`。调用后应先判断 `is_unsupported(result)`，再读取数值字段。
- 不应混合解释不同的识别假设：面板与 DiD 需要无时变混杂，匹配与 IPW 需要条件可忽略性与重叠性，RD 需要阈值附近无操纵，DML 与元学习器依赖交叉拟合与学习器质量，SCM 依赖供体池与处理前拟合。IV、DID、RDD 与实验随机化属于因果识别策略；DML 是在识别前提下的估计精度提升，不能写成识别策略。现代 DID 估计量修正异质效应下的 TWFE 负权重，不改变平行趋势等识别前提。
- 文本测量误差工具不构成识别策略：`attenuation_correct` 与 `measurement_error_iv` 等只在本节各接口的测量误差假设下修正衰减偏误；`validation_debias_mean` 与 `validation_debias_ols` 属于预测驱动推断的纠偏方法，不能替代因果设计。大语言模型打分与 embedding 由外部生成，行顺序须与语料和主题结果一致；由结局监督训练的打分器需样本外生成或放入 DML 交叉拟合学习器，避免数据泄漏。沿用通用分工：不带验证样本的分析可直接用外部分数或 embedding 作为变量传入 `tbci.empirical`；有重复打分或人工验证样本时先做信度、校准或 PPI 纠偏；把 embedding 聚成主题时经 `ExternalTopicModel.from_matrices` 进入 `tbci.causal`。

完整函数、关键参数与返回字段见 `references/causal-empirical.md`。

## 八、导出与可视化

导出为独立模块，不依赖 pandas 或 matplotlib：

```python
import tbci
import tbci.export as export

model = tbci.LDA(num_topics=2, seed=13).fit(docs, iters=200)
files = export.export_model(model, "output/lda", topn=20, doc_meta={"doc_id": [f"d{i}" for i in range(len(docs))]})
print(files)
```

`export_model` 输出 `topic_word.csv` 长表、`doc_topic.csv` 文档-主题分布表、`top_words.csv`、`topic_summary.csv`、全精度 `arrays.npz` 与 `manifest.json`；模型存在专属结果时，按实际拟合状态追加相应表格。单独导出可使用 `export_topic_word`、`export_doc_topic`、`export_top_words`、`export_topic_summary` 与 `export_panel`。

可视化：

```python
import tbci
import tbci.viz as viz

model = tbci.LDA(num_topics=2, seed=13).fit(docs, iters=200)
viz.set_language("zh")
viz.set_palette("dawn")
panel = viz.topic_bubble(model, title="主题气泡图", subtitle="模板数据", caption="圆面积编码主题占比")
panel.to_png("output/topic_bubble.png")
print(panel.to_frame().head())
```

- `tbci.viz` 需显式导入；可选依赖缺失时 `to_frame` 仍可使用，绘图会提示安装 `viz` 依赖组。
- 全部面板支持 `font`、`title`、`subtitle` 与 `caption`；`title=None` 隐藏标题、默认副标题与默认图注，并移除预留空白；`subtitle=None` 仅隐藏副标题；`caption=None` 隐藏图注。
- `set_language` 仅支持纯中文或纯英文输出，同一图件或同一份 HTML 不混排语言。
- 五套配色为 `dawn`、`autumn`、`ggstyle`、`ocean` 与 `colorblind`，默认使用 `dawn`。
- `Panel` 新增 `audit`、`export`、`to_svg` 与 `to_eps`；`viz.export_figure` 按期刊预设与单双栏宽度导出 `pdf`、`svg`、`eps`、`png`、`tif`，默认 300 dpi，可选灰度预览，审计 `FAIL` 时严格模式抛错。
- 出版预设由 `viz.available_journals()` 与 `viz.journal_spec(name)` 查询，包含 `general`、`nature`、`science`、`ieee`、`elsevier`、`pnas` 与 `chinese`。
- `tbci.viz.Dashboard` 输出单文件学术图版 HTML 或 PNG；`tbci.viz` 还提供计量因果图、现代 DID 事件研究与自助抽样图、CB-SEM 与 PLS-SEM 路径图和摘要图、因果发现图、测量误差与验证集纠偏面板、异质性森林图、实验随机化与平衡面板、IV 诊断图、敏感性图与等高线、DID 与 RD 设计诊断图、K 寻优图、交叉验证图与文档地图。
- 文档-主题概率热力图不作为必需视图，优先导出 `doc_topic.csv` 与主题文档数量直方图。

完整面板清单、面板输入与样式参数见 `references/viz-export.md`。

## 九、进度提示、运行时调度与大语料流式载入

所有耗时入口统一接收 `progress` 参数，默认显示进度条，传递 `False` 关闭，传递 `callable(done, total, info=None)` 时逐步回调。覆盖一致性评分与自助区间、K 寻优、监督与无监督交叉验证、标准误自助、主题置换检验、内容轨迹与散度自助、DoubleML 四类估计器、安慰剂检验、随机化精确枚举与随机化检验、合成控制、现代 DID 与 SEM 拟合、PLS bootstrap 以及设计诊断的传递调用。过渡期间并行外层向内层拟合传递 `progress=False`，仅由外层报告进度，避免进度条相互覆盖。顶层提供 `tbci.progress(name, total=None, ...)` 构造进度条。`pc_algorithm` 与 `fisher_z_pvalues` 在扩展可用时默认调用 Rust 的 `pc_skeleton` 与 `fisher_z_batch`，并记录实际后端。

运行时调度入口位于 `tbci.shared.runtime` 并在顶层导出常用名称：`parse_bytes`、`available_memory_bytes`、`memory_budget`、`resolve_workers`、`describe_runtime`、`blas_threads`、`blas_thread_count` 与 `estimate_documents_memory`。`search_k` 与 `cross_validate` 新增 `memory_limit`，未显式指定时按可用内存的 60% 作为预算或读取环境变量 `TBCI_MEMORY_LIMIT`，按每任务内存估算自动限制 worker 数。并行执行期间使用 `with blas_threads(blas_threads_per_worker(workers)):` 为每个 worker 分配 BLAS 线程并在退出时恢复原值。NumPy 没有按调用设置 BLAS 线程数的统一接口；实现优先尝试 `threadpoolctl`，识别不到库时直接调用已加载 OpenBLAS 或 MKL 的导出符号。单任务矩阵乘法增加线程可以缩短耗时，并发场景按核心拆线程主要避免超订并保持结果数值一致，不保证快于默认线程数。

超内存语料默认使用分片流式载入：

```python
import pandas as pd
import tbci

frame = pd.DataFrame({"text": ["人工智能政策推进", "基层治理与人工智能"]})
corpus = tbci.from_dataframe(
    frame, text_col="text", strip_html=True,
    memory_limit="2GB", progress=True,
)
builder = tbci.CorpusBuilder()
builder.add_documents([["alpha", "beta"], ["beta", "gamma"]])
corpus = builder.finish(min_doc_freq=1)
```

- `from_dataframe` 未指定 `shard_size` 时按抽样文档长度估算峰值，超过内存预算自动分片清洗与分词并经 Rust 侧 `CorpusBuilder` 汇总；显式指定 `shard_size` 时始终走流式路径。
- `from_dataframe` 接受 `progress` 与兼容别名 `verbose`，两者不能同时传入，否则抛出 `ValueError`。
- `Corpus.from_shards(paths, ...)` 按行读取词项文件，每一行是一个文档，空行表示空文档；若末尾为空文档，文件需保留末尾换行符。
- 分片路径与一次性载入在词表、文档、保留索引、剪枝结果与元数据上完全一致；Rust 侧仅保留全局唯一词项记录，Python 侧不再同时持有全量分词结果。
- `CorpusBuilder.finish(min_doc_freq=1, max_doc_fraction=1.0, min_cf=0, rm_top=0, max_features=None, vocabulary=None)` 结束构建，构建器只能完成一次，重复调用抛出 `ValueError`。
- 本地对照记录覆盖进度回调一致性、串并行调度、BLAS 线程调整、内存预算限制与分片等价性，基准脚本与结果文件不随公开仓库分发；新增验证见 `tests/test_progress_runtime_shards.py`。

`tbci.causallearn` 完整纳入 causal-learn 与 LiNGAM 因果发现算法，顶层提供228项快捷导出并在访问时延迟加载，包括全部算法、图类、条件独立检验、评分函数与常用工具。可直接使用 `from tbci.causallearn import pc, fci, cdnod, ges, dges, boss, grasp, bic_exact_search, calm, DirectLiNGAM, ICALiNGAM, RCD, GIN, RLCD, Granger, ANM, PNL, CALM, CIT, FisherZ, GeneralGraph, Dag, CausalGraph, GraphNode, Edge, BackgroundKnowledge, dag2cpdag, pdag2dag, local_score_BIC, local_score_BIC_from_cov, load_dataset`；子模块快捷方式包括 `lingam` 与 `CAMUV`。完整名称列表见 `tbci.causallearn.__all__`。未安装可选依赖时抛出带 `discovery` 或 `discovery-torch` 安装提示的 `ImportError`。PC、FCI、CDNOD、GES、BOSS、GRaSP、ExactSearch、DirectLiNGAM、ICALiNGAM、CALM、PNL、ANM 均接受统一 `progress` 参数；GES 与图转换热点已重写并验证逐值等价，本地基准与 Rust 收益评估脚本不随公开仓库分发。跨平台构建由 `.github/workflows/cross-platform.yml` 覆盖 Windows、Linux 与 macOS。

## 十、常见问题

- 导入 `tbci` 后无 `tbci.viz`：该模块采用惰性导入，应写 `import tbci.viz as viz`。
- `tbci.__version__` 与 `pyproject.toml` 不一致：检查 `tbci.__file__`，可能命中了旧源码目录或旧 `.pyd`。
- 模型拟合结果无区间估计：先查看 `model_family` 或 `causal.extract(...).uncertainty`，为 `none` 时不得绘制置信带。
- 外部模型调用 `blind_topics` 被拒绝：在 `ExternalTopicModel` 或 `from_*` 中声明 `treatment_blind=True`。
- `UnsupportedOperation` 不是异常：应使用 `is_unsupported(result)` 判断，并读取 `summary()` 或 `to_dict()` 查看支持选项与替代方法。
- 可视化中文显示异常：通过 `font` 指定可用字体，不要修改全局 `rcParams`。
- 导出路径不存在：`tbci.export` 自动创建父目录；所有程序路径使用相对路径。

更完整的错误与诊断表见 `references/pitfalls.md`。

