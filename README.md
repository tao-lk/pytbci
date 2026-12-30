<div align="center">

# pytbci

**面向文本因果推断的主题测量、因果角色分类与计量识别工具包**

`Python 3.8–3.12` · `53 个主题模型` · `五类因果角色` · `NumPy 因果估计器` · `Apache-2.0`

</div>

`pytbci` 是面向基于文本的因果推断研究的 Python 工具包。发行名为 `pytbci`，导入名为 `tbci`，当前版本为 `0.4.6`。核心数值计算由 Rust crate `tbci-core` 实现，Python 绑定以单一 `cp38-abi3` wheel 分发，支持 CPython 3.8 至 3.12。工具包将主题模型、主题测量结果、因果角色分类与计量估计器组织在同一可复现分析框架内，同时保持核心导入轻量，运行时必需依赖仅为 NumPy。

![pytbci 分层架构](docs/images/architecture.png)

图 1　pytbci 的分层结构与数据流。输入文本、结构化字段与嵌入矩阵进入 53 个原生主题模型；主题测量由 Rust 核心 tbci-core 计算，神经主题模型可选 PyTorch 后端并支持流式语料构建。主题结果可统一读取、导出和可视化，也可通过五类因果角色模块与 tbci.empirical、tbci.causallearn 或外部因果估计器衔接。随包提供的 skill 在导入时按版本同步至用户目录。

## 目录

1. [项目定位](#1-项目定位)
2. [安装](#2-安装)
3. [快速开始](#3-快速开始)
4. [53 个主题模型总览](#4-53-个主题模型总览)
5. [文本预处理与停用词](#5-文本预处理与停用词)
6. [五类因果角色模块](#6-五类因果角色模块)
7. [计量与因果识别子包](#7-计量与因果识别子包)
8. [示例与模板数据集](#8-示例与模板数据集)
9. [等价性验证与适用范围](#9-等价性验证与适用范围)
10. [结果导出](#10-结果导出)
11. [可视化](#11-可视化)
12. [保存格式与兼容性](#12-保存格式与兼容性)
13. [不确定性适用范围](#13-不确定性适用范围)
14. [文档与许可](#14-文档与许可)

## 1. 项目定位

pytbci 面向三类研究任务：

- **主题建模**：53 个原生主题模型涵盖无监督探索、协变量解释、动态演化、关键词锚定、情感话语与监督主题模型。
- **因果角色分类**：`tbci.causal` 将主题测量结果整理为五类因果角色，即暴露 exposure、结局 outcome、中介 mediator、混杂 confounder 与机制 mechanism，并明确标识主题比例不确定性的来源。
- **因果识别**：`tbci.empirical` 提供纯 NumPy 实现的线性模型、工具变量、面板数据与双重差分、断点回归、倾向得分、匹配、双重机器学习、元学习器、合成控制、因果发现与因果森林。

设计上将主题测量、因果角色分类、因果估计与结果呈现彼此分离。仅进行主题建模时不需要使用因果角色模块；进行因果分析时也不强制使用内置主题模型，外部主题模型结果或转换器可直接用于后续分析；结果导出与可视化均可独立使用。

## 2. 安装

```powershell
pip install pytbci
```

开发安装：

```powershell
maturin develop --release
```

### 2.1 可选依赖

| 依赖组 extra | 用途 |
| --- | --- |
| `viz` | `matplotlib` 与 `plotly`，用于 `tbci.viz` 绘图 |
| `umap` | `umap-learn>=0.5,<0.7`，用于 `tbci.viz` 的 `method="umap"` 投影 |
| `formula` | `formulaic`，用于公式接口 |
| `data` | `pandas`，用于 DataFrame 输入输出 |
| `discovery` | `scipy`、`pandas`、`networkx`、`scikit-learn`、`statsmodels`、`joblib` 等，用于 `tbci.causallearn` 因果发现 |
| `discovery-torch` | `torch` 与 `pygam`，用于 CALM、PNL、CAMUV 等神经与核方法 |
| `test` | `pytest` 与 `scipy`，用于测试与 Hungarian 对齐 |

上述版本区间已在Python3.8至3.12的旧版与最新版依赖组合下完成接口实测。`umap-learn` 0.5与0.6均使用0.5兼容布局管线，0.6的新近邻后端不启用，避免两个系列产生不同嵌入或兼容性警告。

```powershell
pip install "pytbci[viz]"
pip install "pytbci[formula,data]"
```

### 2.2 随包分发的 agent skill

`python/tbci/skills/tbci/SKILL.md` 随 wheel 分发，`references/` 下四份参考文档一并打包：`models.md`、`causal-empirical.md`、`viz-export.md` 与 `pitfalls.md`。执行 `import tbci` 时，包按 `tbci.__version__` 将 skill 同步至 `~/.agents/skills/tbci`；目标目录已存在相同版本时不覆盖。

设置环境变量 `TBCI_NO_SKILL=1` 可关闭自动同步。修改 skill 但未提升包版本时，可显式刷新：

```python
import tbci
tbci._skill_install.install(tbci.__version__, force=True)
```

skill 用于指导使用本项目的编码助手先确认模型选择、参数定义与最小可运行示例，再按需查阅模型、因果推断、可视化与故障诊断细则。skill 仅使用仓库内相对路径，不改变 `tbci.__all__` 的公共接口范围。

## 3. 快速开始

最小示例：

```python
import tbci

m = tbci.LDA(num_topics=5, seed=13).fit(docs)
```

完整可运行示例：

```python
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
m = tbci.LDA(num_topics=5, seed=13).fit(docs, iters=200)
print(m.topic_word.shape)
print(m.doc_topic.shape)
print(m.top_words(5))
print(m.model_family)
```

拟合完成后应读取四项基本结果：`topic_word` 为主题-词项矩阵，`doc_topic` 为文档-主题分布，`vocabulary` 为词表，`top_words(n)` 为每个主题的前 `n` 个词项。主题模型输出的是词项共现的统计模式，不自动等同于理论构念；主题命名应结合主题词项、代表文档与领域知识完成。

![LDA 主题气泡图](docs/images/topic_bubble.png)

图 2　中文模板数据上的 LDA 主题气泡图。气泡面积表示主题比例，应结合主题词项表与相似度矩阵检查主题质量，再确定主题命名、主题合并或主题数调整。

## 4. 53 个主题模型总览

| 类别 | 模型 | 定位 | `model_family` | 主题比例不确定性来源 |
| --- | --- | --- | --- | --- |
| core | `STM` | 结构与内容协变量主题模型 | `logistic_normal` | 后验抽样，`posterior_theta_samples` |
| core | `KeyATM` | 关键词锚定主题模型 | `dirichlet` | 后验抽样，优先读取 `theta_draws` |
| core | `STS` | 情感话语扩展主题模型 | `logistic_normal` | 后验抽样，包含主题维度与情感维度 |
| design | `DMR` | 协变量驱动的主题流行率模型 | `dirichlet` | 后验抽样，优先读取 `theta_draws` |
| design | `GDMR` | 连续元数据光滑主题密度模型 | `dirichlet` | 后验抽样，优先读取 `theta_draws` |
| design | `SAGE` | 内容调节与措辞差异模型 | `dirichlet` | 主题比例具有后验抽样，词项分布为变分点估计 |
| design | `DTM` | 动态主题模型 | `none` | 无主题比例后验抽样，需外部自助抽样 |
| design | `DETM` | 动态嵌入主题模型 | `none` | 无主题比例后验抽样，需外部自助抽样 |
| design | `TopicsOverTime` | 时间连续主题流行率模型 | `none` | 无主题比例后验抽样，需外部自助抽样 |
| measure | `LDA` | 无监督主题模型 | `dirichlet` | 后验抽样，优先读取 `theta_draws` |
| measure | `CTM` | 相关主题模型 | `logistic_normal` | 变分 logistic-normal 后验抽样 |
| measure | `Scholar` | 嵌入正则化主题模型 | `none` | 无主题比例后验抽样，需外部自助抽样 |
| measure | `SupervisedLDA` | 监督主题模型 | `dirichlet` | 后验抽样，优先读取 `theta_draws` |

模型选择原则：

- 无监督主题探索可从 `LDA` 开始；主题之间存在相关性时使用 `CTM`。
- 协变量进入主题流行率时，可使用 `STM`、`DMR`、`GDMR`、`SAGE` 或 `STS`；需要关键词锚定时使用 `KeyATM`。
- 时间演化模型按时间结构分为 `DTM`、`DETM` 与 `TopicsOverTime`，三者均不提供内置主题比例后验抽样。
- `Scholar` 需要协变量或内容变量与嵌入输入；`SupervisedLDA` 需要文档级监督结局。
- 应固定随机种子并在方法部分报告；同时检查收敛状态与迭代历史，未收敛的拟合结果不得作为研究结论。

完整函数签名与模型输出见随包 skill 的 `models.md`。

### 4.1 扩展主题模型 `tbci.topics`

上述 13 个模型保留在 `core`、`design` 与 `measure` 子包中。`tbci.topics` 另提供 40 个模型，包含从 `topica 0.62.0` 适配的 32 个概率与近似概率主题模型、补充的 `TensorLDA` 与 `ART`，同时通过顶层 `tbci` 导出：

```python
import tbci
from tbci import topics

model = topics.TensorLDA(num_topics=10, seed=13)
model.fit(corpus, progress=True)
phi = model.topic_word
theta = model.doc_topic
```

- 通用概率分布：`OnlineLDA`、`ProdLDA`、`HDP`、`NMF`、`AnchorLDA`、`PolylingualLDA`、`MGLDA`、`TopicalNGrams`、`TensorLDA`
- 协变量与结构：`RTM`、`FactorialLDA`、`AuthorTopic`、`AuthorRecipientTopic`、`SITS`、`ART`
- 引导与监督：`SeededLDA`、`GuidedNMF`、`LabeledLDA`、`DiscLDA`
- 短文本：`GSDMM`、`PT`、`BTM`
- 层级与动态：`PA`
- 嵌入模型：`ETM`、`GaussianLDA`、`KeyNMF`、`FASTopic`、`CombinedTM`、`ZeroShotTM`、`InfoCTM`、`ECRTM`、`TSCTM`、`DecTM`、`CFDTM`
- 多词项与滚动更新：`MTM`、`RollingLDA`
- 近似与软概率：`BERTopic`、`Top2Vec`、`SemanticSignalSeparation`、`TopicGPT`

嵌入模型接受调用方提供的文档嵌入或词嵌入矩阵，核心包不强制引入嵌入模型依赖；外部嵌入、LLM 打分或主题模型输出可通过 `embedding` 接口进入 `tbci.empirical` 后续分析。对 `BERTopic`、`Top2Vec` 与 `TopicGPT`，`topic_word` 是 c-TF-IDF 描述权重而非概率；`GSDMM` 的 `doc_topic` 是在样本内软分数，硬分配读取 `doc_cluster`；`TopicGPT` 仅在 `assignment="soft"` 时 `doc_topic` 行归一化为软分布，默认 hard 为 one-hot。可视化能力描述符 `tbci.viz.capabilities` 已区分概率词项矩阵与 c-TF-IDF 权重，并标记 `GSDMM` 与 `TopicGPT` 的硬聚类属性。

神经主题模型默认使用 Rust 多核训练，可通过 `backend="torch"` 切换为可选的 PyTorch 后端，`device="auto"` 自动选择 CUDA、MPS 或 CPU；torch 按需延迟导入，不影响 `import tbci`。所有接受 `Corpus` 的模型均与 `from_dataframe` 的流式语料构造路径兼容；超过内存预算或显式传入 `shard_size` 时，`from_dataframe` 通过 `CorpusBuilder` 分片构建 `Corpus` 后传入 `fit`。`OnlineLDA`、`TensorLDA` 等支持流式或增量更新的模型可直接接收该 `Corpus`。需要全量文档嵌入的嵌入模型至少要求嵌入矩阵驻留内存，文本语料本身仍可由 `Corpus` 分片构建。`AnchorLDA`、`TopicGPT`、`AuthorRecipientTopic` 与 Rust 模型共享 `progress` 或后端回调约定；不提供 `progress` 参数的聚类或矩阵分解步骤可通过 `tbci.progress` 与外部循环分段监控。

![STM 协变量效应热图](docs/images/stm_effect_heatmap.png)

图 3　中文模板数据上的 STM 协变量效应热图。颜色表示不同主题流行率对协变量的响应方向与强度，用于比较主题结构，不能替代因果识别。

## 5. 文本预处理与停用词

停用词资源由项目构建流程合并去重生成，来源包括 `stopwords-iso`、NLTK 可用语言停用词、公开中文停用词集合与 jieba 已配置停用词；原始词表与构建脚本属于本地开发资源，不随公开仓库分发。`tbci.shared.stopwords.stopwords("zh")` 与 `stopwords("en")` 默认读取随包合并词表，`merged=False` 可返回原始 ISO 词表。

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

`tbci.shared.stopwords.filter_stopwords`、`tbci.tokenize` 与 `tbci.from_dataframe` 接受 `keep_words`、`custom_stopwords` 与 `domain_dict`。保留词的优先级高于内置停用词与自定义停用词。

`Tokenizer` 不绑定特定语言或分词实现。`backend` 支持 `regex`、`jieba`、`auto` 与自定义可调用对象；领域词典作为保留词加入 jieba 私有分词器，避免领域词被错误切分。未安装 jieba 时，`auto` 自动退回正则分词。

### 5.1 进度提示、运行时调度与大语料流式载入

耗时操作统一使用 `progress` 参数。默认显示进度条并接受自定义回调 `callable(done, total, info=None)`；传入 `False` 关闭提示。主题模型拟合、K 寻优、交叉验证、一致性评分与自助区间、标准误自助、置换检验、内容轨迹自助、DoubleML 估计器、安慰剂检验、随机化检验与合成控制均已接入统一步进回调。顶层提供 `tbci.progress` 构造进度条，`from_dataframe` 同时保留 `verbose` 作为兼容别名，两者不可同时传入。

运行时调度由 `tbci.shared.runtime` 提供并导出常用入口：`parse_bytes`、`available_memory_bytes`、`memory_budget`、`resolve_workers`、`describe_runtime`、`blas_threads` 与 `blas_thread_count`。`search_k` 与 `cross_validate` 支持 `memory_limit`，按可用内存预算与任务数量自动限制并行 worker，并通过 `blas_threads(...)` 在并行阶段为每个 worker 分配 BLAS 线程数，结束后恢复原线程数。NumPy 本身没有按调用设置 BLAS 核心数的统一接口；本实现在 `threadpoolctl` 可用且能识别后端时使用它，否则直接调用已加载 OpenBLAS 或 MKL 的线程设置符号。实测表明单任务增加 BLAS 线程可缩短矩阵乘法耗时，多任务并发时按核心拆分线程主要作用是避免线程超订并保持结果一致，不保证快于默认线程数。

超内存语料默认采用分片流式载入。`from_dataframe(..., shard_size=..., memory_limit=..., progress=...)` 未显式给出 `shard_size` 时按抽样文档长度估算峰值内存，超过预算自动按块切分、清洗、分词并交给 Rust 侧 `CorpusBuilder` 汇总；`Corpus.from_shards` 与 `CorpusBuilder` 已作为公开接口导出。分片路径与一次性载入在词表、文档、保留索引、剪枝结果与元数据上保持一致，每一行视为一个文档，空行视为空文档，末尾空文档需保留换行符。Python 侧峰值内存显著降低，Rust 汇总阶段仅保留全局唯一词项记录。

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

进度回调一致性、串并行加速比、BLAS 线程调整、内存预算限制与分片等价性的对照结论由本地开发基准程序生成，相关基准脚本与结果文件不随公开仓库分发。测试程序 `tests/test_progress_runtime_shards.py` 验证全部新增路径。

## 6. 五类因果角色模块

`tbci.causal` 将 53 个主题模型的输出整理为五类因果角色的测量结果与设计矩阵：暴露 exposure、结局 outcome、中介 mediator、混杂 confounder 与机制 mechanism。该分类用于组织主题测量在因果分析中的常见用途，不替代识别假设与估计方法。该模块仅提供矩阵、抽样、设计表、折编号与分层结果，不拟合外部因果估计器，也不为无后验抽样的模型生成区间。

```python
import tbci
from tbci import causal

docs = [["cat", "dog"], ["star", "moon"], ["cat", "pet"], ["planet", "star"]]
m = tbci.LDA(num_topics=2, seed=13).fit(docs)
measurement = causal.extract(m, corpus=docs, nsims=25, seed=0)
print(measurement.uncertainty, measurement.theta.shape, measurement.theta_draws.shape)
```

`causal.extract` 的 `uncertainty` 仅取 `posterior`、`external_bootstrap` 与 `none` 三个值。对 `DTM`、`DETM`、`TopicsOverTime` 与 `Scholar` 传入 `external_draws` 后，该字段标记为 `external_bootstrap`，其形状必须为 `(S, D, K)`，每行非负且行和为 1。`causal.topic_exposure` 在无抽样模型上拒绝多重插补并提示使用外部自助抽样；`causal.topic_outcome` 在无抽样模型上省略 `ci_low` 与 `ci_high` 两列。

主要函数：

| 目标 | 函数 |
| --- | --- |
| 抽取主题测量结果与不确定性标签 | `causal.extract` |
| 主题作为结局变量 | `causal.topic_outcome` |
| 主题作为中介变量候选 | `causal.topic_mediator` |
| 主题作为暴露变量 | `causal.topic_exposure` |
| 主题作为混杂变量控制 | `causal.blind_topics` |
| 构造交叉拟合折编号 | `causal.cross_fit_folds` |
| 构造协变量设计矩阵 | `causal.adjusted_design` |
| 情感话语剖面与措辞对比 | `causal.sentiment_profile`、`causal.wording_contrast` |
| 分层效应与时间轨迹 | `causal.stratified_effects`、`causal.time_trajectory` |
| 内容轨迹与内容散度 | `causal.content_trajectory`、`causal.content_divergence` |

### 6.1 外部主题模型的转换与纳入

外部主题模型不需要继承或模拟 `tbci` 内部类型。`tbci.causal.adapters.ExternalTopicModel` 将外部拟合结果转换为与原生模型一致的数据接口，再交由 `causal.extract` 与后续因果角色函数处理。

```python
from tbci.causal.adapters import ExternalTopicModel, from_external_topic_model

external = ExternalTopicModel.from_sklearn(
    fitted_model, X, vocabulary=vocab, display_name="external_nmf",
)
measurement = causal.extract(external, nsims=25, seed=0)
```

- `from_matrices`、`from_sklearn`、`from_gensim` 与 `from_bertopic` 分别支持矩阵、sklearn 风格、gensim 风格与 BERTopic 风格结果；`from_external_topic_model` 支持 `backend="auto"` 自动识别与显式指定 `adapter`。
- `doc_topic` 为必填项，并按行归一化；`topic_word` 与 `vocabulary` 必须成对提供。
- `theta_draws` 形状为 `(S, D, K)` 时，`causal.extract` 标记为 `external_bootstrap`；未提供时标记为 `none`。
- BERTopic 的 `-1` 离群文档默认丢弃，并在 `source["dropped_outliers"]` 中记录数量；传入 `skip_outliers=False` 时，遇到 `-1` 将明确抛出 `ValueError`。
- `register_topic_adapter`、`unregister_topic_adapter` 与 `list_topic_adapters` 用于注册、注销与列出自定义转换器；转换器可返回 `ExternalTopicModel` 或映射。
- 将外部模型作为混杂变量控制时，应在转换对象时声明 `treatment_blind=True`；未声明时，`causal.blind_topics` 拒绝将来源不明的外部模型作为处理变量盲态主题使用。
- 转换模块在导入时不加载 sklearn、gensim 或 BERTopic，仅在调用相应预设方法时读取传入对象的属性与方法。

## 7. 计量与因果识别子包

`tbci.empirical` 是原生计量经济与因果识别子包，运行时仅依赖 Python 标准库与 NumPy，不调用 SciPy、statsmodels、linearmodels、pandas 或 scikit-learn。该子包独立导入，不改变根模块 `tbci.__all__` 的 24 项公共接口，也不会使 `import tbci` 加载可选依赖。

```python
from tbci.empirical import OLS, WLS, IV2SLS, PanelOLS, twfe_did, rdrobust
```

### 7.1 已实现接口

| 模块 | 主要接口 | 用途 |
| --- | --- | --- |
| 线性模型 | `OLS`、`WLS`、`ols`、`wls` | 参数估计、经典标准误、HC0 至 HC3、单向与双向聚类标准误 |
| 工具变量 | `IV2SLS`、`IVResult`、`FirstStageResults` | 两阶段最小二乘、pinv 或 qr 求解、样本内与样本外预测、第一阶段诊断、弱工具变量检验、Anderson-Rubin 区间 |
| 面板数据 | `PanelOLS`、`PanelResult` | 单向与双向固定效应、within 变换、稳健、聚类、Driscoll-Kraay 与实体自相关协方差、within 与 inclusive R² |
| 双重差分 | `twfe_did`、`event_study`、`pretrend_test`、`did_imputation`、`wooldridge_did`、`did_multiplegt`、`did_m`、`stacked_did`、`drdid`、`drdid_panel` | TWFE 平均处理效应、事件研究、预趋势检验、Borusyak-Jaravel-Spiess 插补、Wooldridge 扩展 TWFE、de Chaisemartin-D'Haultfoeuille DID_M、Cengiz 堆叠 DID 与 Sant'Anna-Zhao 面板双重稳健 DID |
| 断点回归 | `rdbwselect`、`rdrobust`、`BandwidthResult`、`RDResult` | CCT 带宽选择、偏差校正估计、最近邻与聚类方差、模糊断点回归 |
| 倾向得分 | `fit_logit`、`fit_probit`、`propensity_score`、`ps_weights` | 逻辑与概率单位倾向得分、ATE/ATT/ATC/ATO/ATM 权重、重叠性截断 |
| 匹配与 IPW | `nearest_neighbor_match`、`ipw`、`aipw`、`standardized_mean_differences` | 最近邻与卡尺匹配、逆概率加权、增广逆概率加权、线性与 GLM 结局模型、平衡性诊断 |
| 诊断 | `vif`、`condition_number`、`design_diagnostics`、`balance_table`、`overlap_diagnostics` | 共线性、条件数、组间平衡、共同支撑与极端得分 |
| 学习器 | `LinearRegression`、`Ridge`、`LogisticRegression`、`clone_estimator`、`resolve_learner` | 纯 NumPy 回归与分类学习器、参数复制与学习器解析 |
| 双重机器学习 | `DMLEstimate`、`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM` | Neyman 正交得分、交叉拟合、DML1 与 DML2、PLR/IRM/PLIV/IIVM |
| 敏感性分析 | `robustness_value`、`sensitivity_analysis`、`ovb_bounds`、`dml_sensitivity`、`ovb_contour_grid` | Cinelli-Hazlett 遗漏变量敏感性、基准协变量边界、DML 的 `cf_y`、`cf_d` 与 `rho` 边界、稳健值与等高线网格 |
| 异质性分析 | `interaction_test`、`subgroup_effects`、`cate_summary`、`gates`、`blp` | 处理与调节变量交互检验、分组处理效应与同质性检验、CATE 分布汇总、GATES 分组效应与 BLP 校准检验 |
| 安慰剂与随机化推断 | `placebo_test`、`negative_control_test`、`permutation_pvalue` | 处理变量置换、整群置换、伪时间、伪单位、负对照、精确与随机置换 p 值 |
| 工具变量诊断 | `first_stage_f`、`effective_f_test`、`ar_test`、`ar_confidence_set`、`sargan_test`、`direct_effect_sensitivity`、`iv_diagnostics`、`dml_iv_diagnostics`、`dml_iv_sensitivity` | 第一阶段 F 与有效 F、Anderson-Rubin 检验与弱工具稳健置信集、Sargan 过度识别检验、直接效应敏感性、DML-IV 折叠与学习器诊断 |
| 元学习器 | `TLearner`、`SLearner`、`XLearner`、`DRLearner` | 二值处理条件下的条件平均处理效应、交叉拟合、DR 伪结局与 Crump 自动截断 |
| 不支持操作处理 | `UnsupportedOperation`、`is_unsupported` | 对形式上合法但当前不支持的操作返回非数值拒绝对象，阻止后续计算且不抛出异常 |
| 外部库结果转换 | `as_arrays`、`to_dataframe`、`to_result_dict`、`from_statsmodels_result`、`from_linearmodels_result`、`from_statspai_result` | 显式输入输出转换；外部库仅在调用相应函数时加载 |
| 结构方程模型 | `cbsem`、`sem_cb`、`path_analysis`、`plssem`、`sem_pls`、`SEMResult`、`PLSSEMResult` | CB-SEM 的 lavaan 风格语法、最大似然、标准与稳健标准误、均值结构、定义效应、拟合指标与因子得分；PLS-SEM 的反射与形成块、内加权方案、权重与载荷、信效度、bootstrap 区间 |
| 文本测量误差 | `reliability_ratio`、`attenuation_correct`、`regression_calibration`、`measurement_error_iv`、`pool_rubin`、`multiple_imputation`、`validation_debias_mean`、`validation_debias_ols`、`measurement_error_sensitivity` | 重复测量信度、经典衰减校正、回归校准、测量误差IV、Rubin合并、参数多重插补、PPI/PPI++小样本纠偏与未识别信度敏感性网格 |

### 7.2 线性模型与工具变量

```python
import numpy as np
from tbci.empirical import OLS, WLS, IV2SLS

rng = np.random.default_rng(42)
n = 200
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
x = np.column_stack([np.ones(n), x1, x2])
y = 0.5 + 1.2 * x1 - 0.4 * x2 + rng.normal(size=n)

fit = OLS(y, x, columns=["const", "x1", "x2"]).fit(cov_type="HC3")
print(fit.summary())

wfit = WLS(y, x, weights=rng.uniform(0.5, 2.0, n)).fit(
    cov_type="cluster", groups=rng.integers(0, 20, n),
)

instrument = 0.8 * x1 + rng.normal(size=n)
endog = 0.6 * instrument + rng.normal(size=n)
iv_y = 0.5 + 1.0 * endog - 0.3 * x2 + rng.normal(size=n)
iv_exog = np.column_stack([np.ones(n), x2])
iv = IV2SLS(
    iv_y, iv_exog, endog, instrument, columns=["const", "x2", "endog"],
).fit(cov_type="robust")
print(iv.summary())
print(iv.first_stage_diagnostics())
```

`OLS` 与 `WLS` 的 `cov_type` 支持 `nonrobust`、`HC0` 至 `HC3`、`cluster` 与 `clustered`；聚类协方差支持单向与双向聚类。`IV2SLS` 的 `cov_type` 支持 `unadjusted`、`robust`、`HC0` 至 `HC3` 与 `cluster`，求解方式支持 `method="pinv"` 与 `method="qr"`；`IV2SLS.predict` 按 `[exog, endog]` 顺序预测，默认使用最近一次拟合系数，不传入新数据时返回拟合值；`cov_type` 为 `kernel`、`driscoll_kraay`、`dk`、`ac` 或 `autocorrelated` 时返回 `UnsupportedOperation`，不抛出异常。诊断结果提供第一阶段 F 统计量、偏 R² 与 Shea 偏 R²。

![回归系数图](docs/images/causal_coef.png)

图 4　中文模板数据上的回归系数森林图。点表示估计值，横线表示置信区间，用于检查效应方向、大小与不确定性，不能替代识别假设与诊断。

### 7.3 面板固定效应与双重差分

```python
from tbci.empirical import PanelOLS, twfe_did

entity = np.repeat(np.arange(30), 8)
time = np.tile(np.arange(8), 30)
group = (entity < 15).astype(float)
post = (time >= 4).astype(float)
policy = group * post
y = 0.5 + 1.0 * policy + 0.2 * entity + 0.1 * time + rng.normal(size=entity.size)

panel = PanelOLS(
    y, np.column_stack([np.ones(entity.size), policy]), entity, time,
    entity_effects=True, time_effects=True, columns=["const", "policy"],
).fit(cov_type="clustered", cluster_entity=True)
did = twfe_did(y, policy, entity, time, cluster_entity=True)
print(panel.params, panel.std_errors)
print(did.att, did.att_se, did.att_conf_int)
```

`PanelOLS` 支持平衡与非平衡面板、`entity_effects`、`time_effects`、`debiased`、`auto_df`、`count_effects`、`group_debias`、稳健方差、单向聚类、双向聚类、显式多列聚类、Driscoll-Kraay 与实体自相关协方差。`cov_type` 取 `kernel`、`driscoll_kraay`、`dk`、`ac` 或 `autocorrelated` 时，`kernel` 支持 `bartlett`、`newey-west`、`parzen`、`gallant`、`qs`、`quadratic-spectral` 与 `andrews`；省略 `bandwidth` 时使用公式 `floor(4 * (T / 100) ** (2 / 9))`。`twfe_did` 返回 `EmpiricalResult` 并包含 `att`、`att_se` 与 `att_conf_int`；`event_study` 支持相对时间窗口、端点分箱、基准期省略、预处理虚拟变量与 `pretrend_test` 联合检验。

交错处理与异质效应下，传统 TWFE 可能因已处理组被用作对照而产生负权重，现代 DID 估计量针对该问题做估计与聚合上的修正：

```python
from tbci.empirical import (
    did_imputation, wooldridge_did, did_m, stacked_did, drdid,
)

bjs = did_imputation(
    y, entity, time, first_treat, covariates=covariates,
    covariate_names=["x1", "x2"], horizon=[0, 1],
)
wool = wooldridge_did(
    y, entity, time, first_treat, covariates=covariates,
    covariate_names=["x1", "x2"],
)
stack = stacked_did(
    y, entity, time, first_treat, window=(-3, 3),
    covariates=covariates, covariate_names=["x1", "x2"],
    spec="event_study", aggregation="event_time",
)
dmd = did_m(y, treat, entity, time, n_boot=100, seed=7)
drd = drdid(
    y_panel, treat_panel, post, entity=entity_panel,
    covariates=covariates_panel, method="imp",
)
```

`did_imputation` 实现 Borusyak-Jaravel-Spiess 插补估计量，先用未处理观测拟合实体与时间固定效应，再对处理观测的缺失反事实做预测，支持协变量、事件时间与聚类；`wooldridge_did` 拟合 cohort 与 period 饱和 TWFE 并按队列规模加权；`did_m` 实现 de Chaisemartin-D'Haultfoeuille 的相邻期配对估计，支持按基期处理状态分组及 bootstrap；`stacked_did` 按处理队列构造子实验堆叠，支持 `spec="event_study"` 或 `"pooled"` 与 `aggregation="event_time"` 或 `"treated_obs"`；`drdid` 实现 Sant'Anna-Zhao 面板双重稳健 2×2 估计，`method="imp"` 为改进型 IPT 估计量，`method="trad"` 为传统估计量。`did_multiplegt` 是 `did_m` 的兼容名称。重复截面 DRDID 与未实现权重方案返回 `UnsupportedOperation`。

DID 属于因果识别策略，依赖处理前平行趋势或条件平行趋势、无预期效应与处理版本稳定；上述现代估计量改变的是异质效应下的估计目标与聚合权重，不替代识别假设。数值对照包括 StatsPAI 1.43.1 的 BJS、Wooldridge 与 Stacked 结果，以及 R `DRDID::drdid_panel` 与 `DRDID::drdid_imp_panel` 的点估计和标准误，参考值保存在 `parity/modern_did_reference.json`，复现脚本为 `parity/verify_modern_did_sem.py`。

### 7.4 断点回归

```python
from tbci.empirical import rdrobust, rdbwselect

x = rng.uniform(-2.0, 2.0, 500)
y = 2.0 * (x >= 0.0) + 0.6 * x + 0.2 * x ** 2 + rng.normal(scale=0.5, size=500)
res = rdrobust(y, x)
print(res.summary())
print(res.estimate, res.se, res.ci)
bw = rdbwselect(y, x, bwselect="msetwo")
print(bw.h_left, bw.h_right, bw.b_left, bw.b_right)
```

`rdrobust` 默认执行与 StatsPAI 同源的 CCT 三步带宽级联、偏差校正与稳健方差，支持三角核、均匀核与 Epanechnikov 核，支持 `mserd`、`msetwo`、`msesum`、`msecomb1`、`msecomb2` 及其 CER 选择器；支持手动指定 `h`、`b`、`rho`、协变量、聚类、观测权重、donut、fuzzy 与 `vce` 取值 `nn`、`hc0` 至 `hc3`、`cr1` 至 `cr3`。返回值同时包含常规估计结果 `conventional_estimate`、`conventional_se` 与偏差校正后的稳健结果 `estimate`、`se`。

### 7.5 倾向得分、匹配与诊断

```python
from tbci.empirical import propensity_score, aipw, nearest_neighbor_match, overlap_diagnostics

treat = (rng.uniform(size=n) < 0.5).astype(float)
covariates = np.column_stack([rng.normal(size=n), rng.uniform(size=n)])
outcome = 1.0 + 2.0 * treat + covariates[:, 0] + rng.normal(size=n)
ps = propensity_score(covariates, treat)
print(ps.propensity[:5])
effect = aipw(outcome, treat, covariates, seed=7)
print(effect.estimand, effect.estimate, effect.se)
match = nearest_neighbor_match(outcome, treat, ps.propensity, k=1, caliper=0.1)
print(match.att, match.n_matched)
overlap = overlap_diagnostics(ps.propensity, treat)
print(overlap.summary())
```

`propensity_score` 返回 `PropensityScoreResult`；`ps_weights` 支持 `ATE`、`ATT`、`ATC`、`ATO`、`ATM` 与稳定化权重；`aipw` 默认执行交叉拟合与影响函数标准误，支持 `trim` 与 `seed`，`outcome_model` 可取 `linear`、`logit`、`probit`、`poisson`，`ps_model` 可取 `logit`、`probit`，取其他值时返回 `UnsupportedOperation` 并列出可选值；`nearest_neighbor_match` 支持有放回与无放回匹配、卡尺、精确匹配与多近邻匹配；`standardized_mean_differences` 与 `balance_table` 报告逐协变量平衡性。`overlap_diagnostics` 报告共同支撑范围、越界比例、极端得分比例、直方图重叠系数与预警标记。

### 7.6 双重机器学习

```python
from tbci.empirical import DoubleMLIRM, DoubleMLPLR

n = 400
x = rng.normal(size=(n, 2))
d = 0.6 * x[:, 0] + rng.normal(size=n)
y = 1.0 * d + 0.5 * x[:, 0] + rng.normal(size=n)

plr = DoubleMLPLR(y, d, x, ml_l="linear", ml_m="linear", n_folds=5, random_state=7).fit()
print(plr.summary())

binary_d = (d > 0.0).astype(float)
irm = DoubleMLIRM(y, binary_d, x, n_folds=5, random_state=7).fit()
print(irm.coef, irm.se, irm.ci)
```

`DoubleMLPLR` 支持 `partialling out` 与 `IV-type`；`DoubleMLIRM` 支持 `ATE` 与 `ATTE`、`normalize_ipw`、字典或数组权重；`DoubleMLPLIV` 支持 `partial_x`、`partial_z`、`partial_xz` 与单工具变量或多工具变量；`DoubleMLIIVM` 估计局部平均处理效应 LATE，支持 `always_takers`、`never_takers` 两个子组选项与 `normalize_ipw`。四个模型均支持 `dml_procedure` 取值 `dml1` 与 `dml2`、`n_folds`、`n_rep`、显式 `smpls` 与 `random_state`；`fit` 返回 `DMLEstimate`，保存 `coef`、`theta`、`se`、`t_stat`、`pval`、`ci`、`summary()` 与 `nuisance_predictions`、`psi`、`psi_a`、`psi_b`、`all_coef`、`all_se` 等诊断字段。

默认学习器为纯 NumPy 实现，`ml_l`、`ml_m`、`ml_g` 可传入 `LinearRegression()`、`Ridge()`、`LogisticRegression()`，也可传入字符串简写 `linear`、`ridge`、`logistic` 或任意符合 scikit-learn 协议的估计器。分类器用于二值 0/1 变量；`DoubleMLPLR` 的 `IV-type` 遇到二值结局时返回 `UnsupportedOperation`，不抛出异常。`DoubleMLPLIV` 的多工具变量 `IV-type`、`partial_z` 或 `partial_xz` 配合 `IV-type` 时同样返回 `UnsupportedOperation`，并在 `supported_options` 与 `alternatives` 中说明可用方法。`DoubleMLIRM` 与 `DoubleMLIIVM` 要求处理变量为 0/1；`DoubleMLIIVM` 要求工具变量为 0/1 且仅有一列。

### 7.7 元学习器

```python
from tbci.empirical import DRLearner, TLearner, XLearner

t = (rng.uniform(size=n) < 0.5).astype(float)
outcome = 1.0 + 2.0 * t + x[:, 0] + rng.normal(size=n)

t_model = TLearner().fit(outcome, t, x)
x_model = XLearner().fit(outcome, t, x)
dr_model = DRLearner(n_folds=3, random_state=7).fit(outcome, t, x)
print(t_model.ate(x), x_model.effect(x)[:3], dr_model.ate(x))
```

`TLearner` 按处理组分别拟合结局模型；`SLearner` 将处理变量作为特征加入单一结局模型，允许 `X=None`；`XLearner` 利用两个处理组的结局模型差值构造插补效应，再以倾向得分加权两组的条件效应模型；`DRLearner` 交叉拟合倾向得分与结局均值，按 `min_propensity` 截断后构造伪结局，并对 `X` 做最终回归，`trimming_threshold` 支持 `None`、0 至 0.5 的浮点数或 `"auto"`，`"auto"` 复现 EconML 0.17.1 的 Crump 最优截断阈值，并将阈值与截断掩码记录在 `trimming_threshold_` 与 `trim_mask_` 中。`DRLearner` 支持 `n_rep` 重复交叉拟合与 `agg` 或 `mc_agg` 取 `mean` 或 `median`，每轮独立交叉拟合后对倾向得分、`mu0` 与 `mu1` 聚合，再构造一次伪结局并拟合最终模型。以上四个学习器均支持 `effect(X=None)`、`predict(X=None)`、`ate(X=None)` 与 `score(Y, T, X=None)`，二值处理标签按升序编码，不要求为 0 和 1；处理变量不是恰好两个水平时，`fit` 返回 `UnsupportedOperation`，重复调用 `effect`、`ate`、`predict` 仍返回该拒绝对象，不会继续数值计算或抛出异常。多类别处理、连续处理元学习器与多维结局仍返回 `UnsupportedOperation`。

`UnsupportedOperation` 提供 `supported=False`、`operation`、`reason`、`supported_options`、`alternatives`、`summary()` 与 `to_dict()`；`bool(result)` 为 `False`，`is_unsupported(result)` 用于显式判定。格式错误、维度不匹配、缺失值与非有限值仍按常规输入约定抛出 `ValueError` 或 `TypeError`；模型能力或数据域不支持时返回该对象，不以异常表达功能缺失。

### 7.8 交错双重差分、合成控制与因果发现

```python
from tbci.empirical import callaway_santanna, synthetic_control, pc_algorithm

cs = callaway_santanna(
    y, entity, time, cohort, control_group="nevertreated", base_period="universal",
)
print(cs.att_simple, cs.se_simple)

sc = synthetic_control(
    y_panel, units, times, treated_unit=0, treatment_time=12.0,
    v_method="equal", placebo=False,
)
print(sc.estimate, sc.weights)

pc = pc_algorithm(data, alpha=0.05)
print(pc.n_edges, pc.skeleton)
```

`callaway_santanna` 估计组别-时期 ATT、事件研究与预趋势联合检验，支持 `nevertreated` 与 `notyettreated` 控制组、`universal` 与 `varying` 基期以及聚类影响函数；`sun_abraham` 估计交互加权事件研究；`goodman_bacon` 输出平衡面板 TWFE 分解诊断。协变量、抽样权重、重复截面、不平衡面板、乘数自助抽样带与 `ref_p != -1` 返回 `UnsupportedOperation`。

`synthetic_control` 实现 Abadie-Diamond-Hainmueller 权重、`equal`、`regression`、`nested` 与 `auto` 的 V 选择、纯 NumPy 单纯形最小二乘与 Nelder-Mead 外层搜索、安慰剂与留一推断。默认开启安慰剂或留一推断且有效供体少于 2 个时返回 `UnsupportedOperation`；处理组或有效供体的预处理期协变量存在缺失值时同样返回 `UnsupportedOperation`。

`pc_algorithm` 实现 PC-stable 骨架、Fisher-z 条件独立检验与 Meek R1 至 R4 定向规则，支持 `forbidden` 与 `required` 背景边；结果对象提供 `skeleton`、`cpdag`、`edges`、`undirected_edges`、`separating_sets` 与 `to_dict()`。非 Fisher-z 检验、奇异相关矩阵、重复列与非数值输入返回 `UnsupportedOperation`。`backend` 取 `"auto"`、`"rust"` 或 `"python"`：骨架搜索与批量 Fisher-z 检验由 Rust 扩展中的 `pc_skeleton` 与 `fisher_z_batch` 执行，`"auto"` 在扩展可用时选用 Rust，否则退回 Python；结果对象记录实际使用的 `backend`。`fisher_z_pvalues(corr, n, queries, backend="auto")` 可对同一相关矩阵下的条件独立检验批量求 p 值。

### 7.8.1 完整因果发现工具箱 tbci.causallearn

`tbci.causallearn` 完整纳入 causal-learn 与 LiNGAM 的约束基、评分基、置换基、函数因果模型与隐变量因果发现实现，所有内部导入已改写为 `tbci.causallearn` 命名空间，随包分发上游 MIT 许可证；`import tbci.causallearn` 按需延迟导入，核心包仍只依赖 NumPy。重型方法通过 `pip install "pytbci[discovery]"` 启用，神经与核方法通过 `discovery-torch` 启用。

```python
from tbci.causallearn import pc, fci, ges, dges, boss, grasp, bic_exact_search, DirectLiNGAM

cg = pc(data, alpha=0.05, progress=True)
record = ges(data, score_func="local_score_BIC_from_cov", progress=True)
order = DirectLiNGAM(random_state=0).fit(data, progress=True).causal_order
```

`tbci.causallearn`提供228项顶层快捷导出并保持按需延迟加载，覆盖全部主要入口与图、条件独立检验、评分函数：

- 约束基：`pc`、`pc_alg`、`mvpc_alg`、`fci`、`cdnod`、`cdnod_alg`、`mvcdnod_alg`及FCI定向规则函数。
- 评分基：`ges`、`dges`、`bic_exact_search`、`calm`、`CALM`及ExactSearch与DGES辅助函数。
- 置换基：`boss`、`grasp`、`Order`、`GST`。
- 函数因果与LiNGAM：`DirectLiNGAM`、`ICALiNGAM`、`RCD`、`BottomUpParceLiNGAM`、`LongitudinalLiNGAM`、`MultiGroupDirectLiNGAM`、`VARLiNGAM`、`VARMALiNGAM`、`CausalEffect`、`ANM`、`PNL`、`lingam`、`CAMUV`。
- 隐变量与Granger：`RLCD`、`GIN`、`GIN_MI`、`Granger`、`CovRank`、`pc_true_cov_rank`、`pc_cov_rank`、`fci_true_cov_rank`、`fci_cov_rank`、`LatentGroups`。
- 条件独立检验：`CIT`、`FisherZ`、`KCI`、`FastKCI`、`RCIT`、`Chisq_or_Gsq`、`MV_FisherZ`、`MC_FisherZ`、`D_Separation`、`KCI_UInd`、`KCI_CInd`。
- 图与工具：`GeneralGraph`、`Dag`、`Graph`、`CausalGraph`、`GraphNode`、`Edge`、`Endpoint`、`NodeType`、`dag2cpdag`、`dag2pag`、`pdag2dag`、`fas`、`meek`、`skeleton_discovery`、`BackgroundKnowledge`、`GraphUtils`、`load_dataset`、`local_score_BIC`、`local_score_BIC_from_cov`、`local_score_BDeu`。

主要入口 PC、FCI、CDNOD、GES、BOSS、GRaSP、ExactSearch、DirectLiNGAM、ICALiNGAM、CALM、PNL、ANM 均支持统一 `progress` 参数，可传 `True` 或 `(done, total, info)` 回调。DAG2CPDAG、PDAG2DAG、环检测与因果序提取重写了 Python 热点并保持结果等价，GES 在 16 变量稠密数据上由约 0.79 秒降至约 0.20 秒。跨平台构建由 `.github/workflows/cross-platform.yml` 在 Windows、Linux 与 macOS 上对 Python 3.8、3.10、3.12 执行 Rust 测试、maturin 构建、安装与冒烟测试。

### 7.9 因果森林

```python
from tbci.empirical import CausalForest, LinearMomentForest

forest = CausalForest(n_estimators=50, min_samples_leaf=10, random_state=7).fit(y, t, x)
cate = forest.effect(x_new)
se = forest.predict_var(x_new) ** 0.5

linear_forest = LinearMomentForest(
    n_estimators=30, min_samples_leaf=15, random_state=7,
).fit(y, t, x, y_res=y_res, t_res=t_res)
```

`CausalForest` 以处理残差平方为 Hessian、处理残差与结局残差乘积为梯度矩构造 honest 森林，输出条件平均处理效应与森林方差；`LinearMomentForest` 以处理残差乘增广协变量矩阵作为矩设计，叶节点给出局部线性参数，可用于高维异质效应估计。两者共享 honest 子样本划分、矩损失梯度与 Hessian 分裂、交叉拟合线性局部中心化、显式 `y_res` 与 `t_res` 输入、最大特征数与最小叶样本约束。当前叶子方差使用稳健三明治方差加树间方差，未声明与 EconML GRF 方差定义逐值等价。结局模型非 `linear`、连续处理配逻辑倾向、线性矩设计协变量超过 20 个或样本不足以支持 honest 划分时返回 `UnsupportedOperation`。

### 7.10 外部库结果转换

核心估计器不导入外部库。`tbci.empirical.interop` 提供显式转换：

```python
from tbci.empirical.interop import (
    as_arrays, to_dataframe, to_result_dict, from_statsmodels_result,
    to_external_result, to_statspai_result,
)

x_mat, names = as_arrays({"x1": [1.0, 2.0, 3.0], "x2": [4.0, 5.0, 6.0]})
df = to_dataframe(x_mat, names)
summary = to_result_dict(fit)
external = to_external_result(fit)
```

`as_arrays` 接受 NumPy 数组、映射或 DataFrame 形状对象并拒绝非有限值；`to_dataframe` 仅在调用时导入 pandas；`from_statsmodels_result`、`from_linearmodels_result` 与 `from_statspai_result` 使用鸭子类型读取外部拟合结果，不使外部库成为运行时依赖；`to_external_result` 输出统一 `ExternalResult`，并支持复制、字典与鸭子类型标量结果输入；`to_statspai_result` 仅在调用且安装 StatsPAI 时导入其 `CausalResult`。`tbci.empirical.capabilities` 提供 `list_capabilities`、`get_capability` 与 `capability_matrix`，集中登记各功能模块、函数、支持选项与拒绝条件。

### 7.11 外部因果估计算法的转换

`tbci.empirical.adapters` 提供与主题模型转换模块对应的独立接口，将外部函数、第三方估计器或自定义算法转换至统一结果对象，且不在导入时加载外部包。

```python
import numpy as np
from tbci.empirical.adapters import register_causal_estimator, fit_causal_estimator

def mean_diff(y, d):
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    treated = y[d == 1]
    control = y[d == 0]
    return {
        "estimate": float(treated.mean() - control.mean()),
        "se": float((treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size) ** 0.5),
        "nobs": int(y.size),
        "method": "external_mean_diff",
    }

register_causal_estimator("demo_mean_diff", mean_diff, overwrite=True)
result = fit_causal_estimator("demo_mean_diff", y, d)
```

- `normalize_external_output` 将包含 `estimate` 的映射或对象规范为 `ExternalResult`；不包含 `estimate` 的映射保留为多参数摘要；原生 `EmpiricalResult`、`ExternalResult` 与 `UnsupportedOperation` 原样返回；包含 `params` 与 `cov`、`params` 与 `cov_params` 或 `to_dict` 的结果分别按 linearmodels、statsmodels 或字典结果转换。
- `CallableEstimator` 支持 `.fit` 返回规范化结果、`.fit_raw` 返回外部原始对象、`.describe` 输出描述信息；`adapt_external_estimator` 仅转换不注册。
- `register_causal_estimator` 可用作装饰器，支持 `overwrite`、`result_adapter` 与 `metadata`；`get_causal_estimator`、`list_causal_estimators`、`describe_causal_estimator` 与 `unregister_causal_estimator` 用于管理注册表。
- 外部函数返回 `UnsupportedOperation` 时，转换模块原样传递拒绝对象，不继续估计也不抛出异常。
- 进行一致性对照或性能基准测试时，可选安装 `doubleml`、`econml`、`statsmodels`、`linearmodels` 与 `statspai`；运行时估计器与示例不依赖这些库。

### 7.12 敏感性分析

```python
from tbci.empirical import OLS, sensitivity_analysis, dml_sensitivity

fit = OLS(y, x, columns=["const", "x1", "x2"]).fit(cov_type="nonrobust")
report = sensitivity_analysis(
    fit, "x1", benchmark_covariates="x2", kd=[1.0, 2.0], alpha=0.05,
)
print(report.stats.rv_q, report.stats.rv_qa, report.bounds)

plr_sensitivity = dml_sensitivity(
    plr, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95, null_hypothesis=0.0,
)
print(plr_sensitivity.theta_lower, plr_sensitivity.theta_upper,
      plr_sensitivity.rv, plr_sensitivity.rva)
```

`tbci.empirical.sensitivity` 仅依赖标准库与 NumPy，包含三类接口。第一类为 Cinelli-Hazlett 数值函数 `partial_r2`、`partial_f2`、`robustness_value`、`adjusted_estimate`、`adjusted_se`、`adjusted_t` 与 `sensitivity_stats`，接受显式 `estimate`、`se`、`dof`，并分别报告 `rv_q` 与考虑抽样不确定性的 `rv_qa`。第二类为 `ovb_bounds`、`sensitivity_analysis` 与 `ovb_contour_grid`，基于经典同方差 OLS 结果计算基准协变量边界、调整后估计与置信区间以及部分 R² 等高线网格，支持单个基准变量、变量列表与命名分组字典。第三类为 `dml_sensitivity` 与 `dml_sensitivity_variation`，对 `DoubleMLPLR` 与 `DoubleMLIRM` 计算 `theta_lower`、`theta_upper`、`se_lower`、`se_upper`、置信区间、最大偏误 `max_bias`、稳健值 `rv` 与 `rva`，并支持多重复抽样下的中位数聚合。

识别口径与边界如下。`sensitivity_analysis` 仅对 `method="ols"` 且 `cov_type="nonrobust"` 的经典 OLS 结果执行部分 R² 偏误调整；遇到 `IVResult` 时返回 `UnsupportedOperation`，说明 Cinelli-Hazlett 公式并不等价于 2SLS 排除限制敏感性，并指向 `iv_sensitivity`；遇到稳健、聚类协方差或 WLS 同样返回带替代方案的拒绝对象。DML 敏感性对应 PLR 与 IRM，`nu2` 非正时按 DoubleML 规则改用 Riesz 表示方差并给出运行时告警；PLIV 与 IIVM 返回 `UnsupportedOperation`。数值定义已与 R `sensemakr 0.1.6` 以及 DoubleML-Python `0.11.5` 对照，复现脚本为 `parity/run_empirical.py --group sensitivity`。

### 7.13 异质性分析

```python
import numpy as np
from tbci.empirical import interaction_test, subgroup_effects, gates, blp, cate_summary

rng = np.random.default_rng(7)
n = 400
X = rng.normal(size=(n, 2))
z = rng.normal(size=n)
treat = (rng.random(n) < 0.5).astype(float)
region = np.where(X[:, 0] > 0.0, "high", "low")
y = 1.0 + 1.5 * treat + 0.8 * treat * X[:, 0] + z + rng.normal(size=n)
cate_hat = 1.5 + 0.8 * X[:, 0]

inter = interaction_test(y, treat, X, z, moderator_names=["x1", "x2"])
print(inter.terms[0]["estimate"], inter.joint.pvalue)

sub = subgroup_effects(y, treat, region, z)
print(sub.rows, sub.homogeneity.pvalue)

gate = gates(y, treat, cate_hat, covariates=X, n_groups=4)
print(gate.rows, gate.homogeneity.pvalue)
print(gate.overall_ate, gate.overall_se)

cal = blp(y, treat, cate_hat, covariates=X)
print(cal.slope, cal.slope_zero_test.pvalue, cal.slope_one_test.pvalue)
print(cate_summary(cate_hat, groups=region).overall)
```

`tbci.empirical.heterogeneity` 覆盖五类接口。`interaction_test` 拟合处理变量、调节变量主效应、可选协变量与处理变量乘调节变量的线性交互模型，报告每个调节变量对应的条件效应斜率与联合 Wald 检验。`subgroup_effects` 要求二值处理在每个分组内均有处理组与控制组，拟合分饱和回归，报告各组处理效应、组内样本量与处理组控制组人数，并以联合 Wald 检验比较各组处理效应是否相同。`cate_summary` 汇总 CATE 预测值的均值、标准差、分位数、正值占比，并支持按分组输出。`gates` 按 CATE 预测值排序并等分为若干组，以 AIPW 伪结局的分组均值估计组平均处理效应，使用组内样本方差计算标准误，以单因素方差分析 F 检验比较各组是否同质。`blp` 以中心化 CATE 预测值回归 AIPW 伪结局，报告中位数校准斜率、HC1 标准误与置信区间，提供斜率等于零与斜率等于一的校准检验。

识别与使用边界如下。异质性分析描述条件处理效应差异，不改变处理分配机制，也不提供新的识别策略；交互模型要求处理变量外生或条件可忽略，分组估计要求分组内重叠性成立，GATES 与 BLP 的因果解释沿用 AIPW 的识别假设。若 `cate_hat` 在当前样本内拟合，应通过交叉拟合或留出样本生成预测，避免过拟合导致 GATES 与 BLP 的组间差异虚高。分组效应与交互项支持 `nonrobust`、`HC0`、`HC1`、`HC2`、`HC3` 协方差；聚类协方差会返回清晰的 `ValueError`。`gates` 与 `blp` 在未提供 `scores` 时调用 `aipw` 生成伪结局，默认 5 折交叉拟合、逻辑回归倾向得分、线性结局模型与 0.01 截断，随机种子为 42；不支持的学习器或模型返回 `UnsupportedOperation`，不生成数值结果。

外部对照覆盖三类参考实现。`interaction_test` 与 `subgroup_effects` 对照 statsmodels OLS 与 HC1 Wald 检验，系数、标准误、p 值、置信区间、联合 F 统计量与 p 值逐值一致。`gates` 的组均值、标准误、置信区间、总体 ATE 与方差分析 F 检验对照 R `lm` 与 `anova`；`blp` 的截距、斜率、HC1 标准误、t 统计量、p 值与置信区间对照 R `lm` 配合 `sandwich::vcovHC` 与 `lmtest::coeftest`；`cate_summary` 的分位数与离散度对照 R `quantile` 与 `sd`。`gates` 与 `blp` 的 AIPW 路径核对整体 ATE 与 `aipw` 估计完全一致，复现脚本为 `parity/run_empirical.py --group heterogeneity`。

### 7.14 安慰剂检验与随机化推断

```python
from tbci.empirical import negative_control_test, permutation_pvalue, placebo_test

placebo = placebo_test(
    y, treat, covariates=x, scheme="permutation", n_rep=999, seed=42,
    alternative="two-sided",
)
print(placebo.observed, placebo.pvalue, placebo.n_fail)

clustered = placebo_test(
    y, treat, clusters=cluster_id, scheme="cluster", n_rep=499, seed=42,
)
exact = placebo_test(y_small, treat_small, scheme="permutation", exact=True)
negative = negative_control_test(y_control, treat, x, cov_type="HC1")
```

`placebo_test` 以处理重分配后的统计量构造参考分布。默认估计器为处理变量在含截距回归中的 OLS 系数，也可传入接收 `y` 与重分配处理变量的可调用估计器。`scheme` 支持个体置换、整群置换、实体内伪时间轮换与平衡面板伪单位整块重分配；整群置换要求处理变量在群内恒定，伪单位重分配要求各实体等长。结果保存 `observed`、`placebo`、`pvalue`、`pvalue_two_sided`、`pvalue_greater`、`pvalue_less`、`n_rep`、`n_success`、`n_fail`、`failures`、`seed` 与 `exact`。随机置换的 p 值采用 `(1 + 极值数) / (B + 1)`，精确枚举对极小样本遍历全部二元处理组合并按浮点容差处理并列统计量；重分配抽样失败会记入 `n_fail` 与 `failures`，全部失败时抛出 `ValueError`。`negative_control_test` 在负对照结局上以 HC1 协方差检验处理系数是否为零；`permutation_pvalue` 提供双侧、大于与小于三种极值计数。

识别口径如下。安慰剂检验针对处理分配机制或结果测量机制是否产生伪效应提供诊断，不能替代识别策略本身；拒绝原假设说明观察到的处理关联难以由所用重分配方案解释，不拒绝也不证明识别假设成立。伪时间与伪单位方案检验处理时间或处理单位错配下的效应，要求数据结构与重分配方案相符。数值定义已与 R `combn` 精确置换、`lm`、`sandwich::vcovHC` 与 `lmtest::coeftest` 对照，复现脚本为 `parity/run_empirical.py --group placebo`。

### 7.15 工具变量与 DML-IV 诊断

```python
from tbci.empirical import (
    ar_confidence_set, ar_test, dml_iv_diagnostics, effective_f_test,
    first_stage_f, iv_diagnostics,
)

first = first_stage_f(y, d, z, x, cov_type="HC1")
effective = effective_f_test(y, d, z, x, vcov="HC1")
ar = ar_test(y, d, z, x, beta0=0.0, cov_type="nonrobust")
ci = ar_confidence_set(y, d, z, x, alpha=0.05, cov_type="nonrobust")
report = iv_diagnostics(y, d, z, x, ar_grid_points=201)

pliv = DoubleMLPLIV(y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear").fit()
diag = dml_iv_diagnostics(pliv, y=y, d=d, z=z, covariates=x)
```

`first_stage_f` 报告控制协变量后的偏第一阶段 F，支持经典与 HC0/HC1 Wald 形式；`effective_f_test` 实现 Olea-Pflueger 有效 F，HC1 肉矩阵与 `n / df_resid` 缩放与 StatsPAI 一致，经典路径退化为第一阶段 F。`ar_test` 在经典路径给出与 R `ivmodel::AR.test` 一致的调整变量 F 统计量，在 HC1 路径给出工具变量系数的稳健 Wald 卡方统计量；`ar_confidence_set` 对经典路径解析求解二次不等式，返回有限区间或无界并集，对 HC1 路径在网格上反演并通过二分细化边界，未闭合外边界以无穷端点报告。`sargan_test` 在过度识别时给出经典 `n R^2` 与 HC1 稳健版本，恰好识别时返回 `UnsupportedOperation`；`direct_effect_sensitivity` 对单工具变量施加直接效应假设 `delta` 并重新估计 2SLS；`iv_diagnostics` 汇总上述结果。

`dml_iv_diagnostics` 读取 `DoubleMLPLIV` 或 `DoubleMLIIVM` 保存的重复级得分与折编号，报告各折估计、留一折估计、折叠范围、交叉拟合干扰函数 R 方，并在提供原始 `y/d/z/covariates` 时附加第一阶段、有效 F、Anderson-Rubin 与过度识别诊断。`dml_iv_sensitivity` 比较不同学习器与折数的 DML-IV 估计及标准误。诊断结果不构成新的识别策略，弱工具稳健置信集仍以工具变量外生性与排除限制为前提；数值定义已与 R `ivmodel`、`ivreg` 以及 StatsPAI 1.43.1 对照，复现脚本为 `parity/run_empirical.py --group iv_diagnostics`。

### 7.16 设计诊断与 PSM 衔接

```python
from tbci.empirical import (
    did_placebo_time, did_placebo_unit, did_pretrend_sensitivity,
    matched_sample_data, nearest_neighbor_match, rd_balance_test,
    rd_density_test, rd_placebo_test, rd_sensitivity, to_lavaan_csv,
)

trend = did_pretrend_sensitivity(
    y, entity, time, event_time, window=(-3, 2), reference=-1,
)
time_placebo = did_placebo_time(y, entity, time, treat, n_rep=199, seed=42)
unit_placebo = did_placebo_unit(y, entity, time, treat, n_rep=199, seed=42)

density = rd_density_test(running, cutoff=0.0, bandwidth=0.25)
balance = rd_balance_test(covariates, running, cutoff=0.0, bandwidth=0.6)
placebo = rd_placebo_test(y, running, [0.4], cutoff=0.0, bandwidth=0.4)
sens = rd_sensitivity(y, running, base_bandwidth=(0.6, 0.6),
                      bandwidth_multipliers=(0.75, 1.0, 1.25),
                      donuts=(0.0, 0.05))

matched = nearest_neighbor_match(y, treat, score, k=2, replace=True,
                                 covariates=x, columns=["x1", "x2"])
sample = matched_sample_data(matched, y, treat, x,
                             covariates_names=["x1", "x2"])
to_lavaan_csv(matched, y, treat, x, "matched.csv",
              covariates_names=["x1", "x2"])
```

`did_pretrend_sensitivity` 调用事件研究估计，报告联合预趋势检验、以参考期为锚点的线性预趋势斜率、对各处理后相对期做线性外推后的调整均值，以及逐一删除每个处理前相对期后重新估计的敏感性表；在端点归并开启时，删除端点期会同时移除归并到该端点的全部观测。调整量用于展示预趋势方向对处理后系数的潜在影响，不构成正式的局部识别边界。`did_placebo_time` 与 `did_placebo_unit` 以 TWFE 估计器作为置换引擎，分别检验处理时点错配与处理单位错配下的伪效应。

`rd_density_test` 在截断点两侧对称窗口内统计样本数并给出精确双侧二项检验，用于发现运行变量在阈值附近的局部不连续；该诊断不等同于完整的 Cattaneo-Jansson-Ma 操纵检验。`rd_balance_test` 检验协变量在断点处的跳跃，`rd_placebo_test` 检验伪断点处的跳跃，`rd_sensitivity` 在不同带宽乘数与 donut 窗格上复算断点估计。`matched_sample_data` 输出匹配样本的唯一行与 ATT 权重，`to_lavaan_csv` 以标准库写出可供路径分析外部工具读取的 CSV，`to_semopy_data` 在 pandas 可用时返回等价 DataFrame。匹配对象的 `weights` 为归一到处理组与对照组各总和为 1 的 ATT 权重，原有 `match_weights` 保留控制槽位 `1/k` 的旧口径以保持兼容。

数值定义已与 R `lm` 的预趋势联合检验与逐期删除、R `binom.test` 的密度对称检验、R `rdrobust` 的主估计、带宽缩放、伪断点与协变量平衡，以及 R 读取导出 CSV 后的加权统计对照，复现脚本为 `parity/run_empirical.py --group design_diagnostics`。

### 7.17 实验随机化设计、平衡诊断与随机化推断

```python
from tbci.empirical import (
    block_randomization, cluster_randomization, complete_randomization,
    experiment_effect, randomization_balance, randomization_test,
    simple_randomization, stratified_randomization,
)

complete = complete_randomization(60, n_treated=30, seed=42)
stratified = stratified_randomization(strata, n_treated=3, seed=42)
blocked = block_randomization(blocks, n_treated=2, seed=42)
clustered = cluster_randomization(
    cluster_ids, n_clusters_treated=5, seed=42,
)
grouped_cluster = cluster_randomization(
    cluster_ids, prob=[0.5, 0.5], strata=strata_cluster, seed=42,
)

balance = randomization_balance(complete.assignment, covariates,
                                columns=["age", "income"])
test = randomization_test(y, complete.assignment, n_rep=999, seed=42)
exact = randomization_test(y, complete.assignment, exact=True)
effect = experiment_effect(y, complete.assignment)
```

随机化设计函数返回 `RandomizationDesign`，保存单位级分配、各臂计数、种子、分层或区组标签，以及整群设计下的簇级分配、簇大小与簇级计数。`simple_randomization` 对每个单位独立抽取臂标签；`complete_randomization` 与 `block_randomization` 采用与 `randomizr::complete_ra` 一致的余数分配规则，前者固定总体各臂计数，后者在每个区组内固定分配；`stratified_randomization` 在每个分层内执行固定计数分配；`cluster_randomization` 对整簇分配并将簇标签扩展到单位，支持簇嵌套于分层的分层整群设计。二分类设计可用 `n_treated` 或 `n_clusters_treated` 指定处理数量，多臂设计通过 `prob` 指定各臂概率。

`randomization_balance` 报告各协变量的处理组均值、对照组均值、均值差、Imbens-Rubin归一化差异、Welch或等方差t检验与p值，以及以处理变量对所有协变量回归得到的omnibus F检验；协变量存在共线时按设计矩阵秩确定分子自由度。`randomization_test` 以置换分布检验实验处理效应，支持完全随机化、分层内置换、整群置换与分层整群置换，统计量默认为处理组与对照组均值差，也可传入可调用统计量；完全随机化下可做精确枚举，置换p值复用 `permutation_pvalue` 的有限样本规则。`experiment_effect` 给出均值差、Welch标准误、Welch自由度、t统计量、p值与置信区间；整群设计的效应与区间应按簇级分析另行处理。

随机化设计属于识别策略，均值差与置换检验属于该设计下的估计与推断工具，不能替代对实际执行与依从性的核查。设计分配与 StatsPAI 1.43.1 的简单随机化、完全随机化含余数抽样、分层随机化、区组随机化、整群随机化与分层整群随机化逐值一致，平衡诊断的均值、归一化差异、t检验、omnibus F与StatsPAI一致，Welch效应与精确置换p值与R `t.test`、`combn` 对照通过，复现脚本为 `parity/run_empirical.py --group experiment`。

### 7.18 结构方程模型

`tbci.empirical` 同时实现协方差结构方程模型 CB-SEM 与偏最小二乘结构方程模型 PLS-SEM，两者使用统一的 lavaan 风格模型语法并共享数据字典输入。

```python
from tbci.empirical import cbsem, plssem

cb_model = """skill =~ t1 + t2 + t3
m ~ a*skill + b*x
y ~ c*m + d*skill + e*x
indirect := a*c"""

cb = cbsem(cb_model, data, se="robust", meanstructure=True)
print(cb.fit["cfi"], cb.fit["rmsea"], cb.fit["srmr"])
print(cb.r2, cb.factor_scores["skill"][:5])

pls_model = """m ~ x + skill
y ~ m + skill + x
skill =~ t1 + t2 + t3
x =~ x
m =~ m
y =~ y"""

pls = plssem(pls_model, data, scheme="path", n_boot=500, seed=42)
print(pls.gof, pls.r2["y"], pls.reliability["skill"]["ave"])
print(pls.to_dict()["outer_model"][0])
```

CB-SEM 支持 `=~` 测量方程、`~` 回归路径、`~~` 协方差、`~ 1` 均值或截距、固定载荷与路径、标签等值约束、`NA` 自由参数、`std_lv` 潜变量标准化、`auto_cov_y`、均值结构、标准化解、定义效应 `:=`、因子得分、R² 与拟合指标，包括卡方、df、p 值、CFI、TLI、RMSEA 及其置信区间、SRMR、logL、AIC、BIC 与 `npar`。`se="standard"` 给出正态理论标准误，`se="robust"` 给出与 lavaan `se="robust"` 一致的 Huber-White 三明治标准误、缩放卡方与缩放因子；`se="bootstrap"` 不支持并抛出 `ValueError`，多组、分类指标与 FIML 缺失同样不在当前范围内。含缺失值的行按整行删除，`n_obs` 与 `n_dropped` 记录有效样本数与删除行数。

PLS-SEM 支持反射块 `=~` 与形成块 `<~`，`scheme` 取 `"path"`、`"centroid"` 或 `"factorial"`；返回外层权重与载荷、指标共同度与冗余度、路径系数、R²、f²、VIF、AVE、复合信度 DG.rho、Cronbach α、HTMT、Fornell-Larcker 准则与交叉载荷，以及 GoF。`n_boot > 0` 时按固定种子执行 bootstrap 并给出标准误与百分位区间；`n_boot=0` 时 `bootstrap` 为 `None`。PLS 中 `:=` 定义效应会显式抛出 `ValueError`。

SEM 属于测量模型，路径系数在横截面数据中只表示条件关联，因果解释依赖理论指定的方向、无遗漏混杂与外生性假设；CB-SEM 与 PLS-SEM 的估计目标不同，不能以拟合指标高低直接判断两者优劣。CB-SEM 数值与 R `lavaan` 的标准与稳健估计逐值一致，PLS-SEM 与 R `plspm` 的载荷、路径、R²、AVE、DG.rho、Cronbach α、共同度、冗余度与 GoF 在 `1e-6` 量级一致，块内权重范数相差一个常数，方向一致。参考值保存在 `parity/sem_reference.json`，生成脚本为 `parity/sem_reference.R`，复现校验脚本为 `parity/verify_modern_did_sem.py`。

### 7.19 文本测量误差与验证集纠偏

主题比例、embedding投影或大语言模型打分作为解释变量进入回归时，观测值只是潜在构念的带噪测量。经典测量误差会使回归系数向零方向收缩，需要把测量误差校正与因果识别策略分开处理。`tbci.empirical.measurement_error` 全部以标准库与 NumPy 实现：

```python
import numpy as np
from tbci.empirical import (
    OLS, attenuation_correct, measurement_error_iv, measurement_error_sensitivity,
    multiple_imputation, pool_rubin, regression_calibration, reliability_ratio,
    validation_debias_mean, validation_debias_ols,
)

# 同一文本重复打分，形状为文档数乘重复次数
reliability = reliability_ratio(repeated_scores)
print(reliability.reliability_single, reliability.reliability_average)

# 已知信度时校正衰减偏误，可为系数或已拟合的 EmpiricalResult
naive = OLS(y, np.column_stack([np.ones(len(y)), score, controls]),
            add_constant=False, missing="raise").fit()
corrected = attenuation_correct(naive, reliability.reliability_single)

# 内部验证集：真实指标在验证行有值，其余行为 NaN
calibrated = regression_calibration(
    y, score, controls, true_exposure=true_score, exposure_name="ai_score"
)
# 外部验证集
calibrated_external = regression_calibration(
    y, score, controls,
    validation_proxy=score_val, validation_true=true_score_val,
    validation_covariates=controls_val, exposure_name="ai_score",
)
# 两次条件独立打分互为重复测量，第二次打分作为工具变量
iv = measurement_error_iv(y, score_run1, score_run2, controls,
                          exposure_name="ai_score")

# 基于验证样本的参数多重插补与 Rubin 合并，返回值已包含合并后的推断
pooled = multiple_imputation(
    y, score, true_exposure=true_score, covariates=controls,
    m=30, random_state=42, exposure_name="ai_score",
)
# 若已有同一目标的多次完整数据估计，可直接调用 Rubin 合并
pooled_direct = pool_rubin(estimates, std_errors=se, complete_df=len(y) - 4)

# 人工标注验证集与未标注语料上的 PPI/PPI++ 纠偏
mean_est = validation_debias_mean(y_audit, yhat_audit, yhat_unlabeled)
ols_est = validation_debias_ols(
    X_audit, y_audit, yhat_audit, X_unlabeled, yhat_unlabeled,
    names=["ai_score"], target="ai_score",
)

# 缺少验证样本时报告不同信度下的校正结果
sensitivity = measurement_error_sensitivity(
    calibrated, reliability_bounds=(0.5, 1.0), term="ai_score"
)
```

| 接口 | 作用 | 主要假设与限制 |
| --- | --- | --- |
| `reliability_ratio` | 由同一批单位的重复测量估计单次信度 ICC(1) 与均值信度 ICC(1,k) | 单因素随机效应方差分析；重复测量需为同一潜在量的平行测量 |
| `attenuation_correct` | 按已知信度 λ 将系数除以 λ，并按 delta 法传播信度与回归不确定性 | 经典独立测量误差；信度未知时仅作敏感性分析 |
| `regression_calibration` | 用验证样本拟合真实指标对带噪代理与协变量的校准模型，再变换主样本结果 | 需要内部或外部验证样本、校准模型正确且可迁移；delta 方差采用 R `mecor` 口径，将校准拟合与结局拟合视为独立估计，内部验证可用配对 bootstrap |
| `measurement_error_iv` | 将第二次独立打分作为带噪代理的工具变量完成 2SLS | 两次打分的误差相互独立，第二次打分仅通过真实指标影响结局 |
| `pool_rubin` | 合并多次完整数据估计，按 Barnard-Rubin 自由度做 t 推断 | 各次估计基于同一估计目标；需要提供估计值方差或标准误 |
| `multiple_imputation` | 从验证样本后验分布抽取校准系数，插补潜在指标的条件均值，再以 Rubin 规则合并结局模型 | 参数化验证样本插补；不向插补值额外添加独立残差噪声，以免重新引入衰减偏误 |
| `validation_debias_mean`、`validation_debias_ols` | 用少量人工标注验证集与大量模型打分做 PPI 或 PPI++ 纠偏 | 人工标注子样本与未标注样本可交换，即审核样本随机抽取；预测值可存在系统偏差，不要求无偏 |
| `measurement_error_sensitivity` | 给定信度范围输出校正系数、标准误与置信区间网格 | 信度未被识别时只报告敏感性区间，不报告单一真实效应 |

测量误差模块与 `sensitivity.py` 的遗漏变量敏感性分析处理不同问题：前者针对解释变量测量噪声导致的衰减偏误，后者针对遗漏混杂导致的内生性偏误。`validation_debias_*` 属于预测驱动推断下的推断工具，不能替代实验、IV、DID 或 RDD 等因果识别策略；`attenuation_correct`、`regression_calibration`、`multiple_imputation` 与 `measurement_error_iv` 也只在各自误差假设成立时有效。数值对照覆盖 R `mecor` 1.0.0、R `ivreg` 0.6.7 与 `sandwich` HC0、R `psych` 2.6.3 的 ANOVA 口径 ICC、R `mice` 3.19.0 的 `pool.scalar` 以及 StatsPAI 1.43.1 的 `ppi_mean` 与 `ppi_ols`，43 项对照全部通过；系数、Rubin 方差分量与 PPI 权重在 `1e-12` 量级一致，`mecor` 标准误最大差异约 `1.7e-5`，来自 `mecor` 数值差分雅可比矩阵与本模块解析 delta 法的差异。模拟数据真值 β=1.8 的 60 次重复中，未校正 OLS 平均偏误为 -0.532 且 95% 区间覆盖率为 0，回归校准、多重插补与测量误差 IV 的平均偏误分别为 0.015、0.025 与 -0.007，覆盖率分别为 1.00、1.00 与 0.97。参考值、计时与完整对照表见 `parity/measurement_error_reference.json`、`parity/measurement_error_statspai_reference.json` 与 `parity/measurement_error_report.json`，复现脚本为 `parity/measurement_error_reference.R`、`parity/measurement_error_benchmark.R`、`parity/measurement_error_statspai_reference.py` 与 `parity/verify_measurement_error.py`。

#### 7.19.1 embedding 与大语言模型打分的接入方式

pytbci 不捆绑 embedding 编码器或大语言模型评分器，外部生成的连续分数、embedding 向量与人工验证标签都可以直接接入原生估计流程，运行时无需额外依赖：

- **大语言模型打分或词典情感分数**：将每篇文档的连续分数整理为与文档顺序一致的一维数组 `score`，作为处理变量、结局变量、协变量或工具变量传入 `OLS`、`IV2SLS`、`aipw`、`DoubleMLPLR`、`subgroup_effects` 等接口。若分数存在模型偏差且有一批随机抽取的人工标注文档，使用 `validation_debias_mean` 或 `validation_debias_ols` 做 PPI/PPI++ 纠偏；若有重复打分，使用 `reliability_ratio`、`attenuation_correct`、`regression_calibration`、`multiple_imputation` 或 `measurement_error_iv` 校正测量误差。
- **embedding 向量**：形状为 `n_docs × d` 的二维数组可直接作为协变量矩阵传入 `OLS`、`IV2SLS`、`DoubleMLPLR`、`interaction_test`、`subgroup_effects` 与 `blp` 等接口，用于预测 CATE、调整混杂或构造设计矩阵。若先把 embedding 聚成主题或簇，可将非负且行归一化的文档-主题矩阵、主题-词分布与词表传给 `tbci.causal.adapters.ExternalTopicModel.from_matrices`，再进入 `tbci.causal` 的五类因果角色模块。
- **行顺序与数据泄漏**：外部分数与 embedding 的行顺序必须与语料、主题比例和结局变量逐行一致；语料经过频率过滤时，用 `corpus.kept_indices` 选择对应行。由结局监督训练出的打分器或 embedding 模型在因果评估中应按文档或时间折做样本外生成，或交给 `DoubleMLPLR` 的交叉拟合学习器处理，不能在评估样本内先拟合后打分。
- **外部拟合结果**：来自 statsmodels、linearmodels 或 StatsPAI 的回归结果可用 `as_arrays`、`from_statsmodels_result`、`from_linearmodels_result`、`from_statspai_result` 与 `to_external_result` 转成统一格式；自定义估计器可用 `tbci.empirical.adapters.register_causal_estimator` 注册后通过 `fit_causal_estimator` 调用。

## 8. 示例与模板数据集

`examples/data/zh_template.csv` 与 `examples/data/en_template.csv` 各含 480 行，每行对应一篇文本，80 个单元乘 6 个时期构成平衡面板。字段覆盖 53 个主题模型与全部因果学习模型的调试输入。字段含义、来源与真实性限制见 `examples/README.md`。

| 文件 | 来源与预处理 | 结构 |
| --- | --- | --- |
| `zh_template.csv` | 26 个中文政策文档拆分的真实段落，采用 jieba 分词并加入领域词典 | 480 行，32 列 |
| `en_template.csv` | 英文政治博客语料，采用 nltk 分词与停用词处理 | 480 行，33 列，含 `source_blog` |

文本列、来源列与语言元数据取自真实语料；`unit_id`、`time`、`first_treat`、`did_treat`、`event_time`、`treatment`、`instrument`、`running`、`rd_treat`、`y_continuous`、`y_binary`、`y_rd`、`y_panel`、`y_scm`、`text_score` 等因果与面板列围绕真实文本生成，用于全流程调试，不代表真实观测因果效应。`event_time` 保存首次处理时期，永不受处理行为空；`y_panel` 包含单位固定效应、时期固定效应、队列异质动态效应与共同处理项；`y_scm` 仅使 `unit_id=0` 在第 3 期后受到处理。

在仓库根目录执行检查程序：

```powershell
python examples/check_topic_models.py --lang zh --json-out examples/output/zh_topic_models.json
python examples/check_causal_layer.py --lang zh
python examples/check_empirical_suite.py --lang zh
python examples/check_external_topic.py --lang zh
python examples/check_topic_visuals.py --lang zh
python examples/check_causal_visuals.py --lang zh
python examples/check_dashboard.py --lang zh
python examples/check_exports.py --lang zh
python examples/check_style_options.py --lang zh
```

各检查程序相互独立，共享 `examples/_demo_data.py`、`_demo_causal.py`、`_demo_viz.py` 与 `_demo_io.py` 中的数据加载、模型拟合、可视化与结果归档函数。默认参数下中文与英文均通过主题模型 13/13、五类因果角色 9/9、计量与因果估计 36/36、外部 NMF 主题模型转换、主题与模型可视化 39/39、计量因果可视化 7/7、导出 14/14、Dashboard 3/3 与样式选项 6/6。`check_*` 程序统一支持 `--lang zh|en`、`--topic-rows`、`--max-vocab`、`--quick` 与 `--palette dawn|autumn|ggstyle|ocean|colorblind`；可视化和导出程序分别支持 `--viz-dir` 与 `--export-dir`。`--lang` 同时控制图件文字语言，单次输出仅使用一种语言。默认可视化需要 `viz` 依赖组中的 matplotlib 与 plotly。

## 9. 等价性验证与适用范围

- OLS、WLS、HC0 至 HC3、单向与双向聚类与 statsmodels、linearmodels 对照。
- IV2SLS、诊断、面板固定效应与 TWFE 双向去均值与 linearmodels 对照；IV 的 `pinv` 与 `qr` 参数一致，`qr` 与 `pinv` 以及 linearmodels 对照通过；`PanelOLS` 的 Driscoll-Kraay 与实体自相关协方差在 `bartlett`、`parzen`、`qs` 核和默认或显式带宽下与 linearmodels 逐元素一致；DiD 与直接面板虚拟变量回归及手算 Wald 二次型一致。
- 断点回归的数值核心来自 StatsPAI 1.43.1 的 CCT 带宽、偏差校正与最近邻方差模块，仅替换异常类与 SciPy 正态密度、三角求解调用；固定数据下默认带宽、偏差校正估计、稳健标准误与 StatsPAI 的对照误差小于 1e-10。
- 倾向得分、IPW、AIPW、标准化差异与最近邻匹配与 StatsPAI 对照；`aipw` 的 `linear`、`logit`、`probit`、`poisson` 结局模型在非交叉拟合下与 StatsPAI 的估计值和标准误差异小于 1e-7；默认路径不调用外部库，所有公共接口在 Python 3.8 至 3.12 使用同一算法分支。
- 学习器与 scikit-learn 对照：线性与岭回归差异约 1e-14，逻辑回归在统一 Newton 型求解下预测差异约 4e-7；测试期对照不使 scikit-learn 成为运行时依赖。
- 交错 DiD、合成控制与因果发现与 StatsPAI 1.43.1 对照：CS 三种控制组与基期组合、SA、Goodman-Bacon、SCM 六种配置与 PC 三组结构全部通过，`parity/empirical_parity_report.json` 当前记录 96 passed、0 failed、0 skipped；在 Python 3.12 安装 DoubleML 0.11.5 与 EconML 0.17.1 后，`dml` 组 PLR、IRM、PLIV、IIVM 与 `meta` 组 T、S、X、DR 全部通过对照。
- 因果森林用手算闭式解验证根节点矩解与线性矩加权最小二乘解，用手算候选阈值梯度得分验证根节点分裂特征与阈值，并通过固定种子复现、效应恢复、拒绝条件与功能注册表测试。
- 敏感性分析与 R `sensemakr 0.1.6` 以及 DoubleML-Python `0.11.5` 对照：`darfur` 数据的 `sensitivity_stats`、`rv_q`、`rv_qa`、基准协变量边界与调整后估计逐值一致；DML PLR 与 IRM 的 `ATE`、`ATTE` 多重复敏感性边界、标准误、置信区间、`rv` 与 `rva` 均通过，复现脚本为 `parity/run_empirical.py --group sensitivity`。
- 异质性分析与 statsmodels 以及 R `lm`、`anova`、`sandwich`、`lmtest` 对照：交互检验、分组处理效应、GATES、BLP 与 CATE 分位数汇总全部通过，`parity/run_empirical.py --group heterogeneity` 记录 6 项通过；GATES 与 BLP 的 AIPW 路径整体 ATE 与 `aipw` 估计一致。
- 安慰剂与随机化推断与 R `combn` 精确置换、`lm`、`sandwich::vcovHC` 与 `lmtest::coeftest` 对照：精确置换分布、双侧与单侧 p 值、负对照 HC1 系数与推断全部通过，`parity/run_empirical.py --group placebo` 记录 5 项通过。
- 工具变量诊断与 R `ivmodel 1.9.1`、`ivreg 0.6-5` 以及 StatsPAI 1.43.1 对照：Anderson-Rubin F 统计量与 p 值、解析置信集、第一阶段 F、Sargan 检验以及 HC1 有效 F 全部通过，`parity/run_empirical.py --group iv_diagnostics` 记录 5 项通过；组合诊断对象与分量函数、2SLS 系数一致。
- 设计诊断与 PSM 衔接与 R `lm`、`binom.test`、`rdrobust` 对照：DiD 预趋势联合检验、线性预趋势斜率与调整后均值、逐期删除敏感性、RD 密度对称二项检验、RD 固定带宽主估计与缩放带宽、伪断点、协变量平衡检验，以及匹配样本导出后的加权均值与 ATT 全部通过，`parity/run_empirical.py --group design_diagnostics` 记录 11 项通过。
- 实验随机化与 StatsPAI 1.43.1、R `t.test` 与R `combn` 对照：简单、完全含余数、分层、区组、整群与分层整群六类分配的逐单位结果全部一致，Welch与等方差平衡诊断的均值、归一化差异、t检验与omnibus F一致，均值差Welch推断与精确置换p值一致，`parity/run_empirical.py --group experiment` 记录 11 项通过。
- 现代 DID 与 StatsPAI 1.43.1 及 R `DRDID` 对照：BJS 插补的普通与协变量版本、Wooldridge cohort×period 饱和 TWFE、Stacked 事件研究与合并设定、DID_M bootstrap 与面板 DRDID 的 `imp` 与 `trad` 路径点估计和标准误全部通过，最大绝对误差约 `1e-13`；参考值保存在 `parity/modern_did_reference.json`，校验脚本为 `parity/verify_modern_did_sem.py`，单元测试为 `tests/test_empirical_did_modern.py`。
- 结构方程模型与 R `lavaan` 1.0.0 及 R `plspm` 对照：CB-SEM 标准与稳健估计的载荷、路径、协方差、定义效应、R² 与拟合指标，以及 PLS-SEM 的载荷、路径、R²、AVE、DG.rho、Cronbach α、共同度、冗余度与 GoF 全部通过，CB-SEM 最大差异约 `3e-7`，PLS-SEM 在 `1e-6` 量级一致；生成脚本为 `parity/sem_reference.R`，参考值为 `parity/sem_reference.json`，单元测试为 `tests/test_empirical_sem.py`。
- 文本测量误差模块与 R `mecor` 1.0.0、R `ivreg` 0.6.7 与 `sandwich`、R `psych` 2.6.3、R `mice` 3.19.0 以及 StatsPAI 1.43.1 对照：回归校准内部与外部验证路径、经典衰减校正、测量误差IV、重复测量信度、Rubin 合并与 PPI/PPI++ 共 43 项全部通过，系数、Rubin 合并与 PPI 差异在 `1e-12` 量级，`mecor` 标准误差异不超过 `2e-5`；模拟真值恢复与区间覆盖率验证显示未校正 OLS 覆盖率 0，回归校准与多重插补覆盖率 1.00，测量误差 IV 覆盖率 0.97；速度对照显示本模块在信度、回归校准、测量误差IV 与 PPI 上均快于对应外部实现，`pool_rubin` 与 `mice::pool.scalar` 同量级；参考值、计时与完整结果见 `parity/measurement_error_reference.json`、`parity/measurement_error_statspai_reference.json` 与 `parity/measurement_error_report.json`，单元测试为 `tests/test_empirical_measurement_error.py`。
- Rust 因果发现内核 `fisher_z_batch` 与 `pc_skeleton` 与 Python 后端逐值对照：批量 Fisher-z p 值、PC-stable 骨架、CPDAG、分离集、背景约束与冲突记录全部一致，`n=1500,d=10` 的骨架搜索约 2.3 倍加速；`pc_algorithm` 的 `backend` 自动选择扩展并记录实际后端，单元测试为 `tests/test_empirical_discovery.py`。
- `parity/run_empirical.py` 为可重复对照程序，覆盖学习器、IV、面板协方差、AIPW、DoubleML、EconML、交错 DiD、合成控制、因果发现、敏感性、异质性、安慰剂、工具变量诊断、设计诊断与实验随机化十五组；默认从命令行参数或环境变量 `PYTBCI_DOUBLEML_PATH`、`PYTBCI_ECONML_PATH`、`PYTBCI_STATSPAI_PATH` 与 `PYTBCI_PARITY_DEPS` 查找上游源码与测试期依赖，缺少上游包时记录 `skip` 而非失败，`--json` 输出机器可读报告，任一对照失败时退出码为 1。
- 固定数据上的性能对照覆盖 `tbci.empirical`、可用上游库与手写 NumPy 参考实现；进度开关、串并行调度、BLAS 线程数、内存上限与分片载入的本地基准记录显示，进度回调不改变数值结果，一致性评分单次耗时远低于模型拟合，选 K 与交叉验证可通过并行拟合获得约 2.6 倍加速，分片载入与一次性载入在词表、文档与索引上完全一致。基准脚本与结果文件属于本地开发资源，不随公开仓库分发；单机单版本计时结果不外推为跨版本性能结论。
- `tbci.empirical` 当前覆盖 P0、P1、P2、P2.5 与 P3 主体功能。多类别处理、连续处理元学习器、多维结局与因果发现中的 GES 与 LiNGAM 尚未实现，仍返回 `UnsupportedOperation`；因果森林为纯 NumPy 独立实现，尚未加入与 EconML GRF 的逐值对照。
- 面板与 DiD 假设无时变混杂，并按文档中的固定效应与聚类设定解释；匹配与 IPW 依赖条件可忽略性、重叠性与正确设定的倾向得分模型；断点回归要求运行变量在阈值附近无操纵、局部多项式阶数与带宽内支撑点足够，离散运行变量与 mass point 情形仅提供诊断与常规方差，不提供离散运行变量专用诚实区间。
- DML 要求条件可忽略性、重叠性、学习器一致性与交叉拟合样本划分；PLIV 与 IIVM 还需工具变量外生性、相关性，IIVM 的 LATE 解释还需排他性与单调性。元学习器的 CATE 解释依赖无混杂、正倾向得分与学习器设定；当处理效应异质或重叠不足时，DRLearner 的最终回归仍是设定依赖的投影，不应外推至共同支撑之外。
- `THIRD_PARTY_NOTICES.md` 随源码仓库、sdist 与 wheel 分发，供许可证审查与再分发时保留。

## 10. 结果导出

`tbci.export` 不随 `import tbci` 自动加载，需显式导入；核心导出仅使用标准库 `csv`、`json` 与 `numpy`，不依赖 pandas 或 matplotlib。

```python
import tbci
import tbci.export as export

model = tbci.LDA(num_topics=2, seed=13).fit(docs)
files = export.export_model(model, "output/lda", topn=20, doc_meta={"doc_id": ids})
```

- `export_model` 输出 `topic_word.csv` 长表、`doc_topic.csv` 文档-主题分布表、`top_words.csv`、`topic_summary.csv`、全精度 `arrays.npz` 与 `manifest.json`。
- 模型专属表按实际拟合状态输出：GDMR 连续元数据响应、CTM 主题相关、STM 与 STS 流行率系数与情感结果、KeyATM 关键词率与时间片段表、SAGE 内容系数、DTM 时间切片词项分布与漂移表、DETM 时变词项分布、TopicsOverTime 时间参数、SupervisedLDA 系数与常数、Scholar 协变量与内容效应。未拟合时间信息的 KeyATM 不访问时间属性，避免因不支持的输出中断整体导出。
- `export_topic_word`、`export_doc_topic`、`export_top_words`、`export_topic_summary` 与 `export_panel` 可单独调用；`export_panel` 将任意面板的 `to_frame` 数据表输出为 CSV 或 JSON。

## 11. 可视化

`tbci.viz` 不随 `import tbci` 自动加载，需显式导入：

```python
import tbci
import tbci.viz as viz

docs = [["cat", "dog"], ["star", "moon"], ["cat", "pet"], ["planet", "star"]]
m = tbci.LDA(num_topics=2, seed=13).fit(docs)
frame = viz.topic_health(m).to_frame()
print(frame[["topic", "flag"]])
```

可选依赖未安装时，`tbci.viz` 的数值表接口仍可使用，绘图接口会提示安装 `viz` 依赖组。当前面板包括主题词项条形图、主题词云、词项概率直方图、主题气泡图、主题文档数量直方图、主题相似度、主题健康度、主题相关、分组流行率热力图、时间演化、文档地图、文档检查器、内容协变量视图、动态模型词项演化、跨语言词项比较、层级主题矩阵、TopicsOverTime 时间密度、模型专属效应热图、主题系数条形图、情绪措辞差异、GDMR 连续响应、KeyATM 动态流行率、一致性前沿、K 寻优曲线、交叉验证图、效应森林图、置换检验图、七类计量因果图与 `Dashboard` 组合图版。通用主题分布面板通过统一适配层覆盖全部 53 个内置模型与外部主题模型，并按模型能力区分概率词项、c-TF-IDF 权重、软主题比例与硬聚类分配。

![主题词云](docs/images/word_cloud.png)

图 5　中文模板数据上的主题词云示例。词云适合快速浏览主题词项，精确比较仍以 `top_words.csv`、词项概率条形图与词项概率分布图为准。

### 11.1 五套配色与统一样式

`tbci.viz` 将颜色、字体、网格、标题层级与留白集中于 `tbci.viz.theme`，所有 matplotlib 面板、Plotly 交互图与 Dashboard 静态及 HTML 输出共用同一套设计参数，无需在每个面板中重复设置颜色。

| 名称 | 中文名 | 原始色值 |
| --- | --- | --- |
| `dawn` | 晨海朝曦 | `#05357d` `#166cae` `#3eaad0` `#9ccee7` `#f4f9ff` `#f6d353` `#ffaa2c` `#f78b15` |
| `autumn` | 秋润流金 | `#05357d` `#166cae` `#3eaad0` `#9ccee7` `#6fbdb9` `#346c9a` |
| `ggstyle` | 秋日编辑器 | `#c72d47` `#ee8a49` `#d7ebce` `#f8efb5` `#6fbdb9` `#346c9a` |
| `ocean` | 海洋清 | `#bfdfd2` `#53999d` `#f6b3a0` `#f1837b` `#eb687b` `#f2a7b7` |
| `colorblind` | 色觉友好 | `#0072b2` `#d55e00` `#009e73` `#e69f00` `#56b4e9` `#cc79a7` `#f0e442` `#000000` |

```python
import tbci.viz as viz

print(viz.available_palettes())   # ['dawn', 'autumn', 'ggstyle', 'ocean', 'colorblind']
print(viz.get_palette())          # 'dawn'
viz.set_palette("colorblind")     # 后续绘图立即切换
viz.term_barchart(model, topic=0).to_png("topic0.png")
```

默认配色为 `dawn`。`set_palette` 是运行时全局设置，已构造的 `Panel` 在下一次绘制时读取新配色；需要隔离配色时，应在绘制前显式设置。每套配色同时定义连续色带、发散色带、主题分类色顺序与语义类别色；分类色顺序将高饱和色置于前部、近白色置于末尾，避免 2 至 3 个主题时某一主题落在白色背景上而难以辨认。`colorblind` 采用 Okabe-Ito 分类色、单调节顺序蓝与蓝红发散色带，适合色觉差异读者和灰度打印复核。主题数超过分类色数时，配色模块在 CIELAB 空间按感知距离贪心扩展颜色，16 主题下五套配色均保持颜色唯一且两两色差明显。

全部面板、`tbci.viz` 包装函数与 `Dashboard` 统一接受 `font`、`title`、`subtitle` 与 `caption` 四个样式参数。未传入时使用系统默认字体链与面板内置的中英文标题、副标题和图注；传入字符串可覆盖对应内容。`title=None` 同时隐藏标题、默认副标题与默认图注，并移除主标题、副标题和图注预留空间；`subtitle=None` 仅隐藏副标题并收紧标题下方间距；`caption=None` 隐藏图注且不保留底部图注空间。标题隐藏时，显式传入的自定义 `caption` 仍会显示。Plotly 面板同步收紧隐藏标题后的顶部边距，`Dashboard.to_html` 在隐藏标题、副标题或图注时移除对应页眉、页脚与空白。

```python
panel = viz.term_barchart(
    model, topic=0, font="SimSun",
    title="自定义标题", subtitle="自定义副标题", caption="自定义图注",
)
compact = viz.term_barchart(model, topic=0, title=None, subtitle=None, caption=None)
```

视觉规范采用学术图版风格：白色背景、细轴线、浅色网格、紧凑字号与高信息密度；标题与副标题居中加粗并保持固定间距，面板标题最低 14.5 磅，图级标题最低 16 磅，色条标签外置。图例根据绘制后的曲线采样点、散点、条块与图内注释占用自动选择最空区域，文档细读视图按绘图引擎实测字宽排布词项与近邻卡片，词云整体缩放填满画布且词项之间保留间隔，词项概率直方图为中位数标注预留顶部空间。默认保存分辨率为 300 dpi，`to_png` 与 `to_pdf` 默认均为 300 dpi。健康度图对低质量与近重复主题柱增加斜线和点状填充，文档地图为不同主题分配不同点形，使灰度打印和色觉差异读者仍能区分类别。

`tbci.viz` 提供出版级导出与版面审计接口，作为独立模块在绘制时按需加载，不增加 `tbci` 基础导入依赖。

| 接口 | 说明 |
| --- | --- |
| `available_journals()`、`journal_spec(name)` | 返回内置期刊预设与单双栏宽度、字号下限、推荐矢量格式和分辨率 |
| `audit_figure(fig, journal=None)` | 检查缺字、字号低于下限、非刻度文字裁切、刻度重叠、三维坐标轴、双轴与连续色图缺色条 |
| `audit_verdict(issues)` | 汇总审计等级为 `PASS`、`WARN` 或 `FAIL` |
| `export_figure(target, basename, ...)` | 按目标尺寸导出 `pdf`、`svg`、`eps`、`png`、`tif`，可生成灰度预览，默认严格模式在审计 `FAIL` 时抛错 |
| `Panel.export(basename, ...)`、`Panel.audit(...)` | 面板对象上的同功能便捷方法 |
| `Panel.to_svg(path)`、`Panel.to_eps(path)` | 直接输出矢量图；`to_png` 按扩展名推断 PNG、PDF、SVG、EPS 与 TIFF 格式 |

```python
import tbci.viz as viz

print(viz.available_journals())   # ['general', 'nature', 'science', 'ieee', 'elsevier', 'pnas', 'chinese']
result = viz.export_figure(
    viz.term_barchart(model, topic=0),
    "output/topic0",
    formats=["pdf", "svg", "png"],
    journal="nature",
    column="single",
    grayscale_preview=True,
)
print(result.verdict, result.paths)
```

矢量输出嵌入字体，PDF 与 PS 使用 `fonttype=42`，SVG 保留可编辑文字并在保存前后自动兼容数值字重。显式指定 `size_inches` 或期刊栏宽时关闭紧边界裁切，使成品尺寸与设定版面一致；未指定尺寸时保留紧边界裁切以容纳外部图注。`export_figure` 拒绝有损的 JPEG 输入并给出提示，推荐以 `pdf`、`svg`、`eps` 提交排版，以 `png` 或 `tif` 预览与存档。

### 11.2 单语输出与语言切换

`tbci.viz` 的所有可见文字由 `tbci.viz.theme` 的语言模块统一生成，支持纯中文与纯英文两种输出，不在同一张图或同一份 HTML 中混排语言。每次绘制前调用 `set_language` 切换，图件标题、坐标轴、图例、色条、Plotly 悬停提示、Dashboard 目录与页脚同步更新。

```python
import tbci.viz as viz

print(viz.available_languages())  # ['en', 'zh']
viz.set_language("zh")            # 接受 zh、zh-cn、chinese、中文等写法
viz.term_barchart(model, topic=0).to_png("topic0_zh.png")
viz.set_language("en")            # 默认语言为英文
viz.term_barchart(model, topic=0).to_png("topic0_en.png")
```

非法语言名将抛出 `ValueError`。语言状态为运行时全局设置，示例程序通过 `--lang` 在启动时设置，同一次运行不会生成混排输出。`palette_label` 按当前语言返回配色名称，中文为晨海朝曦、秋润流金、秋日编辑器、海洋清、色觉友好，英文为 Morning Sea、Autumn Gold、Autumn Editor、Ocean Clear、Colour-blind Safe。

### 11.3 学术图版 Dashboard

`Dashboard.to_html` 输出单文件学术论文式图版，由轻量运行信息、紧凑目录、12 列图网格、图编号与短图注组成，移除首屏大标题、营销文案、KPI 卡片、配色展示面板与圆角卡片阴影。首行为双栏交互式主题浏览，包含按层次聚类排序的主题相似度矩阵与可切换主题的主题词项条形图；其余面板按效应、前沿、健康度、相似度、相关、时间、分组、内容、文档地图、检查器顺序自动排布，缺失面板在文末折叠列出原因。点击任意静态图可打开原图放大预览，打印时隐藏目录与预览层。`Dashboard.to_png` 沿用同一套主题与标题层级，`to_frame` 返回与图面板一致的数据表。

### 11.4 计量因果可视化

`tbci.viz` 为 `tbci.empirical` 的全部结果提供论文常用图，均继承统一 `Panel` 接口，支持 `to_frame`、`to_png`、`to_pdf`、`to_svg`、`to_eps`、`audit` 与双语图注，绘图依赖保持懒加载：

| 面板 | 便捷函数 | 输入 | 读图要点 |
| --- | --- | --- | --- |
| `CoefPlot` | `coef_plot` | 回归结果与置信水平 | 系数点估计与置信区间森林图，默认剔除截距，按绝对值排序 |
| `EventStudyPlot` | `event_study_plot` | 动态 DiD 事件研究结果 | 补齐参考期零点，区分事前与事后系数，标注事前趋势检验 p 值 |
| `RDPlot` | `rd_plot` | 断点回归结果 | 分箱均值、左右局部多项式、断点线与处理效应区间 |
| `PropensityOverlapPlot` | `propensity_overlap_plot` | 倾向得分与处理组标记 | 两组密度分布、共同支撑区间与支撑内样本比例 |
| `BalancePlot` | `balance_plot` | 匹配前后平衡性表 | 各协变量标准化均值差点图与 ±0.1 阈值线 |
| `CATEPlot` | `cate_plot` | CATE 模型与协变量或 CATE 数组 | 左图 CATE 分布，右图按协变量分箱的组间均值与标准误 |
| `SyntheticControlPlot` | `synthetic_control_plot` | 合成控制结果 | 处理单位与合成单位轨迹、差距序列、处理后阴影与 ATT 标注 |
| `ModernDIDPlot` | `modern_did_plot` | 现代 DiD 估计结果 | 事件研究路径或队列森林图，DID_M 输出自助抽样分布与 ATT 标注 |
| `SEMPathPlot` | `sem_path_plot` | CB-SEM 或 PLS-SEM 结果 | 结构路径、测量载荷与残差协方差路径图，支持标准化系数 |
| `SEMSummaryPlot` | `sem_summary_plot` | CB-SEM 或 PLS-SEM 结果 | 拟合指标、信效度指标与 R² 双栏摘要 |
| `CausalGraphPlot` | `causal_graph_plot` | PC 结果、causallearn 图对象、邻接矩阵或字典 | 定向边、无向边、双向边与圆端点边的变量图 |
| `ReliabilityPlot` | `reliability_plot` | 信度结果或测量误差结果 | 单次与重复均值信度条形图，标注阈值与方差构成 |
| `AttenuationPlot` | `attenuation_plot` | 衰减校正结果 | 未校正与校正后系数及区间的成对森林图 |
| `ValidationDebiasingPlot` | `validation_debiasing_plot` | 验证集纠偏结果 | 仅标注样本与验证集纠偏估计对照，标注 lambda 与样本量 |
| `MeasurementErrorSensitivityPlot` | `measurement_error_sensitivity_plot` | 信度敏感性结果 | 校正估计与区间随假设信度的变化曲线 |
| `RubinDiagnosticsPlot` | `rubin_diagnostics_plot` | Rubin 合并结果 | 组内组间方差构成与缺失信息比例 |
| `HeterogeneityPlot` | `heterogeneity_plot` | 分组、GATES、交互、BLP 或 CATE 摘要结果 | 森林图或分布摘要，按类型标注同质性、联合交互或总体效应 |
| `EstimatePlot` | `estimate_plot` | 实验效应或负向对照结果 | 单效应估计、区间与处理组对照组样本量 |
| `RandomizationInferencePlot` | `randomization_inference_plot` | 随机化检验或安慰剂结果 | 置换或安慰剂零分布与观测统计量位置 |
| `RandomizationBalancePlot` | `randomization_balance_plot` | 随机化平衡结果 | 各协变量标准化差异条形图与 ±0.1 阈值线 |
| `IVDiagnosticsPlot` | `iv_diagnostics_plot` | IV 诊断结果 | 点估计、AR 与稳健 AR 置信集以及一阶段 F 与有效 F 对照阈值 |
| `SensitivityPlot` | `sensitivity_plot` | 遗漏变量敏感性或 DML 敏感性结果 | 基准与偏误调整后估计区间，标注稳健性值 |
| `SensitivityContourPlot` | `sensitivity_contour_plot` | 敏感性等高线网格 | 偏 R² 平面上的调整后估计热力图与方向反转等值线 |
| `DesignDiagnosticsPlot` | `design_diagnostics_plot` | DID 事前趋势、RD 密度或 RD 诊断结果 | 事前趋势敏感性、断点两侧样本量或协变量与安慰剂断点森林图 |

示例程序在真实模板数据上拟合 OLS、事件研究、断点回归、倾向得分匹配、最近邻匹配、DRLearner 与合成控制，对应输出 `zh_coef_plot.png`、`zh_event_study.png`、`zh_rd_plot.png`、`zh_propensity_overlap.png`、`zh_balance_plot.png`、`zh_cate_plot.png`、`zh_synthetic_control.png` 及对应英文版本。新增面板的输入对象、数据表字段与示例见 `python/tbci/skills/tbci/references/viz-export.md`。外部 embedding 或大语言模型打分的验证诊断通过 `ReliabilityPlot`、`ValidationDebiasingPlot` 与 `MeasurementErrorSensitivityPlot` 统一呈现，不新增平行评分接口。

### 11.5 K 寻优与交叉验证

```python
import numpy as np
import tbci
import tbci.select as select
import tbci.validation as validation
import tbci.viz as viz

docs = [["cat", "dog"], ["star", "moon"], ["cat", "pet"], ["planet", "star"]] * 8
rows = select.search_k(docs, [2, 3], model="lda", held_out=docs[:8],
                       iters=30, coherence_n=6)
fig_k = viz.search_k(rows).to_png("search_k.png")

cv = validation.cross_validate(
    lambda seed_fold: tbci.LDA(2, seed=seed_fold),
    docs, folds=3, seed=13, fit_kwargs={"iters": 30},
    coherence_type="u_mass", topn=6,
)
fig_cv = viz.plot_cv(cv).to_png("crossval.png")
```

- `tbci.select.search_k` 内置 `lda` 与 `stm`，其他模型通过 `fit=(k, seed)` 传入；输出逐 K 的一致性、排他性、残差离散度与可选留出困惑度，`SearchKResult.best_k` 按指标方向选择最优值，并在最大值落在扫描边界时明确警告。
- `quality_frontier(model)` 返回逐主题一致性、排他性与平均流行率，是 `viz.coherence_frontier` 的数值接口。
- `tbci.validation.make_folds` 支持 `kfold`、`grouped` 与 `temporal` 三种划分；分组划分保证同组文档不跨训练集与测试集，时间划分保证训练集最大时间严格小于测试集最小时间，同一时间戳不会被划分至两侧。
- `tbci.validation.cross_validate` 在每折用 `factory(seed_fold)` 构造新模型，主题模型报告留出困惑度、折内一致性与排他性，监督模型报告折外预测的 RMSE、MAE、R²、校准斜率与截距。
- `viz.plot_cv(cv)` 绘制逐折指标与均值带；监督结果绘制折外校准散点与逐折误差分布。

### 11.6 文档地图投影

`viz.DocumentMap` 接受三种坐标来源：

- 直接传入 `(D, 2)` 坐标时原样保留，不旋转也不中心化；
- 传入 `(D, d)` 高维嵌入并使用 `method="pca"`、`method="umap"`、`method="tsne"` 投影，或通过 `projection=callable` 交由外部降维库处理；
- 不传入嵌入时对 `doc_topic` 做 CLR 变换后取前两主成分。

PCA 由 NumPy 实现且不需要额外依赖；UMAP 与 t-SNE 仅在显式选择时按需导入对应库，缺失时给出明确安装提示或改用 `projection=`。`umap-learn` 0.6存在两套内部近邻与距离计算接口，默认会触发布局兼容性警告；本包在检测到 `compatibility_layout` 参数时显式固定为0.5兼容管线，使0.5与0.6得到一致的嵌入行为。UMAP 与 t-SNE 图注标明距离非度量，聚类间距离与簇大小不应作定量解释。

## 12. 保存格式与兼容性

模型与 Corpus 的保存沿用源项目 TOPICA 的六字节魔数与格式版本 1，兼容源项目的模型状态文件。读取旧文件时按魔数与版本验证，版本不匹配将明确报错，不进行静默降级。

## 13. 不确定性适用范围

| 模型或接口 | 可以报告的不确定性 | 不应报告的不确定性 |
| --- | --- | --- |
| `STM`、`STS`、`CTM` | logistic-normal 主题比例后验抽样与基于方法合成的区间 | 词项分布的独立后验区间 |
| `LDA`、`DMR`、`GDMR`、`SAGE`、`KeyATM`、`SupervisedLDA` | Dirichlet 主题比例后验抽样与基于方法合成的区间 | 词项分布、kappa、监督系数的全后验区间 |
| `DTM`、`DETM`、`TopicsOverTime`、`Scholar` | 点估计，或用户提供的 `external_draws` 外部自助抽样 | 模型内部不存在的主题比例后验区间 |
| `tbci.viz` 中的效应图 | 有后验抽样时绘制区间，无后验抽样时仅绘制点估计并说明原因 | 对无后验抽样模型绘制合成置信带 |
| `tbci.causal` | 明确的 `posterior`、`external_bootstrap`、`none` 标记与外部抽样验证 | 不存在的因果效应估计或虚构区间 |

## 14. 文档与许可

- `README.md`：项目总览、安装、模型、因果角色模块、计量子包、导出与可视化。
- `examples/README.md`：示例程序、模板数据集字段说明与运行参数。
- `THIRD_PARTY_NOTICES.md`：第三方代码、算法参考、停用词与示例数据的许可证声明，随源码仓库、sdist 与 wheel 分发。
- `python/tbci/skills/tbci/SKILL.md`：随包 agent skill 主文档，`references/` 下包含模型、因果计量、可视化导出与故障诊断细则。
- `LICENSE`：Apache License 2.0 全文。

本项目采用 Apache License 2.0。再分发或修改后发布时，请保留 `LICENSE` 与 `THIRD_PARTY_NOTICES.md`，并遵循其中列出的第三方许可证条款。

