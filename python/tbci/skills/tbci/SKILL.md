---
name: tbci
version: 0.0.4
display_name: 文本因果推断与主题测量
display_name_en: Text-Based Causal Inference and Topic Measurement
description: pytbci 文本因果推断主题测量包的使用手册。做主题建模、13个内置主题模型的选型与拟合、主题词表与文档主题分布读取、结果导出、主题可视化与Dashboard、五角色因果适配层、外置主题模型接入、计量与因果识别估计时先读本文件。用户提到 pytbci、tbci、文本因果推断、主题测量、主题模型结果解读、STM、KeyATM、STS、Scholar、SAGE、DMR、GDMR、DTM、DETM、TopicsOverTime、CTM、SupervisedLDA、主题作为结果/中介/暴露/混杂/机制、因果适配层、DML、断点回归、合成控制或面板DiD时使用。
description_zh: pytbci 文本因果推断主题测量包的使用手册。覆盖13个内置主题模型、预处理与停用词、结果矩阵读取、导出、可视化、Dashboard、五角色因果适配层、外置主题模型接入与 tbci.empirical 因果估计器。用户提到 pytbci、tbci、主题测量、主题作为因果变量或因果估计时先读本文件。
description_en: Manual for pytbci, a text-based causal inference and topic measurement package with 13 topic models, a five-role causal adapter layer, NumPy empirical estimators, export, and visualization. Read first for pytbci, tbci, topic measurement, topics as outcome/mediator/exposure/confounder/mechanism, DML, RD, synthetic control, or panel DiD.
---

# tbci 使用手册

`tbci` 是 `pytbci` 包的导入名，面向把文本主题作为结果、中介、暴露、混杂或机制的研究工作流。核心数值计算由 `tbci-core` 提供，Python 绑定是单个 `cp38-abi3` 扩展，支持 CPython 3.8 至 3.12；运行期硬依赖只有 NumPy。

三个名字必须分清：

| 名称 | 用途 |
|---|---|
| `pytbci` | pip 安装名、PyPI 检索名、wheel 文件名 |
| `tbci` | 代码里的 import 名 |
| `tbci-core` | Rust 核心 crate 名，不作为 Python 包导入 |

本文件是入口，管选路、口径与最小可跑代码。细节按需读四份参考：

| 文件 | 内容 |
|---|---|
| `references/models.md` | 13 个主题模型的输入、构造函数签名、关键输出与不确定性口径 |
| `references/causal-empirical.md` | 五角色因果适配层、外置主题模型接入与 `tbci.empirical` 估计器 |
| `references/viz-export.md` | 结果导出、`tbci.viz` 面板、主题设置与 Dashboard |
| `references/pitfalls.md` | 已知坑、拒绝边界与排错顺序 |

## 一、先判断需求走哪条路

| 手上有什么 | 要什么 | 走哪条 |
|---|---|---|
| 原始文本 | 主题词、文档主题分布 | 预处理后拟合第 4 节模型，读 `topic_word` 与 `doc_topic` |
| 已拟合的主题模型 | 主题表、导出、论文图 | 读第 5 节与 `references/viz-export.md` |
| 主题模型 + 协变量或时间 | 主题流行率效应、分组建模 | 第 4 节数据结构模型，配合 `causal` 或 `viz` |
| 主题测量结果 | 因果设计矩阵、五角色产物 | 第 6 节 `tbci.causal` |
| 外部主题模型结果 | 接入同一因果层 | `tbci.causal.adapters` |
| 数值变量与面板 | 回归、IV、面板、RD、PS、DML、元学习 | 第 7 节 `tbci.empirical` |
| 结果要保存 | CSV、JSON、NPZ 与面板表 | `tbci.export.export_model` |
| 只要主题结果解读与出图 | 不接因果估计 | 第 5 节与第 8 节，完全独立可用 |
| 要接因果估计但不是内置模型 | 外置模型矩阵或适配器 | 第 6.2 节，不要求内置模型类别 |

三条硬边界，越界就换工具：

- `tbci` 不做深度学习主题模型；BERTopic、Top2Vec、NMF 等结果经适配器或矩阵接入后做后续分析，不训练这些模型。
- `tbci.viz` 与 `tbci.export` 不随 `import tbci` 自动加载；可视化渲染还要求 `viz` extra。
- `tbci.empirical` 对形式合法但当前不支持的请求返回 `UnsupportedOperation`，不抛异常，也绝不伪造数值或置信区间。

## 二、安装与版本核对

```powershell
pip install pytbci
pip install "pytbci[viz]"
pip install "pytbci[formula,data]"
```

| extra | 用途 |
|---|---|
| `viz` | `matplotlib` 与 `plotly`，用于 `tbci.viz` 出图 |
| `formula` | `formulaic`，用于公式接口 |
| `data` | `pandas`，用于 DataFrame 输入输出与示例数据加载 |
| `test` | `pytest` 与 `scipy`，用于测试与 Hungarian 对齐 |

版本核对：

```python
import tbci, sys
print(tbci.__version__, tbci.__file__, sys.executable)
```

源码树运行时把 `python` 目录加入 `PYTHONPATH`，不要把 `python/tbci` 本身加入。安装后可检查 `tbci.__file__` 是否位于 `site-packages`，避免源码树与已安装版本混用。

### 随包 skill 的同步

本 skill 随 wheel 分发，放在 `python/tbci/skills/tbci`，包含本文件与 `references/` 四份细则。`import tbci` 时按 `tbci.__version__` 同步到 `~/.agents/skills/tbci`，已存在同版本时不覆盖。设置环境变量 `TBCI_NO_SKILL=1` 可关闭同步；改了 skill 但未升包版本时，显式刷新：

```python
import tbci
tbci._skill_install.install(tbci.__version__, force=True)
```

写盘失败不会影响建模，也不改变 `tbci.__all__` 的公开面。

## 三、最小工作流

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

常用读取面：

| 属性或方法 | 形状或取值 | 解读 |
|---|---|---|
| `topic_word` | `K × V`，按词项概率或经归一化的词项强度 | 每行一个主题的词分布 |
| `doc_topic` | `D × K`，每行和为 1 | 每篇文档的主题比例 |
| `vocabulary` | 长度 `V` | 列对应的词表 |
| `topic_names` | 长度 `K` | 主题名，缺省为 `topic_0` 等 |
| `doc_names` | 长度 `D` | 文档名 |
| `top_words(n)` | 每主题前 `n` 个词 | 导出与命名主题的起点 |
| `model_family` | `logistic_normal`、`dirichlet`、`none` | 决定是否存在主题比例后验 |
| `theta_draws` | 部分模型的 `S × D × K` | 保留的主题比例后验抽样 |

主题解读纪律：

- 主题是词项共现的统计模式，不自动等于理论构念；命名要同时看主题词、代表文档与领域知识。
- 报告主题时写“文档在主题 k 上概率较高”或“主题 k 的高概率词包括”，不要把排序靠前的词直接写成因果结论。
- 同一语料换 `K` 或换预处理会改变主题边界；`K` 是研究者的粒度决策，不用单一指标自动拍板。
- 先看主题健康度、相似度与代表文档，再决定命名和是否合并主题。

## 四、13 个内置模型怎么选

| 目标 | 首选模型 | 关键输入 | 主题比例不确定性 |
|---|---|---|---|
| 无监督主题探索 | `LDA` | 文档词列表 | `posterior`，Dirichlet |
| 相关主题结构 | `CTM` | 文档词列表 | `posterior`，logistic-normal |
| 协变量影响主题流行率 | `STM` | 文档词列表、`prevalence` | `posterior`，logistic-normal |
| 关键词锚定已知主题 | `KeyATM` | 文档词列表、`keywords` | `posterior`，Dirichlet |
| 主题话语的情感差异 | `STS` | 文档词列表、`sentiment_seed` | `posterior`，logistic-normal |
| 离散分组驱动流行率 | `DMR` | 文档词列表、`features` | `posterior`，Dirichlet |
| 连续元数据光滑响应 | `GDMR` | 文档词列表、`degrees`、`features` | `posterior`，Dirichlet |
| 分组措辞与内容差异 | `SAGE` | 文档词列表、`groups` | `posterior`，主题比例有后验，词分布为变分点估计 |
| 离散时间片主题演化 | `DTM` | 文档词列表、`times` | `none`，无后验 |
| 嵌入增强动态主题 | `DETM` | 文档词列表、`word_embeddings`、`vocabulary` | `none`，无后验 |
| 连续时间主题流行率 | `TopicsOverTime` | 文档词列表、`times` | `none`，无后验 |
| 嵌入正则化主题 | `Scholar` | 文档词列表、`covariates` 或 `content` | `none`，无后验 |
| 文档级监督结局 | `SupervisedLDA` | 文档词列表、`y` | `posterior`，Dirichlet |

选型口诀：

- 要因果效应或协变量系数：`STM`、`DMR`、`GDMR`、`SAGE`、`STS`、`KeyATM` 更合适。
- 主题只作无监督测量：`LDA` 或 `CTM` 足够，不必为了“高级”上复杂模型。
- `DTM`、`DETM`、`TopicsOverTime`、`Scholar` 没有主题比例后验；需要区间时传外部 bootstrap `external_draws`，形状 `S × D × K`，每行非负且和为 1。
- 使用固定 `seed` 并写进方法部分；收敛检查看历史、`converged` 或 `early_stopped` 字段，不把未收敛拟合当结果。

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

优先级固定：保留词命中即保留，再判断停用词，再归一化同义词，最后做阈值过滤。`keep_words` 高于内置停用词与 `custom_stopwords`；`domain_dict` 保护领域词不被切碎，并把它加入保留词。`Tokenizer` 的 `backend` 支持 `regex`、`jieba`、`auto` 与可调用对象；未安装 jieba 时 `auto` 退回正则分词。内置合并停用词由 `tbci.shared.stopwords.stopwords("zh")` 或 `stopwords("en")` 读取，`merged=False` 回到 ISO 原词表。

## 六、五角色因果适配层

`tbci.causal` 把 13 个模型的输出整理为结果、中介、暴露、混杂、机制五类测量与设计产物。它只提供矩阵、抽样、设计表、折编号和分层结果，不拟合外部因果估计器，也不为无后验模型伪造区间。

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

`causal.extract` 的 `uncertainty` 只取三个值：

| 值 | 含义 | 使用限制 |
|---|---|---|
| `posterior` | 模型自带 Dirichlet 或 logistic-normal 后验抽样 | 可用于方法合成与区间展示 |
| `external_bootstrap` | 调用方提供 `external_draws` 或外置模型自带 `theta_draws` | 记录来源，不冒充模型后验 |
| `none` | 无后验可用 | 只作点估计，不画置信带 |

常用入口：

| 目的 | 函数 |
|---|---|
| 抽取主题测量 | `causal.extract` |
| 主题作为结果 | `causal.topic_outcome` |
| 主题作为中介候选 | `causal.topic_mediator` |
| 主题作为暴露 | `causal.topic_exposure` |
| 主题作为混杂控制 | `causal.blind_topics` |
| 构造平衡交叉拟合折 | `causal.cross_fit_folds` |
| 协变量设计矩阵 | `causal.adjusted_design` |
| 情感话语剖面 | `causal.sentiment_profile` |
| 措辞对比 | `causal.wording_contrast` |
| 分层与时间轨迹 | `causal.stratified_effects`、`causal.time_trajectory` |
| 内容轨迹与散度 | `causal.content_trajectory`、`causal.content_divergence` |

### 外置主题模型接入

外置模型不必继承或模仿 `tbci` 内部类型。`ExternalTopicModel` 包装为统一读取面后再交给 `causal.extract`：

```python
from tbci.causal.adapters import ExternalTopicModel, from_external_topic_model

external = ExternalTopicModel.from_sklearn(
    fitted_model, X, vocabulary=vocab, display_name="external_nmf",
)
measurement = causal.extract(external, nsims=25, seed=0)
```

- 工厂入口：`from_matrices`、`from_sklearn`、`from_gensim`、`from_bertopic`、`from_external_topic_model`。
- `doc_topic` 必填并按行归一化；`topic_word` 与 `vocabulary` 成对提供。
- 传入 `theta_draws` 形状 `S × D × K` 时标记为 `external_bootstrap`，未提供时标记为 `none`。
- BERTopic 的 `-1` 离群文档默认丢弃并记录在 `source["dropped_outliers"]`；`skip_outliers=False` 时遇到 `-1` 抛出 `ValueError`。
- 作为混杂控制时必须声明 `treatment_blind=True`，否则 `causal.blind_topics` 拒绝。

## 七、计量与因果识别子包

`tbci.empirical` 独立导入，只依赖标准库与 NumPy，不调用 SciPy、statsmodels、linearmodels、pandas 或 scikit-learn。它不改变根 `tbci.__all__`。

```python
from tbci.empirical import OLS, WLS, IV2SLS, PanelOLS, twfe_did, rdrobust
```

覆盖范围按任务分组：

- 线性与工具变量：`OLS`、`WLS`、`ols`、`wls`、`IV2SLS`、`IVResult`、`FirstStageResults`。
- 面板与 DiD：`PanelOLS`、`twfe_did`、`event_study`、`pretrend_test`。
- 断点回归：`rdbwselect`、`rdrobust`、`BandwidthResult`、`RDResult`。
- 倾向得分与匹配：`fit_logit`、`fit_probit`、`propensity_score`、`ps_weights`、`ipw`、`aipw`、`nearest_neighbor_match`、`standardized_mean_differences`、`overlap_diagnostics`、`balance_table`。
- 诊断与学习器：`vif`、`condition_number`、`design_diagnostics`、`LinearRegression`、`Ridge`、`LogisticRegression`、`clone_estimator`、`resolve_learner`。
- 双重机器学习：`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM`、`DMLEstimate`。
- 元学习器：`TLearner`、`SLearner`、`XLearner`、`DRLearner`。
- 交错 DiD、合成控制、因果发现：`callaway_santanna`、`sun_abraham`、`goodman_bacon`、`synthetic_control`、`pc_algorithm`。
- 因果森林：`CausalForest`、`LinearMomentForest`。
- 外部对接：`as_arrays`、`to_dataframe`、`to_result_dict`、`from_statsmodels_result`、`from_linearmodels_result`、`from_statspai_result`、`to_external_result`、`to_statspai_result`。
- 能力协商：`UnsupportedOperation`、`is_unsupported`；形式合法但当前不支持的请求返回拒绝对象，`bool(result)` 为 `False`，不抛异常。

两条必须遵守的口径：

- 输入错误、维度不匹配、缺失值与非有限值仍抛 `ValueError` 或 `TypeError`；模型能力不支持才返回 `UnsupportedOperation`。调用后先判定 `is_unsupported(result)` 再读数值字段。
- 不要把不同识别假设混在一起解释：面板与 DiD 需要无时变混杂，匹配与 IPW 需要条件可忽略性与重叠性，RD 需要阈值附近无操纵，DML 与元学习器依赖交叉拟合与学习器质量，SCM 依赖供体池与处理前拟合。

完整接口、关键参数与返回字段见 `references/causal-empirical.md`。

## 八、导出与可视化

导出独立模块，不依赖 pandas 或 matplotlib：

```python
import tbci
import tbci.export as export

model = tbci.LDA(num_topics=2, seed=13).fit(docs, iters=200)
files = export.export_model(model, "output/lda", topn=20, doc_meta={"doc_id": [f"d{i}" for i in range(len(docs))]})
print(files)
```

`export_model` 写出 `topic_word.csv` 长表、`doc_topic.csv` 文档主题概率表、`top_words.csv`、`topic_summary.csv`、全精度 `arrays.npz` 与 `manifest.json`；模型有专属结果时按真实拟合状态追加相应表。单独导出用 `export_topic_word`、`export_doc_topic`、`export_top_words`、`export_topic_summary`、`export_panel`。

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

- `tbci.viz` 需显式导入；可选依赖缺失时 `to_frame` 仍可用，渲染会提示安装 `viz` extra。
- 全部面板支持 `font`、`title`、`subtitle`、`caption`；`title=None` 隐藏标题、默认副标题与默认图注，并移除预留空白；`subtitle=None` 只隐藏副标题；`caption=None` 隐藏图注。
- `set_language` 只接受纯中文或纯英文输出，同一图或同一份 HTML 不混排语言。
- 四套配色：`dawn`、`autumn`、`ggstyle`、`ocean`，默认 `dawn`。
- `tbci.viz.Dashboard` 输出单文件学术图版 HTML 或 PNG；`tbci.viz` 还提供计量因果图、K 寻优图、交叉验证图与文档地图。
- 文档主题概率热力图不作为必需视图，优先导出 `doc_topic.csv` 与主题文档数量直方图。

完整面板清单、面板输入与样式参数见 `references/viz-export.md`。

## 九、常见问题速查

- 导入 `tbci` 后未见 `tbci.viz`：这是惰性导入设计，写 `import tbci.viz as viz`。
- `tbci.__version__` 与 `pyproject.toml` 不一致：检查 `tbci.__file__`，可能命中了旧源码树或旧 `.pyd`。
- 模型拟合结果无区间：先看 `model_family` 或 `causal.extract(...).uncertainty`，`none` 时不能画置信带。
- 外置模型 `blind_topics` 被拒绝：在 `ExternalTopicModel` 或 `from_*` 中声明 `treatment_blind=True`。
- `UnsupportedOperation` 不是异常：用 `is_unsupported(result)` 判断，读 `summary()` 或 `to_dict()` 看支持选项与替代路径。
- 可视化中文乱码：传 `font` 指定可用字体，不要改全局 `rcParams`。
- 导出路径不存在：`tbci.export` 自动创建父目录；所有脚本路径使用相对路径。

更完整的错误与排错表见 `references/pitfalls.md`。