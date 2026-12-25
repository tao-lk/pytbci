# 示例与模板数据集

本目录提供中英文两套模板数据集、可重复的数据生成脚本与端到端演示脚本，用来验证 `tbci` 全部主题模型、五角色因果适配层与 `tbci.empirical` 因果估计器在同一份真实文本语料上能够完整衔接。

## 文件

| 文件 | 说明 |
| --- | --- |
| `poliblog.csv` | 英文政治博客语料，2000行，列为`rating`、`day`、`blog`、`text`，`text`已经是小写化与词干化词串 |
| `data/zh_template.csv` | 中文模板数据，480行，32列，中文真实政策段落加围绕文本生成的半合成因果字段 |
| `data/en_template.csv` | 英文模板数据，480行，33列，在中文字段基础上增加`source_blog` |
| `build_template_datasets.py` | 重新生成两套模板数据的脚本 |
| `run_template_demo.py` | 在模板数据上运行全部主题模型、因果角色、外置主题模型适配、全部因果估计器与可视化面板的演示脚本 |
| `output/zh_demo_report.json` | 最近一次中文默认演示的机器可读报告 |
| `output/en_demo_report.json` | 最近一次英文默认演示的机器可读报告 |
| `output/figures/` | 最近一次中英文演示生成的主题模型、K寻优、交叉验证、计量因果图件与学术图版HTML |
| `output/exports/` | 最近一次中英文演示导出的13个模型结果目录与面板数据表 |

## 数据来源与真实性边界

中文模板的真实文本来自26个中文政策文档，按段落拆分并保留不少于25字符的段落，共得到820段候选文本。默认生成时随机抽取480段。英文模板的真实文本来自`poliblog.csv`，默认生成时从2000条记录中随机抽取480条。

`text`、`tokens`、`source_corpus`、`source_doc`、`source_group`、`source_time`、`source_blog`、语言标记与文档编号来自真实语料或真实语料元数据。`unit_id`、`time`、`first_treat`、`did_treat`、`event_time`、`treatment`、`instrument`、`weight`、`running`、`rd_treat`、`x1`、`x2`、`x3`、`text_score`、`y_continuous`、`y_binary`、`y_rd`、`y_panel`、`y_scm`、`scm_treated_unit`、`sentiment_seed`由固定随机种子围绕真实文本生成，用于调试全部主题模型与因果学习模型，不能把其中的数值当作真实观测因果效应。

中文预处理使用`Tokenizer(backend="jieba", language="zh", stopwords="zh", domain_dict=ZH_DOMAIN)`，领域词典包含人工智能、教育强国、数字教育、智慧教育、人才培养、产教融合、教育数字化、高等教育、基础教育、职业教育、课程体系、教师队伍。英文预处理使用`nltk.tokenize.word_tokenize`并解析英文停用词。两套数据都保留原文本列，`tokens`列保存分词结果。

## 面板与因果字段

480行对应80个单元乘6个时期，构成平衡面板。

| 字段组 | 字段 | 用途 |
| --- | --- | --- |
| 标识与文本 | `doc_id`、`lang`、`text`、`tokens`、`source_*` | 语料标识、主题模型输入与来源追溯 |
| 面板设计 | `unit_id`、`time`、`cluster`、`stratum`、`group` | 面板、聚类、分层与分组协变量 |
| 交错DiD | `first_treat`、`did_treat`、`event_time` | 首次处理期、处理指示与事件研究队列；`event_time`对永不受处理行为空 |
| 回归与调节变量 | `x1`、`x2`、`x3`、`text_score`、`group` | 协变量、主题流行率、内容分组与异质效应 |
| 处理与工具变量 | `treatment`、`instrument` | 二值处理、工具变量与DML、IV、元学习器输入 |
| 断点回归 | `running`、`rd_treat`、`y_rd` | 运行变量、阈值处理与结果；`running=0`处结局有跳跃 |
| 连续结局 | `y_continuous`、`y_panel` | OLS、DML、元学习器、面板固定效应与DiD输入 |
| 二值结局 | `y_binary` | 逻辑结局、Scholar标签、监督主题模型与二值DML |
| 合成控制 | `y_scm`、`scm_treated_unit` | `unit_id=0`在第3期后受到处理，其余单元作为供体 |
| 其他 | `weight`、`sentiment_seed`、`source_blog` | 加权估计、STS情感种子与英文来源博客 |

`first_treat`取值为0、1、2、3、4；0表示永不受处理，其余取值表示首次受处理时期。`did_treat=1[first_treat>0且time>=first_treat]`。`event_time`按`empirical.event_study`的要求保存首次处理期，永不受处理行为空字符串。

## 覆盖范围

主题模型共13个：`LDA`、`CTM`、`STM`、`KeyATM`、`STS`、`DMR`、`GDMR`、`SAGE`、`DTM`、`TopicsOverTime`、`SupervisedLDA`、`Scholar`、`DETM`。演示脚本用真实文本与`text_score`、`treatment`、`group`、`sentiment_seed`、`time`等字段驱动全部模型，并把每个拟合结果交给`causal.extract`检查不确定性标记与矩阵形状。

五角色因果层检查包括`causal.extract`、`topic_exposure`、`topic_outcome`、`topic_mediator`、`blind_topics`、`sentiment_profile`、`wording_contrast`、`stratified_effects`、`time_trajectory`与`cross_fit_folds`。

因果估计器检查覆盖`OLS`、`WLS`、`IV2SLS`、`PanelOLS`、`twfe_did`、`event_study`、`pretrend_test`、`callaway_santanna`的两种控制组、`sun_abraham`、`goodman_bacon`、`synthetic_control`、`rdbwselect`、`rdrobust`、`propensity_score`、`ps_weights`、`ipw`、`nearest_neighbor_match`、`overlap_diagnostics`、`aipw`、`balance_table`、`design_diagnostics`、`vif`、`condition_number`、`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM`、`TLearner`、`SLearner`、`XLearner`、`DRLearner`、`CausalForest`、`LinearMomentForest`、`pc_algorithm`，并通过`tbci.empirical.adapters`注册一个纯Python外置均值差估计器。

外置主题模型检查用确定性NumPy NMF生成一个sklearn风格对象，经`ExternalTopicModel.from_sklearn`包装后交给`causal.extract`，验证未知后端主题模型可以不修改`tbci`源码进入因果层。

## 运行

在仓库根目录执行。源码运行时设置`PYTHONPATH`指向`python`目录，或先安装本地包。

```powershell
$env:PYTHONPATH = "F:\pytbci\python"
python examples\run_template_demo.py --lang zh --topic-rows 96 --json-out examples\output\zh_demo_report.json
python examples\run_template_demo.py --lang en --topic-rows 96 --json-out examples\output\en_demo_report.json
```

快速冒烟使用更少主题文档、更小词表与更少迭代：

```powershell
python examples\run_template_demo.py --lang zh --topic-rows 72 --max-vocab 400 --quick
```

默认把图件写入 `examples/output/figures/`，文件名以 `zh_` 或 `en_` 开头；无需绘图时追加 `--no-viz`，需要单独目录时传 `--viz-dir`，导出根目录用 `--export-dir`，切换配色传 `--palette dawn|autumn|ggstyle|ocean`，切换图件语言传 `--lang zh|en`。语言开关在渲染前调用 `viz.set_language`，一次运行只输出一种语言：中文产物只含中文可见文字，英文产物只含英文可见文字，不在同一张图或同一份 HTML 中混排。

中英文各生成46项可视化检查：主题词条形图、主题相似度、主题健康度、一致性前沿、分组流行率热力图、时间演化、主题相关、CLR-PCA文档地图与交互HTML、文档检查器、置换检验图、学术图版Dashboard交互HTML、带留出困惑度的K寻优曲线与CSV、LDA交叉验证图、SupervisedLDA交叉验证图、STM效应森林图、STM内容协变量视图、STM预测流行率对比图、STM预测流行率连续曲线、TopicsOverTime时间演化，7项计量因果图，以及本轮新增的4个通用分布图、2个动态词演化图、TopicsOverTime时间密度、6个模型效应热图、GDMR响应曲线、SAGE内容变化图、2个STS效应热图、STS情绪措辞图与KeyATM动态流行率图。中文图件自动启用系统已安装的中文字体，默认主题名与标题均按当前语言生成。

导出检查覆盖13个模型共13项模型导出与1项面板表导出：每个模型目录包含 `topic_word.csv`、`doc_topic.csv`、`top_words.csv`、`topic_summary.csv`、`arrays.npz`、`manifest.json` 与可用的模型专属表；面板表导出覆盖主题词条形图、词云、主题气泡图与主题文档数量直方图。

Dashboard HTML 采用学术论文式图版布局，由运行头、目录、图编号与图注、12列图网格与灯箱组成，不包含首屏大标题、营销文案、KPI卡片或配色展示面板。首行是交互式主题浏览，左图为主题的层次聚类相似度矩阵，右图按主题切换显示代表词，所有图面板共享同一份拟合数据口径。

重新生成模板数据需要指定中文真实语料目录；英文默认读取本目录`poliblog.csv`：

```powershell
python examples\build_template_datasets.py --zh-source "path\to\zh_policy_txt" --rows 480 --out-dir examples\data
```

中文生成依赖`jieba`，英文生成依赖`nltk`及其英文停用词资源。模板CSV已提交到仓库，直接运行演示不要求重新生成，也不要求安装jieba或nltk。

## 当前验收结果

Python 3.12环境使用默认参数`--topic-rows 96 --max-vocab 500`时，中文与英文报告均为：

| 检查块 | 通过 | 失败 | 中文耗时 | 英文耗时 |
| --- | --- | --- | --- | --- |
| 主题模型 | 13 | 0 | 约33.3秒 | 约19.0秒 |
| 因果层 | 9 | 0 | 小于0.01秒 | 小于0.01秒 |
| 因果估计器 | 36 | 0 | 约0.64秒 | 约0.67秒 |
| 外置主题模型 | 1 | 0 | 小于0.01秒 | 小于0.01秒 |
| 可视化 | 46 | 0 | 约10.1秒 | 约11.0秒 |
| 导出 | 14 | 0 | 约0.5秒 | 约0.4秒 |

中文默认演示总耗时约46.1秒，英文约32.4秒。总耗时主要由`STS`的迭代采样贡献，其余主题模型通常在0.2秒内完成。每次运行的耗时、主题词、因果层结果摘要、失败堆栈、图件路径与导出清单都写入`--json-out`指定文件，便于回归比较。

## 调试中发现并修复的问题

- 外置主题模型预设方法在`from_external_topic_model`自动分派时未透传`display_name`、`topic_names`、`doc_lengths`、`theta_draws`与`source`，现已统一合并到预设参数。
- gensim风格适配器原先假设`id2word`是词到编号的映射，遇到编号到词的表会得到数字词表，现同时识别两种方向并保持编号顺序。
- 外部标量结果带有数组型`params`时，`to_external_result`与`from_statspai_result`会因为无法直接转字典而报`TypeError`，现统一规范为`param_1`等键名或保留字典参数。
- BERTopic适配器在丢弃离群文档时未同步裁剪`theta_draws`，现按保留掩码同步裁剪并校验形状。
- `causal.blind_topics`原先只识别四个内置无处理模型，外置模型会被断言为使用了处理或结局；现允许外置包装显式声明`treatment_blind=True`，未声明时给出针对性错误提示。
- 模板数据生成初版把`event_time`写成相对期，而`empirical.event_study`要求首次处理期，现已统一修正并重新生成两套CSV。
- `viz.document_map`包装函数曾把`method`传给不接受该参数的`DocumentMap`，现已恢复`method`与`projection`参数，支持高维嵌入PCA、可选UMAP与t-SNE投影以及外部投影回调。
- 中文图件原先使用DejaVu Sans导致主题词显示为方框，`viz.base`现按平台已安装字体优先选择微软雅黑、黑体、苹方或Noto CJK作为回退。
- 交叉验证与K寻优首次接入演示时，`best_k`默认按留出困惑度取最大值并在扫描边界重复告警，演示改为报告`frontier`选择并保留底层告警供调用者使用。
- `DTM`没有矩阵型`topic_word`属性，改为按时间切片堆叠平均得到词分布，同时导出三维时间切片数组与词漂移表。
- `KeyATM`在未拟合时间信息时访问`time_prevalence`与`transition_matrix`会抛出异常，导出改为安全读取并在属性不可用时跳过时间专属表，保留其余结果。
- `STM`的内容分组词分布位于`topic_word_by_group`，`content_variation`现按该三维属性读取，不支持内容协变量的模型给出明确拒绝提示。
- `topic_time_density`、`gdmr_response`与`content_variation`的参数与演示调用对齐，支持选择主题子集与连续元数据维度。