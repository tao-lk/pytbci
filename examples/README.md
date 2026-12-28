# 示例与模板数据集

本目录提供中英文两套模板数据集和 9 个独立检查程序，用于验证 `tbci` 的 13 个原生主题模型、五类因果角色模块、`tbci.empirical` 因果估计器、外部主题模型转换、结果导出与全部可视化面板。所有程序共享 `_demo_data.py`、`_demo_causal.py`、`_demo_viz.py` 与 `_demo_io.py` 四个辅助模块，每个程序均可独立运行。

## 文件

| 文件 | 说明 |
| --- | --- |
| `data/zh_template.csv` | 中文模板数据，480 行，32 列，含中文真实政策段落与围绕文本生成的半合成因果字段 |
| `data/en_template.csv` | 英文模板数据，480 行，33 列，在公共字段基础上增加 `source_blog` |
| `_demo_data.py` | 数据加载、主题子集构造、预处理与 13 个主题模型拟合 |
| `_demo_causal.py` | 五类因果角色模块检查、36 项因果估计器检查与外部主题模型检查 |
| `_demo_viz.py` | 主题与模型可视化、计量因果可视化、导出检查与配色语言配置 |
| `_demo_io.py` | 图片保存、报告输出、路径标记与失败汇总 |
| `check_topic_models.py` | 拟合原生主题模型并检查参数矩阵、有限值与 `causal.extract` 不确定性标记 |
| `check_causal_layer.py` | 在所需模型上检查 `causal.extract` 与五类因果角色函数 |
| `check_empirical_suite.py` | 运行全部计量与因果估计器以及外部均值差估计器转换检查 |
| `check_external_topic.py` | 用确定性 NumPy NMF 模拟 sklearn 风格外部主题模型并转换至 `causal.extract` |
| `check_exports.py` | 导出 13 个模型结果目录与面板数据表并检查输出完整性 |
| `check_topic_visuals.py` | 绘制主题模型面板、K 寻优曲线与 CSV、交叉验证图、文档地图与 Dashboard HTML |
| `check_causal_visuals.py` | 为全部计量因果结果类别各生成一张学术图件 |
| `check_dashboard.py` | 单独生成 LDA 的 Dashboard HTML 并检查语言、图片放大预览与版式约束 |
| `check_style_options.py` | 检查自定义字体、标题、副标题、图注、隐藏标题、Plotly 样式与 16 主题配色区分度 |
| `output/figures/` | 中英文全量可视化输出，文件名以 `zh_` 或 `en_` 开头 |
| `output/exports/` | 中英文模型与面板数据导出 |
| `output/style/` | 中英文样式选项检查输出 |
| `output/reports/` | 中英文 9 个检查程序的运行日志与汇总报告 |
| `output/README.md` | 已提交运行结果的说明、检查结论与复现方式 |

`output/` 下的生成结果作为中英文演示运行结果随仓库分发，重新运行检查程序将覆盖对应语言的图件、导出与日志。旧版 `run_template_demo.py`、`build_template_datasets.py` 与两份演示 JSON 报告已移除。

## 数据来源与真实性限制

中文模板的真实文本来自 26 个中文政策文档，按段落拆分并保留不少于 25 字符的段落，共得到 820 段候选文本，默认抽取 480 段。英文模板的真实文本来自英文政治博客语料，默认从 2000 条记录中抽取 480 条；原始语料文件不随公开仓库分发，本地等价性对照时可放置于 `parity/data/poliblog.csv`。

`text`、`tokens`、`source_corpus`、`source_doc`、`source_group`、`source_time`、`source_blog`、语言标记与文档编号来自真实语料或真实语料元数据。`unit_id`、`time`、`first_treat`、`did_treat`、`event_time`、`treatment`、`instrument`、`weight`、`running`、`rd_treat`、`x1`、`x2`、`x3`、`text_score`、`y_continuous`、`y_binary`、`y_rd`、`y_panel`、`y_scm`、`scm_treated_unit` 与 `sentiment_seed` 由固定随机种子围绕真实文本生成，用于调试全部主题模型与因果学习模型，不能将其中数值解释为真实观测因果效应。

中文预处理使用 `Tokenizer(backend="jieba", language="zh", stopwords="zh", domain_dict=ZH_DOMAIN)`，领域词典包含人工智能、教育强国、数字教育、智慧教育、人才培养、产教融合、教育数字化、高等教育、基础教育、职业教育、课程体系与教师队伍。英文预处理使用 `nltk.tokenize.word_tokenize` 并解析英文停用词。两套数据均保留原文本列，`tokens` 列保存分词结果。模板 CSV 已提交至仓库，运行检查不要求重新生成，也不要求安装 `jieba` 或 `nltk`。

## 数据字段

480 行对应 80 个单元乘 6 个时期，构成平衡面板。下表逐字段说明两套模板 CSV 的列含义、取值与生成规则，其中 `source_blog` 仅存在于英文模板。

| 字段 | 适用 | 类型与取值 | 含义与用途 |
| --- | --- | --- | --- |
| `doc_id` | 两套 | 字符串，如 `zh_0000` 与 `en_0000` | 每行文本记录的唯一编号，按行顺序编号 |
| `lang` | 两套 | `zh` 或 `en` | 模板语言标记，决定程序加载的数据文件与分词路径 |
| `text` | 两套 | 字符串 | 真实语料原文，中文为政策文件段落，英文为政治博客帖子 |
| `tokens` | 两套 | 空格分隔的字符串 | 主题模型直接输入的分词结果；中文使用 jieba 加领域词典与中文停用词，英文使用 nltk 分词、转小写、保留长度不少于 3 的字母词并去除英文停用词 |
| `source_corpus` | 两套 | `zh_policy` 或 `poliblog` | 原文所属语料标识 |
| `source_doc` | 两套 | 字符串 | 来源文档标识；中文为源文件名，英文为 `poliblog:记录序号` |
| `source_group` | 两套 | 字符串 | 来源分组；中文按文件名识别为 `中央`、省份名或 `其他`，英文取博客评级字段 `rating` |
| `source_time` | 两套 | 整数 | 来源时间；中文取文件名中四位年份，缺失时取 2025；英文取 `poliblog` 的 `day` 字段 |
| `source_blog` | 仅英文 | 字符串 | 英文帖子所属博客标识，取 `poliblog` 的 `blog` 字段 |
| `unit_id` | 两套 | 整数，0 至 79 | 面板单元编号，每个单元包含 6 期观测 |
| `time` | 两套 | 整数，0 至 5 | 面板时期索引，供时间演化模型、面板固定效应与 DiD 使用 |
| `cluster` | 两套 | 整数，0 至 19 | 聚类编号，等于 `unit_id` 对 20 取模，用于聚类标准误 |
| `stratum` | 两套 | 字符串 | 分层变量，值取自 `source_group`，供分层效应检查使用 |
| `group` | 两套 | `group_0`、`group_1`、`group_2` | 三分组协变量，等于 `unit_id` 对 3 取模，用于 STM、SAGE、Scholar 内容协变量与异质效应 |
| `first_treat` | 两套 | 整数，0 至 4 | 首次处理时期；0 表示永不受处理，单元 0 至 15 取 0，单元 16 至 79 按 16 个单元一组轮转取 1 至 4 |
| `did_treat` | 两套 | 0 或 1 | 时变处理指示变量，`first_treat>0` 且 `time>=first_treat` 时取 1，否则取 0 |
| `event_time` | 两套 | 1 至 4 或空字符串 | 首次处理时期，供 `empirical.event_study` 使用；永不受处理行为空字符串，不是相对事件时间 |
| `x1` | 两套 | 连续值，近似标准正态 | 行级协变量，进入主题流行率设计、处理生成与连续结局生成 |
| `x2` | 两套 | 连续值，近似标准正态 | 行级协变量，含单元共享随机成分，与 `x1` 共同影响处理概率 |
| `x3` | 两套 | 连续值，近似标准正态 | 行级协变量，进入连续结局与面板结局生成 |
| `text_score` | 两套 | 连续值，标准化得分 | 文本关键词得分，按关键词命中数除以词数平方根计算后标准化，进入主题流行率、内容协变量与结局生成 |
| `treatment` | 两套 | 0 或 1 | 二值处理暴露，由 `instrument`、`x1` 与 `x2` 按单调概率生成 |
| `instrument` | 两套 | 0 或 1 | 二值工具变量，随机伯努利生成，用于 IV、DML 与工具变量检查 |
| `weight` | 两套 | 正连续值，约 0.71 至 1.38 | 观测权重，等于 `exp(0.1*x1)`，用于 WLS 与加权检查 |
| `running` | 两套 | 连续值，-1 至 1 | 断点运行变量，均匀分布，处理阈值为 0 |
| `rd_treat` | 两套 | 0 或 1 | 断点处理指示变量，`running>=0` 时取 1 |
| `y_continuous` | 两套 | 连续值 | 连续结局，由 `x1`、`x2`、`x3`、`text_score` 与 `treatment` 线性生成并加噪声，处理系数为 1.6，供 OLS、DML 与元学习器使用 |
| `y_binary` | 两套 | 0 或 1 | 二值结局，以 `y_continuous-0.8` 的 logistic 概率伯努利抽取，供二值 DML、Scholar 标签与监督主题模型使用 |
| `y_rd` | 两套 | 连续值 | 断点结局，由 `running` 二次项、阈值跳跃 1.25、`x1` 与噪声生成，供 RD 估计与可视化使用 |
| `y_panel` | 两套 | 连续值 | 面板结局，含单元截距、时期固定效应、协变量与动态处理效应，供 PanelOLS、双向固定效应、DiD 与事件研究使用 |
| `y_scm` | 两套 | 连续值 | 合成控制结局，`unit_id=0` 从第 3 期起加入 2.1 处理效应，其余单元作为供体 |
| `scm_treated_unit` | 两套 | 0 或 1 | 合成控制处理单元指示变量，`unit_id=0` 时取 1 |
| `sentiment_seed` | 两套 | 连续值，0 至 1 | 情感种子，由 `0.7*x1-0.4*x2+0.3*text_score` 经 logistic 函数生成，供 STS 使用 |

`first_treat` 取值为 0、1、2、3、4；0 表示永不受处理，其余取值表示首次受处理时期。`did_treat=1[first_treat>0且time>=first_treat]`。`event_time` 按 `empirical.event_study` 的要求保存首次处理期，永不受处理行为空字符串。

## 覆盖范围

主题模型共 13 个：`LDA`、`CTM`、`STM`、`KeyATM`、`STS`、`DMR`、`GDMR`、`SAGE`、`DTM`、`TopicsOverTime`、`SupervisedLDA`、`Scholar` 与 `DETM`。检查程序使用真实文本与 `text_score`、`treatment`、`group`、`sentiment_seed`、`time` 等字段拟合全部模型，并将每个拟合结果传入 `causal.extract` 检查不确定性标记与矩阵形状。

五类因果角色模块检查包括 `causal.extract`、`topic_exposure`、`topic_outcome`、`topic_mediator`、`blind_topics`、`sentiment_profile`、`wording_contrast`、`stratified_effects`、`time_trajectory` 与 `cross_fit_folds`。`check_causal_layer.py` 仅拟合 `LDA`、`STS`、`SAGE` 与 `TopicsOverTime` 四个所需模型。

因果估计器检查覆盖 `OLS`、`WLS`、`IV2SLS`、`PanelOLS`、`twfe_did`、`event_study`、`pretrend_test`、`callaway_santanna` 的两种控制组、`sun_abraham`、`goodman_bacon`、`synthetic_control`、`rdbwselect`、`rdrobust`、`propensity_score`、`ps_weights`、`ipw`、`nearest_neighbor_match`、`overlap_diagnostics`、`aipw`、`balance_table`、`design_diagnostics`、`vif`、`condition_number`、`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM`、`TLearner`、`SLearner`、`XLearner`、`DRLearner`、`CausalForest`、`LinearMomentForest` 与 `pc_algorithm`，并通过 `tbci.empirical.adapters` 注册一个纯 Python 外部均值差估计器。

外部主题模型检查使用确定性 NumPy NMF 生成一个 sklearn 风格对象，经 `ExternalTopicModel.from_sklearn` 转换后传入 `causal.extract`，验证未知后端的主题模型无需修改 `tbci` 源码即可纳入五类因果角色模块。

## 运行

在仓库根目录执行。源码运行时将 `PYTHONPATH` 指向 `python` 目录，或先安装本地包。

```powershell
$env:PYTHONPATH = "python"
$env:MPLBACKEND = "Agg"
python examples\check_topic_models.py --lang zh
python examples\check_causal_layer.py --lang zh
python examples\check_empirical_suite.py --lang zh
python examples\check_external_topic.py --lang zh
python examples\check_exports.py --lang zh
python examples\check_topic_visuals.py --lang zh
python examples\check_causal_visuals.py --lang zh
python examples\check_dashboard.py --lang zh
python examples\check_style_options.py --lang zh
```

英文检查将 `--lang zh` 替换为 `--lang en`。快速检查附加 `--quick`，并使用更少的主题文档、更小的词表与更少的迭代次数：

```powershell
python examples\check_topic_models.py --lang zh --topic-rows 72 --max-vocab 400 --quick
python examples\check_topic_visuals.py --lang zh --quick
```

常用参数：

| 参数 | 适用程序 | 说明 |
| --- | --- | --- |
| `--lang zh\|en` | 全部 | 数据语言与图件语言，单次只输出一种语言，输出前缀分别为 `zh_` 与 `en_` |
| `--data-dir` | 全部 | 模板数据目录，默认 `examples/data` |
| `--topic-rows`、`--max-vocab`、`--quick` | 全部 | 主题子集行数、词表上限与快速迭代选项 |
| `--models A,B` | `check_topic_models.py` | 仅拟合指定的原生主题模型 |
| `--json-out PATH` | 多数检查程序 | 输出机器可读检查报告 |
| `--viz-dir` | 可视化与 Dashboard 程序 | 图件输出目录，默认 `examples/output/figures` |
| `--export-dir` | `check_exports.py` | 导出根目录，默认 `examples/output/exports` |
| `--palette dawn\|autumn\|ggstyle\|ocean\|colorblind` | 可视化与样式检查程序 | 选择五套配色之一 |
| `--font`、`--title`、`--subtitle`、`--caption`、`--hide-header` | `check_dashboard.py` | Dashboard 自定义字体、标题、副标题、图注或全部隐藏 |
| `--style-dir`、`--font` | `check_style_options.py` | 样式检查输出目录与自定义字体 |

## 已提交运行结果

`output/` 保存 2026-12-26 在 Python 3.12 下对中英文 480 行模板数据执行全量非快速模式的结果，两套语言的 9 项检查全部通过。

| 检查项 | 中文 | 英文 |
| --- | ---: | ---: |
| 原生主题模型、矩阵与 `causal.extract` 接口约定 | 13/13 | 13/13 |
| 五类因果角色模块 | 9/9 | 9/9 |
| 计量与因果估计器 | 36/36 | 36/36 |
| 外部主题模型转换 | pass | pass |
| 模型与面板导出 | 14/14 | 14/14 |
| 主题可视化 | 39/39 | 39/39 |
| 计量因果可视化 | 7/7 | 7/7 |
| Dashboard 版式与语言约定 | 3/3 | 3/3 |
| 样式选项与 16 主题色差 | 6/6 | 6/6 |

`output/figures/` 包含 96 张 PNG、8 份交互 HTML 与 2 份 K 寻优 CSV，`output/exports/` 包含中英文各 13 个模型目录及面板表，`output/reports/zh/` 与 `output/reports/en/` 保存逐程序日志，`output/reports/summary.json` 记录输出统计与一致性审计摘要。中英文真实模板数据上另进行了优化前后 48 项数值一致性比较，覆盖 OLS、WLS、诊断、匹配、IPW、AIPW 与两个森林模型，结构差异为 0，130 项数值字段存在浮点尾差，最大绝对差 `1.14e-13`，最大相对差 `1.88e-13`。

## 可视化样式约定

全部面板类通过 `Panel.__init_subclass__` 统一接收四个关键字参数：`font`、`title`、`subtitle` 与 `caption`。`tbci.viz` 中的包装函数与 `Dashboard` 同样接收这些参数。未传入时使用面板默认标题、副标题与图注；未传入 `font` 时使用系统默认字体链。传入字符串可覆盖对应文字或字体。`title=None` 同时隐藏标题与默认副标题，并移除主标题、副标题与默认图注占用的空间；`subtitle=None` 仅隐藏副标题并收紧标题下方间距；`caption=None` 隐藏图注且不保留底部图注空间。标题隐藏时，显式传入的自定义 `caption` 仍会显示该图注。Plotly 面板同步收紧隐藏标题后的顶部边距。

默认图注位于 `python/tbci/viz/captions.py`，覆盖全部 34 个面板类的中英文图注；`Dashboard` 的 HTML 页眉与页脚也遵循同一隐藏规则，不重复绘制面板图注。主题数不超过基础调色板分类色数时沿用原有顺序；超过时由 CIELAB 感知距离贪心扩展，16 主题下五套配色均保证颜色唯一且两两色差足够明显。第五套配色 `colorblind` 采用 Okabe-Ito 分类色、单调节顺序蓝与蓝红发散色带，适合色觉差异读者和灰度打印复核。

`check_style_options.py` 将实际绘制自定义样式、隐藏标题、无图注、Plotly 文档地图、Dashboard 样式与 16 主题气泡图，并读取图中文字、坐标轴高度、Plotly 布局与色差进行验证。

## 输出范围

主题与模型可视化共 39 项：主题词项条形图、词云、词项概率直方图、主题气泡图、主题文档数量分布、主题相似度、主题健康度、一致性前沿、分组流行率热力图、主题时间演化、主题相关、CLR-PCA 文档地图与交互 HTML、文档细读、置换检验图、Dashboard 交互 HTML、带留出困惑度的 K 寻优曲线与 CSV、LDA 交叉验证图、SupervisedLDA 交叉验证图、STM 效应森林图、STM 内容协变量视图、STM 内容变化图、STM 效应热图、STM 预测流行率对比图、STM 预测流行率连续曲线、TopicsOverTime 时间演化与时间密度、DTM 与 DETM 动态词项演化、5 个模型效应热图、GDMR 响应曲线、SAGE 内容变化图、2 个 STS 效应热图、STS 情绪措辞图与 KeyATM 动态流行率图。

计量因果可视化共 7 项：系数森林图、事件研究图、断点回归图、倾向得分重叠图、协变量平衡图、条件处理效应图与合成控制轨迹图。

导出检查共 14 项：13 个模型目录各包含 `topic_word.csv`、`doc_topic.csv`、`top_words.csv`、`topic_summary.csv`、`arrays.npz`、`manifest.json` 与可用的模型专属表；面板表导出覆盖主题词项条形图、词云、主题气泡图与主题文档数量直方图。

Dashboard HTML 采用学术论文式图版布局，由运行信息、目录、图编号与图注、12 列图网格与图片放大预览组成，不包含首屏大标题、营销文案、KPI 卡片或配色展示面板。首行为交互式主题浏览，左图为主题的层次聚类相似度矩阵，右图按主题切换显示代表词项，所有图面板共享同一份拟合数据与统计定义。