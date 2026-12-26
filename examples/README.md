# 示例与模板数据集

本目录提供中英文两套模板数据集和9个独立检查脚本，用于验证`tbci`的13个原生主题模型、五角色因果适配层、`tbci.empirical`因果估计器、外置主题模型适配、结果导出与全部可视化面板。所有脚本共用`_demo_data.py`、`_demo_causal.py`、`_demo_viz.py`与`_demo_io.py`四个辅助模块，每个脚本可单独运行。

## 文件

| 文件 | 说明 |
| --- | --- |
| `data/zh_template.csv` | 中文模板数据，480行，32列，中文真实政策段落加围绕文本生成的半合成因果字段 |
| `data/en_template.csv` | 英文模板数据，480行，33列，在公共字段基础上增加`source_blog` |
| `_demo_data.py` | 数据加载、主题子集构造、预处理与13个主题模型拟合 |
| `_demo_causal.py` | 五角色因果层检查、36项因果估计器检查与外置主题模型检查 |
| `_demo_viz.py` | 主题与模型可视化、计量因果可视化、导出检查与配色语言配置 |
| `_demo_io.py` | 图片保存、报告写出、路径标记与失败汇总 |
| `check_topic_models.py` | 拟合原生主题模型并检查参数矩阵、有限值与`causal.extract`不确定性标记 |
| `check_causal_layer.py` | 在所需模型上检查`causal.extract`与五角色因果函数 |
| `check_empirical_suite.py` | 运行全部计量与因果估计器以及外置均值差估计器适配检查 |
| `check_external_topic.py` | 用确定性NumPy NMF模拟外置sklearn风格主题模型并接入`causal.extract` |
| `check_exports.py` | 导出13个模型结果目录与面板数据表并检查产物完整性 |
| `check_topic_visuals.py` | 渲染主题模型面板、K寻优曲线与CSV、交叉验证图、文档地图与Dashboard HTML |
| `check_causal_visuals.py` | 为全部计量因果结果族各生成一张学术图件 |
| `check_dashboard.py` | 单独渲染LDA的Dashboard HTML并检查语言、灯箱与版式约束 |
| `check_style_options.py` | 检查自定义字体、标题、副标题、图注、隐藏标题、Plotly样式与16主题配色区分度 |
| `output/figures/` | 中英文全量可视化输出，文件名以`zh_`或`en_`开头 |
| `output/exports/` | 中英文模型与面板数据导出 |
| `output/style/` | 中英文样式选项检查输出 |
| `output/reports/` | 中英文9个检查脚本的运行日志与汇总报告 |
| `output/README.md` | 已提交运行结果的说明、检查结论与复现方式 |

`output/`下的生成物作为中英文演示运行结果随仓库分发，重新运行检查脚本会覆盖对应语言的图件、导出与日志。旧版`run_template_demo.py`、`build_template_datasets.py`与两份演示JSON报告已移除。

## 数据来源与真实性边界

中文模板的真实文本来自26个中文政策文档，按段落拆分并保留不少于25字符的段落，共得到820段候选文本，默认抽取480段。英文模板的真实文本来自英文政治博客语料，默认从2000条记录中抽取480条；原始语料文件不随公开仓库分发，本地等价性对照时可放置于`parity/data/poliblog.csv`。

`text`、`tokens`、`source_corpus`、`source_doc`、`source_group`、`source_time`、`source_blog`、语言标记与文档编号来自真实语料或真实语料元数据。`unit_id`、`time`、`first_treat`、`did_treat`、`event_time`、`treatment`、`instrument`、`weight`、`running`、`rd_treat`、`x1`、`x2`、`x3`、`text_score`、`y_continuous`、`y_binary`、`y_rd`、`y_panel`、`y_scm`、`scm_treated_unit`、`sentiment_seed`由固定随机种子围绕真实文本生成，用于调试全部主题模型与因果学习模型，不能把其中的数值当作真实观测因果效应。

中文预处理使用`Tokenizer(backend="jieba", language="zh", stopwords="zh", domain_dict=ZH_DOMAIN)`，领域词典包含人工智能、教育强国、数字教育、智慧教育、人才培养、产教融合、教育数字化、高等教育、基础教育、职业教育、课程体系、教师队伍。英文预处理使用`nltk.tokenize.word_tokenize`并解析英文停用词。两套数据都保留原文本列，`tokens`列保存分词结果。模板CSV已提交到仓库，运行检查不要求重新生成，也不要求安装`jieba`或`nltk`。

## 数据字段

480行对应80个单元乘6个时期，构成平衡面板。下表逐字段说明两套模板CSV的列含义、取值与生成口径，其中`source_blog`只存在于英文模板。

| 字段 | 适用 | 类型与取值 | 含义与用途 |
| --- | --- | --- | --- |
| `doc_id` | 两套 | 字符串，如`zh_0000`与`en_0000` | 每行文本记录的唯一编号，按行顺序编号 |
| `lang` | 两套 | `zh`或`en` | 模板语言标记，决定脚本加载的数据文件与分词路径 |
| `text` | 两套 | 字符串 | 真实语料原文，中文为政策文件段落，英文为政治博客帖子 |
| `tokens` | 两套 | 空格分隔的字符串 | 主题模型直接输入的分词结果；中文用jieba加领域词典与中文停用词，英文用nltk分词、转小写、保留长度不少于3的字母词并去除英文停用词 |
| `source_corpus` | 两套 | `zh_policy`或`poliblog` | 原文所属语料标识 |
| `source_doc` | 两套 | 字符串 | 来源文档标识；中文为源文件名，英文为`poliblog:记录序号` |
| `source_group` | 两套 | 字符串 | 来源分组；中文按文件名识别为`中央`、省份名或`其他`，英文取博客评级字段`rating` |
| `source_time` | 两套 | 整数 | 来源时间；中文取文件名中四位年份，缺失时取2025；英文取`poliblog`的`day`字段 |
| `source_blog` | 仅英文 | 字符串 | 英文帖子所属博客标识，取`poliblog`的`blog`字段 |
| `unit_id` | 两套 | 整数，0至79 | 面板单元编号，每个单元包含6期观测 |
| `time` | 两套 | 整数，0至5 | 面板时期索引，供时间演化模型、面板固定效应与DiD使用 |
| `cluster` | 两套 | 整数，0至19 | 聚类编号，等于`unit_id`对20取模，用于聚类标准误 |
| `stratum` | 两套 | 字符串 | 分层变量，值取自`source_group`，供分层效应检查使用 |
| `group` | 两套 | `group_0`、`group_1`、`group_2` | 三分组协变量，等于`unit_id`对3取模，用于STM、SAGE、Scholar内容协变量与异质效应 |
| `first_treat` | 两套 | 整数，0至4 | 首次处理时期；0表示永不受处理，单元0至15取0，单元16至79按16个单元一组轮转取1至4 |
| `did_treat` | 两套 | 0或1 | 时变处理指示，`first_treat>0`且`time>=first_treat`时取1，否则取0 |
| `event_time` | 两套 | 1至4或空字符串 | 首次处理时期，供`empirical.event_study`使用；永不受处理行为空字符串，不是相对事件时间 |
| `x1` | 两套 | 连续值，近似标准正态 | 行级协变量，进入主题流行率设计、处理生成与连续结局生成 |
| `x2` | 两套 | 连续值，近似标准正态 | 行级协变量，含单元共享随机成分，与`x1`共同影响处理概率 |
| `x3` | 两套 | 连续值，近似标准正态 | 行级协变量，进入连续结局与面板结局生成 |
| `text_score` | 两套 | 连续值，标准化得分 | 文本关键词得分，按关键词命中数除以词数平方根计算后标准化，进入主题流行率、内容协变量与结局生成 |
| `treatment` | 两套 | 0或1 | 二值处理暴露，由`instrument`、`x1`与`x2`按单调概率生成 |
| `instrument` | 两套 | 0或1 | 二值工具变量，随机伯努利生成，用于IV、DML与工具变量检查 |
| `weight` | 两套 | 正连续值，约0.71至1.38 | 观测权重，等于`exp(0.1*x1)`，用于WLS与加权检查 |
| `running` | 两套 | 连续值，-1至1 | 断点运行变量，均匀分布，处理阈值为0 |
| `rd_treat` | 两套 | 0或1 | 断点处理指示，`running>=0`时取1 |
| `y_continuous` | 两套 | 连续值 | 连续结局，由`x1`、`x2`、`x3`、`text_score`与`treatment`线性生成并加噪声，处理系数为1.6，供OLS、DML与元学习器使用 |
| `y_binary` | 两套 | 0或1 | 二值结局，以`y_continuous-0.8`的logistic概率伯努利抽取，供二值DML、Scholar标签与监督主题模型使用 |
| `y_rd` | 两套 | 连续值 | 断点结局，由`running`二次项、阈值跳跃1.25、`x1`与噪声生成，供RD估计与可视化使用 |
| `y_panel` | 两套 | 连续值 | 面板结局，含单元截距、时期固定效应、协变量与动态处理效应，供PanelOLS、双向固定效应、DiD与事件研究使用 |
| `y_scm` | 两套 | 连续值 | 合成控制结局，`unit_id=0`从第3期起加入2.1处理效应，其余单元作为供体 |
| `scm_treated_unit` | 两套 | 0或1 | 合成控制处理单元指示，`unit_id=0`时取1 |
| `sentiment_seed` | 两套 | 连续值，0至1 | 情感种子，由`0.7*x1-0.4*x2+0.3*text_score`经logistic函数生成，供STS使用 |

`first_treat`取值为0、1、2、3、4；0表示永不受处理，其余取值表示首次受处理时期。`did_treat=1[first_treat>0且time>=first_treat]`。`event_time`按`empirical.event_study`的要求保存首次处理期，永不受处理行为空字符串。

## 覆盖范围

主题模型共13个：`LDA`、`CTM`、`STM`、`KeyATM`、`STS`、`DMR`、`GDMR`、`SAGE`、`DTM`、`TopicsOverTime`、`SupervisedLDA`、`Scholar`、`DETM`。检查脚本用真实文本与`text_score`、`treatment`、`group`、`sentiment_seed`、`time`等字段驱动全部模型，并把每个拟合结果交给`causal.extract`检查不确定性标记与矩阵形状。

五角色因果层检查包括`causal.extract`、`topic_exposure`、`topic_outcome`、`topic_mediator`、`blind_topics`、`sentiment_profile`、`wording_contrast`、`stratified_effects`、`time_trajectory`与`cross_fit_folds`。`check_causal_layer.py`只拟合`LDA`、`STS`、`SAGE`与`TopicsOverTime`四个所需模型。

因果估计器检查覆盖`OLS`、`WLS`、`IV2SLS`、`PanelOLS`、`twfe_did`、`event_study`、`pretrend_test`、`callaway_santanna`的两种控制组、`sun_abraham`、`goodman_bacon`、`synthetic_control`、`rdbwselect`、`rdrobust`、`propensity_score`、`ps_weights`、`ipw`、`nearest_neighbor_match`、`overlap_diagnostics`、`aipw`、`balance_table`、`design_diagnostics`、`vif`、`condition_number`、`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM`、`TLearner`、`SLearner`、`XLearner`、`DRLearner`、`CausalForest`、`LinearMomentForest`与`pc_algorithm`，并通过`tbci.empirical.adapters`注册一个纯Python外置均值差估计器。

外置主题模型检查用确定性NumPy NMF生成一个sklearn风格对象，经`ExternalTopicModel.from_sklearn`包装后交给`causal.extract`，验证未知后端主题模型可以不修改`tbci`源码进入因果层。

## 运行

在仓库根目录执行。源码运行时设置`PYTHONPATH`指向`python`目录，或先安装本地包。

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

英文检查把`--lang zh`替换为`--lang en`。快速冒烟附加`--quick`，并使用更少主题文档、更小词表与更少迭代：

```powershell
python examples\check_topic_models.py --lang zh --topic-rows 72 --max-vocab 400 --quick
python examples\check_topic_visuals.py --lang zh --quick
```

常用参数：

| 参数 | 适用脚本 | 说明 |
| --- | --- | --- |
| `--lang zh\|en` | 全部 | 数据语言与图件语言，单次只输出一种语言，产物前缀分别为`zh_`与`en_` |
| `--data-dir` | 全部 | 模板数据目录，默认`examples/data` |
| `--topic-rows`、`--max-vocab`、`--quick` | 全部 | 主题子集行数、词表上限与快速迭代开关 |
| `--models A,B` | `check_topic_models.py` | 只拟合指定原生主题模型 |
| `--json-out PATH` | 多数检查脚本 | 写出机器可读检查报告 |
| `--viz-dir` | 可视化与Dashboard脚本 | 图件输出目录，默认`examples/output/figures` |
| `--export-dir` | `check_exports.py` | 导出根目录，默认`examples/output/exports` |
| `--palette dawn\|autumn\|ggstyle\|ocean` | 可视化与样式脚本 | 切换四套配色 |
| `--font`、`--title`、`--subtitle`、`--caption`、`--hide-header` | `check_dashboard.py` | Dashboard自定义字体、标题、副标题、图注或全部隐藏 |
| `--style-dir`、`--font` | `check_style_options.py` | 样式检查输出目录与自定义字体 |

## 已提交运行结果

`output/`保存2026-12-26在Python 3.12下对中英文480行模板数据执行全量非快速模式的结果，两套语言9项检查全部通过。

| 检查项 | 中文 | 英文 |
| --- | ---: | ---: |
| 原生主题模型、矩阵与`causal.extract`契约 | 13/13 | 13/13 |
| 五角色因果层 | 9/9 | 9/9 |
| 计量与因果估计器 | 36/36 | 36/36 |
| 外置主题模型适配 | pass | pass |
| 模型与面板导出 | 14/14 | 14/14 |
| 主题可视化 | 39/39 | 39/39 |
| 计量因果可视化 | 7/7 | 7/7 |
| Dashboard版式与语言契约 | 3/3 | 3/3 |
| 样式选项与16主题色差 | 6/6 | 6/6 |

`output/figures/`包含96张PNG、8份交互HTML与2份K寻优CSV，`output/exports/`包含中英文各13个模型目录及面板表，`output/reports/zh/`与`output/reports/en/`保存逐脚本日志，`output/reports/summary.json`记录产物统计与一致性审计摘要。中英文真实模板数据上另做了优化前后48项数值一致性对比，覆盖OLS、WLS、诊断、匹配、IPW、AIPW与两个森林模型，结构差异为0，130项数值字段存在浮点尾差，最大绝对差`1.14e-13`，最大相对差`1.88e-13`。

## 可视化样式契约

全部面板类通过`Panel.__init_subclass__`统一接收四个关键字参数：`font`、`title`、`subtitle`、`caption`。`tbci.viz`中的包装函数与`Dashboard`同样接收这些参数。不传时使用面板默认标题、副标题与图注；`font`不传时使用系统默认字体链。传入字符串可覆盖对应文字或字体。`title=None`同时隐藏标题与默认副标题，并移除主标题、副标题与默认图注占用的空间；`subtitle=None`只隐藏副标题并收紧标题下方间距；`caption=None`隐藏图注且不保留底部图注空间。标题隐藏时显式传入自定义`caption`仍会显示该图注。Plotly面板同步收紧隐藏标题后的顶部边距。

默认图注位于`python/tbci/viz/captions.py`，覆盖全部34个面板类的中英文图注；`Dashboard`的HTML页眉与页脚也遵循同一隐藏规则，不重复绘制面板图注。主题数不超过基础调色板分类色数时沿用原有顺序；超过时由CIELAB感知距离贪心扩展，16主题下四套配色均保证颜色唯一且两两色差足够明显。

`check_style_options.py`会实际渲染自定义样式、隐藏标题、无图注、Plotly文档地图、Dashboard样式与16主题气泡图，并读取图中文字、坐标轴高度、Plotly布局与色差做断言。

## 输出口径

主题与模型可视化共39项：主题词条形图、词云、词概率直方图、主题气泡图、主题文档数量分布、主题相似度、主题健康度、一致性前沿、分组流行率热力图、主题时间演化、主题相关、CLR-PCA文档地图与交互HTML、文档细读、置换检验图、Dashboard交互HTML、带留出困惑度的K寻优曲线与CSV、LDA交叉验证图、SupervisedLDA交叉验证图、STM效应森林图、STM内容协变量视图、STM内容变化图、STM效应热图、STM预测流行率对比图、STM预测流行率连续曲线、TopicsOverTime时间演化与时间密度、DTM与DETM动态词演化、5个模型效应热图、GDMR响应曲线、SAGE内容变化图、2个STS效应热图、STS情绪措辞图与KeyATM动态流行率图。

计量因果可视化共7项：系数森林图、事件研究图、断点回归图、倾向得分重叠图、协变量平衡图、条件处理效应图与合成控制轨迹图。

导出检查共14项：13个模型目录各包含`topic_word.csv`、`doc_topic.csv`、`top_words.csv`、`topic_summary.csv`、`arrays.npz`、`manifest.json`与可用的模型专属表；面板表导出覆盖主题词条形图、词云、主题气泡图与主题文档数量直方图。

Dashboard HTML采用学术论文式图版布局，由运行头、目录、图编号与图注、12列图网格与灯箱组成，不包含首屏大标题、营销文案、KPI卡片或配色展示面板。首行是交互式主题浏览，左图为主题的层次聚类相似度矩阵，右图按主题切换显示代表词，所有图面板共享同一份拟合数据口径。