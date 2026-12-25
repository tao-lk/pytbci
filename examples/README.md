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
| `output/figures/` | 最近一次可视化输出，文件名以`zh_`或`en_`开头 |
| `output/exports/` | 最近一次模型与面板数据导出 |
| `output/style/` | 样式选项检查输出 |

`output/`下的生成物均被`.gitignore`忽略。旧版`run_template_demo.py`、`build_template_datasets.py`与两份演示JSON报告已移除。

## 数据来源与真实性边界

中文模板的真实文本来自26个中文政策文档，按段落拆分并保留不少于25字符的段落，共得到820段候选文本，默认抽取480段。英文模板的真实文本来自英文政治博客语料，默认从2000条记录中抽取480条；该语料保留在`parity/data/poliblog.csv`供等价性对照使用，不再位于`examples/`。

`text`、`tokens`、`source_corpus`、`source_doc`、`source_group`、`source_time`、`source_blog`、语言标记与文档编号来自真实语料或真实语料元数据。`unit_id`、`time`、`first_treat`、`did_treat`、`event_time`、`treatment`、`instrument`、`weight`、`running`、`rd_treat`、`x1`、`x2`、`x3`、`text_score`、`y_continuous`、`y_binary`、`y_rd`、`y_panel`、`y_scm`、`scm_treated_unit`、`sentiment_seed`由固定随机种子围绕真实文本生成，用于调试全部主题模型与因果学习模型，不能把其中的数值当作真实观测因果效应。

中文预处理使用`Tokenizer(backend="jieba", language="zh", stopwords="zh", domain_dict=ZH_DOMAIN)`，领域词典包含人工智能、教育强国、数字教育、智慧教育、人才培养、产教融合、教育数字化、高等教育、基础教育、职业教育、课程体系、教师队伍。英文预处理使用`nltk.tokenize.word_tokenize`并解析英文停用词。两套数据都保留原文本列，`tokens`列保存分词结果。模板CSV已提交到仓库，运行检查不要求重新生成，也不要求安装`jieba`或`nltk`。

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

主题模型共13个：`LDA`、`CTM`、`STM`、`KeyATM`、`STS`、`DMR`、`GDMR`、`SAGE`、`DTM`、`TopicsOverTime`、`SupervisedLDA`、`Scholar`、`DETM`。检查脚本用真实文本与`text_score`、`treatment`、`group`、`sentiment_seed`、`time`等字段驱动全部模型，并把每个拟合结果交给`causal.extract`检查不确定性标记与矩阵形状。

五角色因果层检查包括`causal.extract`、`topic_exposure`、`topic_outcome`、`topic_mediator`、`blind_topics`、`sentiment_profile`、`wording_contrast`、`stratified_effects`、`time_trajectory`与`cross_fit_folds`。`check_causal_layer.py`只拟合`LDA`、`STS`、`SAGE`与`TopicsOverTime`四个所需模型。

因果估计器检查覆盖`OLS`、`WLS`、`IV2SLS`、`PanelOLS`、`twfe_did`、`event_study`、`pretrend_test`、`callaway_santanna`的两种控制组、`sun_abraham`、`goodman_bacon`、`synthetic_control`、`rdbwselect`、`rdrobust`、`propensity_score`、`ps_weights`、`ipw`、`nearest_neighbor_match`、`overlap_diagnostics`、`aipw`、`balance_table`、`design_diagnostics`、`vif`、`condition_number`、`DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM`、`TLearner`、`SLearner`、`XLearner`、`DRLearner`、`CausalForest`、`LinearMomentForest`与`pc_algorithm`，并通过`tbci.empirical.adapters`注册一个纯Python外置均值差估计器。

外置主题模型检查用确定性NumPy NMF生成一个sklearn风格对象，经`ExternalTopicModel.from_sklearn`包装后交给`causal.extract`，验证未知后端主题模型可以不修改`tbci`源码进入因果层。

## 运行

在仓库根目录执行。源码运行时设置`PYTHONPATH`指向`python`目录，或先安装本地包。

```powershell
$env:PYTHONPATH = "F:\pytbci\python"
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

## 可视化样式契约

全部面板类通过`Panel.__init_subclass__`统一接收四个关键字参数：`font`、`title`、`subtitle`、`caption`。`tbci.viz`中的包装函数与`Dashboard`同样接收这些参数。不传时使用面板默认标题、副标题与图注；`font`不传时使用系统默认字体链。传入字符串可覆盖对应文字或字体。`title=None`同时隐藏标题与默认副标题，并移除主标题、副标题与默认图注占用的空间；`subtitle=None`只隐藏副标题并收紧标题下方间距；`caption=None`隐藏图注且不保留底部图注空间。标题隐藏时显式传入自定义`caption`仍会显示该图注。Plotly面板同步收紧隐藏标题后的顶部边距。

默认图注位于`python/tbci/viz/captions.py`，覆盖全部34个面板类的中英文图注；`Dashboard`的HTML页眉与页脚也遵循同一隐藏规则，不重复绘制面板图注。主题数不超过基础调色板分类色数时沿用原有顺序；超过时由CIELAB感知距离贪心扩展，16主题下四套配色均保证颜色唯一且两两色差足够明显。

`check_style_options.py`会实际渲染自定义样式、隐藏标题、无图注、Plotly文档地图、Dashboard样式与16主题气泡图，并读取图中文字、坐标轴高度、Plotly布局与色差做断言。

## 输出口径

主题与模型可视化共39项：主题词条形图、词云、词概率直方图、主题气泡图、主题文档数量分布、主题相似度、主题健康度、一致性前沿、分组流行率热力图、主题时间演化、主题相关、CLR-PCA文档地图与交互HTML、文档细读、置换检验图、Dashboard交互HTML、带留出困惑度的K寻优曲线与CSV、LDA交叉验证图、SupervisedLDA交叉验证图、STM效应森林图、STM内容协变量视图、STM内容变化图、STM效应热图、STM预测流行率对比图、STM预测流行率连续曲线、TopicsOverTime时间演化与时间密度、DTM与DETM动态词演化、5个模型效应热图、GDMR响应曲线、SAGE内容变化图、2个STS效应热图、STS情绪措辞图与KeyATM动态流行率图。

计量因果可视化共7项：系数森林图、事件研究图、断点回归图、倾向得分重叠图、协变量平衡图、条件处理效应图与合成控制轨迹图。

导出检查共14项：13个模型目录各包含`topic_word.csv`、`doc_topic.csv`、`top_words.csv`、`topic_summary.csv`、`arrays.npz`、`manifest.json`与可用的模型专属表；面板表导出覆盖主题词条形图、词云、主题气泡图与主题文档数量直方图。

Dashboard HTML采用学术论文式图版布局，由运行头、目录、图编号与图注、12列图网格与灯箱组成，不包含首屏大标题、营销文案、KPI卡片或配色展示面板。首行是交互式主题浏览，左图为主题的层次聚类相似度矩阵，右图按主题切换显示代表词，所有图面板共享同一份拟合数据口径。