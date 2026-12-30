# 导出与可视化参考

## 一、结果导出 `tbci.export`

`tbci.export` 独立导入，核心导出仅使用标准库 `csv`、`json` 与 `numpy`，不依赖 pandas 或 matplotlib。

```python
import tbci
import tbci.export as export

model = tbci.LDA(num_topics=2, seed=13).fit(docs)
files = export.export_model(model, "output/lda", topn=20)
print(files)
```

### `export_model` 输出

| 文件 | 内容 |
|---|---|
| `topic_word.csv` | 主题-词项长表，列为 `topic, topic_name, term, prob, rank` |
| `doc_topic.csv` | 文档-主题分布表，列为 `doc_id` 加各主题列，可附加 `doc_meta` |
| `top_words.csv` | 每个主题的前 `n` 个词项，列为 `topic, topic_name, rank, term, prob` |
| `topic_summary.csv` | 每个主题的流行率均值、熵、最高词项概率与代表词项 |
| `arrays.npz` | 全精度 `topic_word`、`doc_topic` 等矩阵 |
| `manifest.json` | 模型名、版本、导出时间、文件清单与统计定义说明 |
| 模型专属 CSV | 仅在模型存在对应拟合结果时输出，如 STM 系数、KeyATM 关键词率、DTM 时间片词项分布等 |

### 单独导出函数

| 函数 | 输入 | 输出 |
|---|---|---|
| `export_topic_word(model, path, long=True)` | 模型与输出路径 | 主题-词项长表或宽矩阵 |
| `export_doc_topic(model, path, doc_meta=None)` | 模型、路径、文档元数据 | 文档-主题分布表 |
| `export_top_words(model, path, n=20)` | 模型、路径、每个主题的词项数 | 主题词项表 |
| `export_topic_summary(model, path, topn=8)` | 模型、路径、代表词项数 | 主题摘要表 |
| `export_panel(panel, path, format="csv")` | 任意带 `to_frame` 的面板 | 面板数据表 |

文档-主题分布表用于后续统计分析与复现；不建议将文档-主题概率热力图作为默认展示图，直接导出 `doc_topic.csv` 与主题文档数量直方图更为清晰。

## 二、可视化接口 `tbci.viz`

`tbci.viz` 不随 `import tbci` 自动加载，必须显式导入：

```python
import tbci
import tbci.viz as viz

model = tbci.LDA(num_topics=3, seed=13).fit(docs)
viz.set_language("zh")
viz.set_palette("dawn")
panel = viz.topic_bubble(model)
frame = panel.to_frame()
panel.to_png("output/topic_bubble.png")
```

所有面板均继承 `Panel`，提供以下方法：

| 方法 | 说明 |
|---|---|
| `to_frame()` | 返回与图件统计定义一致的数据表；未安装可视化依赖时仍可使用 |
| `to_png(path)` | matplotlib 位图，默认 300 dpi，按扩展名支持 PNG、PDF、SVG、EPS 与 TIFF |
| `to_pdf(path)` | matplotlib 矢量图，嵌入字体，适用于论文 |
| `to_svg(path)` | matplotlib 可编辑文字矢量图 |
| `to_eps(path)` | matplotlib 矢量图，适用于期刊排版 |
| `to_html(path)` | Plotly 交互图或 Dashboard 单文件 HTML |
| `audit(journal=None)` | 检查字体、裁切、刻度重叠、缺字、色条与禁用坐标轴 |
| `export(basename, ...)` | 按期刊预设与栏宽导出多种格式并可选灰度预览 |

## 三、主题可视化面板

| 面板或函数 | 作用 | 适用模型 |
|---|---|---|
| `term_barchart` | 单个主题的前词项条形图，支持 `prob`、`frex`、`lift` 等模式 | 全部 |
| `word_cloud` | 主题词云 | 全部 |
| `word_probability_histogram` | 主题词项概率分布直方图 | 全部 |
| `topic_bubble` | 主题气泡图，气泡面积表示主题比例 | 全部 |
| `topic_document_histogram` | 文档主导主题数量直方图 | 全部 |
| `topic_similarity` | 主题相似度矩阵 | 全部 |
| `topic_health` | 空主题与重复主题检查 | 全部 |
| `topic_correlation` | 主题相关图，支持 `clr`、`partial`、`eta`、`raw` | 全部 |
| `document_map` | 文档地图，支持直接二维坐标、CLR-PCA、PCA、UMAP 或 t-SNE | 全部 |
| `document_inspector` | 单文档主题混合、词项归因与近邻 | 全部 |
| `coherence_frontier` | 一致性、排他性与流行率前沿 | 全部 |
| `prevalence_heatmap` | 分组平均主题流行率热力图 | 全部 |
| `topics_over_time` | 时间演化小多图 | 有时间信息时 |
| `effect_plot` | 单协变量对主题流行率的效应与区间 | 有协变量或主题效应时 |
| `predicted_prevalence_plot` | 预测流行率曲线与对比 | `STM`、`DMR`、`GDMR` 等 |
| `content_covariate`、`content_variation` | 内容协变量与词项变化 | `STM`、`SAGE`、`Scholar` |
| `effect_heatmap` | 模型专属效应热图 | 有协变量系数的模型 |
| `coefficient_bar` | 主题系数条形图 | 有主题系数时 |
| `sentiment_wording` | 情感措辞差异 | `STS` |
| `gdmr_response` | GDMR 连续元数据响应 | `GDMR` |
| `dynamic_prevalence` | KeyATM 动态流行率 | `KeyATM` |
| `dynamic_term_evolution` | 时变词项分布 | `DTM`、`DETM`、`CFDTM` |
| `CrossLingualTermComparison` 与 `viz.cross_lingual_term_comparison` | 各语言并列主题词项对比 | `PolylingualLDA`、`InfoCTM` |
| `HierarchicalTopicMatrix` 与 `viz.hierarchical_topic_matrix` | 父子主题矩阵热图 | `PA` |
| `topic_time_density` | TopicsOverTime 时间密度 | `TopicsOverTime` |
| `SearchK` 与 `viz.search_k` | K 寻优曲线 | `tbci.select.search_k` 结果 |
| `CrossValidationPlot` 与 `viz.plot_cv` | 交叉验证指标与校准图 | `tbci.validation.cross_validate` 结果 |
| `PermutationTestPlot` | 置换检验结果 | `tbci.permutation_test` 结果 |
| `Dashboard` 与 `viz.dashboard` | 单文件学术图版 HTML 或 PNG | 多面板汇总 |

计量因果图：

| 面板 | 便捷函数 | 输入 |
|---|---|---|
| `CoefPlot` | `coef_plot` | 回归结果 |
| `EventStudyPlot` | `event_study_plot` | 动态 DiD 事件研究 |
| `RDPlot` | `rd_plot` | 断点回归结果 |
| `PropensityOverlapPlot` | `propensity_overlap_plot` | 倾向得分与处理标记 |
| `BalancePlot` | `balance_plot` | 匹配前后平衡性表 |
| `CATEPlot` | `cate_plot` | CATE 模型或效应数组 |
| `SyntheticControlPlot` | `synthetic_control_plot` | 合成控制结果 |
| `ModernDIDPlot` | `modern_did_plot` | DID 插补、Wooldridge、Sun-Abraham、DID_M 等现代估计结果 |
| `SEMPathPlot` | `sem_path_plot` | CB-SEM `SEMResult` 或 PLS-SEM `PLSSEMResult` |
| `SEMSummaryPlot` | `sem_summary_plot` | CB-SEM 拟合与 R² 或 PLS-SEM 信效度、GoF 与 R² |
| `CausalGraphPlot` | `causal_graph_plot` | PC 结果、causallearn 图、邻接矩阵、边列表字典或矩阵与变量名二元组 |
| `ReliabilityPlot` | `reliability_plot` | `ReliabilityResult` 或带信度字段的测量误差结果 |
| `AttenuationPlot` | `attenuation_plot` | 衰减校正结果 |
| `ValidationDebiasingPlot` | `validation_debiasing_plot` | 验证集均值或回归纠偏结果 |
| `MeasurementErrorSensitivityPlot` | `measurement_error_sensitivity_plot` | 信度敏感性结果 |
| `RubinDiagnosticsPlot` | `rubin_diagnostics_plot` | Rubin 合并结果 |
| `HeterogeneityPlot` | `heterogeneity_plot` | 分组、GATES、交互检验、BLP 或 CATE 摘要结果 |
| `EstimatePlot` | `estimate_plot` | 实验效应、负向对照或单系数结果 |
| `RandomizationInferencePlot` | `randomization_inference_plot` | 随机化检验或安慰剂检验结果 |
| `RandomizationBalancePlot` | `randomization_balance_plot` | 随机化平衡结果 |
| `IVDiagnosticsPlot` | `iv_diagnostics_plot` | IV 诊断结果 |
| `SensitivityPlot` | `sensitivity_plot` | 遗漏变量敏感性结果或 DML 敏感性结果 |
| `SensitivityContourPlot` | `sensitivity_contour_plot` | 敏感性等高线网格 |
| `DesignDiagnosticsPlot` | `design_diagnostics_plot` | DID 事前趋势敏感性、RD 密度或 RD 诊断结果 |

通用主题面板通过 `tbci.viz.adapters` 读取 `topic_word`、`doc_topic`、`vocabulary`、硬聚类标签与语言视图，覆盖全部 53 个内置模型；对动态、多语言与层级模型的特殊输出自动取时间平均、第一语言或层级边际。能力描述符 `tbci.viz.capabilities` 区分概率词项矩阵与 c-TF-IDF 权重、软主题比例与硬聚类分配，词条图横轴与交互提示据此选择标签。

新增面板共用统一接口约定：

- 所有面板在 `to_frame()` 中返回与图中统计量一致的长表，字段与输入类型对应，可从表复算图中点估计、区间、阈值与分箱值。
- `CausalGraphPlot` 对 causallearn 矩阵按端点编码解析，`-1` 为尾端点，`1` 为箭头端点，`2` 为圆端点，`4` 为尾与箭头组合；对称邻接矩阵视为无向图，非对称矩阵按行指向列解析。
- `SEMPathPlot` 默认展示非标准化系数，`standardized=True` 切换为标准化系数，`show_indicators=False` 仅保留结构路径，`show_covariances=False` 隐藏残差协方差。
- `MeasurementErrorSensitivityPlot` 与 `SensitivityContourPlot` 的数据表可直接导出为 CSV 复现曲线或网格。
- 外部 embedding 与大语言模型打分的诊断使用 `ReliabilityPlot`、`ValidationDebiasingPlot` 与 `MeasurementErrorSensitivityPlot`，输入为 `tbci.empirical` 对应结果对象。
- 所有新增面板支持 `font`、`title`、`subtitle`、`caption`，默认图注已登记在 `tbci.viz.captions.DEFAULT_CAPTIONS`，支持中英文切换与出版审计。

## 四、统一样式与语言设置

```python
panel = viz.term_barchart(
    model, topic=0, font="SimSun",
    title="自定义标题", subtitle="自定义副标题", caption="自定义图注",
)
compact = viz.term_barchart(model, topic=0, title=None, subtitle=None, caption=None)
```

全部面板和包装函数接受四个样式参数：

| 参数 | 作用 |
|---|---|
| `font` | 指定字体名；默认使用系统字体链 |
| `title` | 覆盖默认标题；传入 `None` 隐藏标题、默认副标题与默认图注，并移除预留空白 |
| `subtitle` | 覆盖默认副标题；传入 `None` 仅隐藏副标题并收紧间距 |
| `caption` | 覆盖默认图注；传入 `None` 隐藏图注并移除底部空间 |

五套配色：

| 名称 | 中文名 | 色值顺序 |
|---|---|---|
| `dawn` | 晨海朝曦 | `#05357d` `#166cae` `#3eaad0` `#9ccee7` `#f4f9ff` `#f6d353` `#ffaa2c` `#f78b15` |
| `autumn` | 秋润流金 | `#05357d` `#166cae` `#3eaad0` `#9ccee7` `#6fbdb9` `#346c9a` |
| `ggstyle` | 秋日编辑器 | `#c72d47` `#ee8a49` `#d7ebce` `#f8efb5` `#6fbdb9` `#346c9a` |
| `ocean` | 海洋清 | `#bfdfd2` `#53999d` `#f6b3a0` `#f1837b` `#eb687b` `#f2a7b7` |
| `colorblind` | 色觉友好 | `#0072b2` `#d55e00` `#009e73` `#e69f00` `#56b4e9` `#cc79a7` `#f0e442` `#000000` |

```python
print(viz.available_languages())  # ['en', 'zh']
print(viz.available_palettes())   # ['dawn', 'autumn', 'ggstyle', 'ocean', 'colorblind']
viz.set_language("zh")            # 接受 zh、zh-cn、chinese、中文等写法
viz.set_palette("colorblind")
```

- 默认语言为英文，默认配色为 `dawn`。
- 同一图件、同一份 Dashboard HTML 不混排语言；切换语言后应重新绘制。
- 主题数超过分类色数时，配色模块在 CIELAB 空间按感知距离扩展颜色。
- `colorblind` 采用 Okabe-Ito 分类色、单调节顺序蓝与蓝红发散色带，适合色觉差异读者和灰度打印复核。
- `title=None` 时，显式传入的 `caption` 仍会显示。

## 五、出版导出与版面审计

`tbci.viz` 提供按期刊成品尺寸导出、版面审计与多格式输出能力，绘制时按需加载，不增加基础导入依赖。

```python
import tbci.viz as viz

print(viz.available_journals())
print(viz.journal_spec("nature"))
result = viz.export_figure(
    viz.term_barchart(model, topic=0),
    "output/topic0",
    formats=["pdf", "svg", "png"],
    journal="nature",
    column="single",
    grayscale_preview=True,
)
print(result.verdict, result.paths, result.issues)
```

| 接口 | 说明 |
|---|---|
| `available_journals()` | 返回 `general`、`nature`、`science`、`ieee`、`elsevier`、`pnas` 与 `chinese` |
| `journal_spec(name)` | 返回单双栏宽度、最小字号、推荐分辨率、矢量格式与字体 |
| `audit_figure(fig, journal=None)` | 检查缺字、字号下限、文字裁切、刻度重叠、三维轴、双轴与色条缺失 |
| `export_figure(target, basename, ...)` | 支持 `pdf`、`svg`、`eps`、`png`、`tif`，拒绝 JPEG，默认 300 dpi |
| `ExportResult` | 包含输出路径、审计问题、等级与成品尺寸 |

- 传入 `column="single"` 或 `"double"` 时按期刊栏宽等比缩放；显式传入 `size_inches` 时保持精确成品尺寸并关闭紧边界裁切。
- 矢量输出在 PDF 与 PS 中设置 `fonttype=42`，SVG 保存时自动把数值字重转换为名称并保留可编辑文字。
- `audit=True` 且 `strict=True` 时，审计等级为 `FAIL` 会抛出 `RuntimeError`；可设 `strict=False` 读取结果后自行处理。
- `grayscale_preview=True` 时额外输出 `_grayscale.png`，用于复核不依赖颜色区分的可读性。
- 健康度图的低质量与近重复主题柱使用斜线与点状填充，文档地图为不同主题分配不同点形。

## 六、Dashboard

`viz.Dashboard` 输出学术论文式图版，包含运行信息、目录、12 列图网格、图编号与短图注。`to_html()` 生成单文件 HTML，`to_png()` 沿用同一套主题与标题层级，`to_frame()` 返回与图面板一致的数据表。缺失面板在文末折叠列出原因。

```python
board = viz.dashboard(
    model,
    title="LDA 诊断图版",
    subtitle="模板数据 · K=4",
    panels=[viz.topic_health(model), viz.topic_similarity(model)],
)
board.to_html("output/lda_dashboard.html")
board.to_png("output/lda_dashboard.png")
```

## 七、K 寻优与交叉验证

```python
import tbci
import tbci.select as select
import tbci.validation as validation
import tbci.viz as viz

rows = select.search_k(docs, [2, 3], model="lda", held_out=docs[:8], iters=30)
fig_k = viz.search_k(rows)
fig_k.to_png("output/search_k.png")

cv = validation.cross_validate(
    lambda seed_fold: tbci.LDA(2, seed=seed_fold),
    docs, folds=3, seed=13, fit_kwargs={"iters": 30},
    coherence_type="u_mass", topn=6,
)
fig_cv = viz.plot_cv(cv)
fig_cv.to_png("output/crossval.png")
```

- `search_k` 内置 `lda` 与 `stm`；其他模型通过 `fit=(k, seed)` 传入。
- `make_folds` 支持 `kfold`、`grouped` 与 `temporal` 三种划分。
- 监督模型交叉验证返回折外 RMSE、MAE、R²、校准斜率与截距；主题模型返回留出困惑度、折内一致性与排他性。

## 八、文档地图投影

`DocumentMap` 接受三种坐标来源：

- 直接传入 `D × 2` 坐标时原样保留，不旋转也不中心化；
- 传入 `D × d` 嵌入并使用 `method="pca"`、`"umap"`、`"tsne"` 投影，或传入 `projection=callable`；
- 不传入嵌入时，对 `doc_topic` 做 CLR 变换后取前两主成分。

PCA 由 NumPy 实现；UMAP 与 t-SNE 仅在显式选择时按需导入，缺失时给出安装提示。UMAP 0.6存在两套内部近邻与距离计算接口，本包检测到 `compatibility_layout` 参数时固定为0.5兼容管线，使0.5与0.6保持一致嵌入行为且不产生兼容性警告。UMAP 与 t-SNE 图注标明距离非度量，不应据此对簇间距离作定量解释。