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
| `to_png(path)` | matplotlib 静态图，默认 220 dpi |
| `to_pdf(path)` | matplotlib 矢量图，适用于论文 |
| `to_html(path)` | Plotly 交互图或 Dashboard 单文件 HTML |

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
| `dynamic_term_evolution` | DTM、DETM 时变词项分布 | `DTM`、`DETM` |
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

四套配色：

| 名称 | 中文名 | 色值顺序 |
|---|---|---|
| `dawn` | 晨海朝曦 | `#05357d` `#166cae` `#3eaad0` `#9ccee7` `#f4f9ff` `#f6d353` `#ffaa2c` `#f78b15` |
| `autumn` | 秋润流金 | `#05357d` `#166cae` `#3eaad0` `#9ccee7` `#6fbdb9` `#346c9a` |
| `ggstyle` | 秋日编辑器 | `#c72d47` `#ee8a49` `#d7ebce` `#f8efb5` `#6fbdb9` `#346c9a` |
| `ocean` | 海洋清 | `#bfdfd2` `#53999d` `#f6b3a0` `#f1837b` `#eb687b` `#f2a7b7` |

```python
print(viz.available_languages())  # ['en', 'zh']
print(viz.available_palettes())   # ['dawn', 'autumn', 'ggstyle', 'ocean']
viz.set_language("zh")            # 接受 zh、zh-cn、chinese、中文等写法
viz.set_palette("ocean")
```

- 默认语言为英文，默认配色为 `dawn`。
- 同一图件、同一份 Dashboard HTML 不混排语言；切换语言后应重新绘制。
- 主题数超过分类色数时，配色模块在 CIELAB 空间按感知距离扩展颜色。
- `title=None` 时，显式传入的 `caption` 仍会显示。

## 五、Dashboard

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

## 六、K 寻优与交叉验证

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

## 七、文档地图投影

`DocumentMap` 接受三种坐标来源：

- 直接传入 `D × 2` 坐标时原样保留，不旋转也不中心化；
- 传入 `D × d` 嵌入并使用 `method="pca"`、`"umap"`、`"tsne"` 投影，或传入 `projection=callable`；
- 不传入嵌入时，对 `doc_topic` 做 CLR 变换后取前两主成分。

PCA 由 NumPy 实现；UMAP 与 t-SNE 仅在显式选择时按需导入，缺失时给出安装提示。UMAP 与 t-SNE 图注标明距离非度量，不应据此对簇间距离作定量解释。