# 13 个内置主题模型参考

所有模型均以 `tbci.<Model>(num_topics=..., seed=...)` 构造，再调用 `.fit(...)`。固定 `seed` 并记录在方法部分。拟合后先检查收敛与形状，再读取主题。`top_words(n)` 返回每主题前 `n` 个词。

## 共同读取面

| 名称 | 说明 |
|---|---|
| `topic_word` | `K × V` 词项矩阵；嵌套主题模型按时间读取，导出时取时间平均 |
| `doc_topic` | `D × K` 文档主题比例，每行和为 1 |
| `vocabulary` | 长度 `V` 词表 |
| `topic_names` | 长度 `K` 主题名 |
| `doc_names` | 长度 `D` 文档名 |
| `model_family` | `logistic_normal`、`dirichlet` 或 `none` |
| `theta_draws` | 部分模型的 `S × D × K` 抽样 |
| `top_words(n)` | 每主题前 `n` 个词 |
| `save`、`load` | 模型状态保存与读取，沿用格式版本 1 |

## 模型总表

| 模型 | 构造签名关键参数 | 拟合输入 | 关键输出 | 不确定性 |
|---|---|---|---|---|
| `LDA` | `num_topics, alpha_sum=None, beta=0.01, seed=13, sampler='sparse'` | `fit(data, iters=1000, keep_theta_draws=True, num_theta_draws=25)` | `topic_word`、`doc_topic`、`theta_draws` | `dirichlet`，`posterior` |
| `CTM` | `num_topics, sigma_shrink=0.0, seed=13, init='spectral'` | `fit(data, iters=500, convergence_tol=1e-5)` | `topic_word`、`doc_topic`、主题相关结构 | `logistic_normal`，`posterior` |
| `STM` | `num_topics, sigma_shrink=0.0, seed=13, init='spectral'` | `fit(corpus, prevalence=None, prevalence_names=None, content=None, content_names=None, iters=500)` | 主题词、文档主题、流行率系数、内容效应、`eta_mean`、`eta_cov` | `logistic_normal`，`posterior` |
| `KeyATM` | `keywords, num_topics=None, beta=0.01, beta_keyword=0.1, seed=13, estimate_alpha=True` | `fit(data, covariates=None, times=None, timestamps=None, num_states=5, iters=1500)` | 主题词、文档主题、关键词率、协变量与动态流行率 | `dirichlet`，`posterior` |
| `STS` | `num_topics, seed=13, init='spectral'` | `fit(data, sentiment_seed, prevalence=None, prevalence_names=None, iters=30)` | 主题词、主题比例、情感维度与话语差异 | `logistic_normal`，`posterior` |
| `DMR` | `num_topics, beta=0.01, alpha=0.1, seed=13` | `fit(data, features=None, feature_names=None, covariates=None, offset=None, iters=1000)` | 主题词、流行率系数、主题比例 | `dirichlet`，`posterior` |
| `GDMR` | `num_topics, degrees=[...], beta=0.01, sigma=1.0, seed=13` | `fit(data, features=None, metadata_names=None, covariates=None, metadata=None, iters=1000)` | 连续元数据响应曲线、主题词与比例 | `dirichlet`，`posterior` |
| `SAGE` | `num_topics, alpha=0.1, prior='laplace', prior_variance=1.0, seed=13` | `fit(data, groups, group_names=None, iters=1000)` | 分组内容系数、词分布、主题比例 | `dirichlet`，主题比例有后验，词分布为变分点估计 |
| `DTM` | `num_topics, alpha=0.01, chain_variance=0.005, obs_variance=0.5, seed=13` | `fit(data, times, iters=20)` | 时间片主题词、文档主题、漂移 | `none`，无主题比例后验 |
| `DETM` | `num_topics, delta=0.005, hidden_size=800, seed=13` | `fit(data, word_embeddings, vocabulary, times=None, timestamps=None, iters=100)` | 时变词分布、动态主题比例 | `none`，无主题比例后验 |
| `TopicsOverTime` | `num_topics, alpha=None, beta=0.1, seed=13` | `fit(data, times=None, timestamps=None, iters=1000)` | 主题时间趋势、峰值、均值 | `none`，无主题比例后验 |
| `Scholar` | `num_topics, covariates=None, content=None, interactions=False, hidden_size=100, seed=13` | `fit(data, covariates=None, labels=None, content=None, iters=None)` | 嵌入主题词、协变量与内容效应 | `none`，无主题比例后验 |
| `SupervisedLDA` | `num_topics, alpha=0.1, seed=13, inference='variational'` | `fit(data, y, iters=25, var_iters=15)` | 主题词、文档主题、监督系数与常数 | `dirichlet`，`posterior` |

## 模型专属输出与读法

- `LDA`：最简基线。先检查主题健康度与相似度；主题数 `K` 是研究粒度，不由单个指标自动决定。
- `CTM`：主题之间允许相关。主题相关矩阵用于判断主题是否高度重叠，高相关主题应考虑合并或重新解释。
- `STM`：`prevalence` 为文档级协变量矩阵，`prevalence_names` 为列名；`one_hot`、`spline`、`interaction` 可构造设计矩阵。内容协变量 `content` 用于检验词项差异，不替代流行率协变量。
- `KeyATM`：`keywords` 是字典，键为主题名或主题编号，值为关键词列表；关键词锚定已知主题。没有时间输入时不要读取时间属性。
- `STS`：`sentiment_seed` 为文档级情感种子；输出主题流行率与情感话语两个维度，解读时区分主题比例变化和情感措辞变化。
- `DMR`：`features` 为离散或连续设计矩阵；`offset` 用于暴露偏移。效应解释要结合链接函数与基准水平。
- `GDMR`：`degrees` 指定连续元数据每个维度的样条自由度；响应曲线用于描述形状，不直接等同于因果效应。
- `SAGE`：`groups` 标记文档所属分组；输出分组内容差异与措辞变化，适合比较同一主题在不同群体的用词。
- `DTM`、`DETM`、`TopicsOverTime`：都涉及时间。`DTM` 对离散时间片建模，`DETM` 还需要外部词嵌入，`TopicsOverTime` 适合连续时间流行率。三者无内置主题比例后验，需要区间时传 `external_draws`。
- `Scholar`：需要协变量或内容变量与嵌入输入；适合嵌入正则化主题表示，无内置主题比例后验。
- `SupervisedLDA`：`y` 为文档级监督结局；系数的解释依赖结局尺度与验证设计。

## 拟合后的最小检查清单

1. 检查 `topic_word.shape == (K, V)` 与 `doc_topic.shape == (D, K)`。
2. 检查 `doc_topic` 行和接近 1 且没有 NaN。
3. 检查收敛记录与迭代是否足够；有 `converged`、`early_stopped` 时显式读取。
4. 查看 `top_words(10)` 与代表文档；主题命名由研究者完成。
5. 运行 `tbci.viz.topic_health` 或 `tbci.viz.coherence_frontier` 检查空主题、重复主题与一致性。
6. 需要区间时先调用 `causal.extract` 看 `uncertainty`，不要从 `model_family` 以外的假设置信带。
7. 结果导出用 `tbci.export.export_model`，保留主题词、文档主题与全精度矩阵。