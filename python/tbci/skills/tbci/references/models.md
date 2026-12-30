# 内置与扩展主题模型参考

所有模型均以 `tbci.<Model>(num_topics=..., seed=...)` 构造，再调用 `.fit(...)`。应固定 `seed` 并在方法部分报告。拟合后先检查收敛状态与矩阵形状，再读取主题结果。`top_words(n)` 返回每个主题的前 `n` 个词项。

## 公共结果属性

| 名称 | 说明 |
|---|---|
| `topic_word` | `K × V` 主题-词项矩阵；嵌套主题模型按时间读取，导出时取时间平均 |
| `doc_topic` | `D × K` 文档-主题比例，每行和为 1 |
| `vocabulary` | 长度 `V` 的词表 |
| `topic_names` | 长度 `K` 的主题名 |
| `doc_names` | 长度 `D` 的文档名 |
| `model_family` | `logistic_normal`、`dirichlet` 或 `none` |
| `theta_draws` | 部分模型的 `S × D × K` 后验抽样 |
| `top_words(n)` | 每个主题的前 `n` 个词项 |
| `save`、`load` | 模型状态保存与读取，沿用格式版本 1 |

## 模型总表

| 模型 | 构造签名关键参数 | 拟合输入 | 关键输出 | 不确定性 |
|---|---|---|---|---|
| `LDA` | `num_topics, alpha_sum=None, beta=0.01, seed=13, sampler='sparse'` | `fit(data, iters=1000, keep_theta_draws=True, num_theta_draws=25)` | `topic_word`、`doc_topic`、`theta_draws` | `dirichlet`，`posterior` |
| `CTM` | `num_topics, sigma_shrink=0.0, seed=13, init='spectral'` | `fit(data, iters=500, convergence_tol=1e-5)` | `topic_word`、`doc_topic`、主题相关结构 | `logistic_normal`，`posterior` |
| `STM` | `num_topics, sigma_shrink=0.0, seed=13, init='spectral'` | `fit(corpus, prevalence=None, prevalence_names=None, content=None, content_names=None, iters=500)` | 主题-词项分布、文档-主题分布、流行率系数、内容效应、`eta_mean`、`eta_cov` | `logistic_normal`，`posterior` |
| `KeyATM` | `keywords, num_topics=None, beta=0.01, beta_keyword=0.1, seed=13, estimate_alpha=True` | `fit(data, covariates=None, times=None, timestamps=None, num_states=5, iters=1500)` | 主题-词项分布、文档-主题分布、关键词率、协变量与动态流行率 | `dirichlet`，`posterior` |
| `STS` | `num_topics, seed=13, init='spectral'` | `fit(data, sentiment_seed, prevalence=None, prevalence_names=None, iters=30)` | 主题-词项分布、主题比例、情感维度与话语差异 | `logistic_normal`，`posterior` |
| `DMR` | `num_topics, beta=0.01, alpha=0.1, seed=13` | `fit(data, features=None, feature_names=None, covariates=None, offset=None, iters=1000)` | 主题-词项分布、流行率系数、主题比例 | `dirichlet`，`posterior` |
| `GDMR` | `num_topics, degrees=[...], beta=0.01, sigma=1.0, seed=13` | `fit(data, features=None, metadata_names=None, covariates=None, metadata=None, iters=1000)` | 连续元数据响应曲线、主题-词项分布与主题比例 | `dirichlet`，`posterior` |
| `SAGE` | `num_topics, alpha=0.1, prior='laplace', prior_variance=1.0, seed=13` | `fit(data, groups, group_names=None, iters=1000)` | 分组内容系数、词项分布、主题比例 | `dirichlet`，主题比例有后验抽样，词项分布为变分点估计 |
| `DTM` | `num_topics, alpha=0.01, chain_variance=0.005, obs_variance=0.5, seed=13` | `fit(data, times, iters=20)` | 时间片主题-词项分布、文档-主题分布、漂移 | `none`，无主题比例后验抽样 |
| `DETM` | `num_topics, delta=0.005, hidden_size=800, seed=13` | `fit(data, word_embeddings, vocabulary, times=None, timestamps=None, iters=100)` | 时变词项分布、动态主题比例 | `none`，无主题比例后验抽样 |
| `TopicsOverTime` | `num_topics, alpha=None, beta=0.1, seed=13` | `fit(data, times=None, timestamps=None, iters=1000)` | 主题时间趋势、峰值、均值 | `none`，无主题比例后验抽样 |
| `Scholar` | `num_topics, covariates=None, content=None, interactions=False, hidden_size=100, seed=13` | `fit(data, covariates=None, labels=None, content=None, iters=None)` | 嵌入主题-词项分布、协变量与内容效应 | `none`，无主题比例后验抽样 |
| `SupervisedLDA` | `num_topics, alpha=0.1, seed=13, inference='variational'` | `fit(data, y, iters=25, var_iters=15)` | 主题-词项分布、文档-主题分布、监督系数与常数 | `dirichlet`，`posterior` |

## 模型专属输出与解释

- `LDA`：最简基线模型。先检查主题健康度与相似度；主题数 `K` 是研究粒度选择，不应由单一指标决定。
- `CTM`：允许主题之间存在相关性。主题相关矩阵用于判断主题是否高度重叠，高相关主题应考虑合并或重新解释。
- `STM`：`prevalence` 为文档级协变量矩阵，`prevalence_names` 为列名；`one_hot`、`spline` 与 `interaction` 可构造设计矩阵。内容协变量 `content` 用于检验词项差异，不能替代流行率协变量。
- `KeyATM`：`keywords` 为字典，键为主题名或主题编号，值为关键词列表；关键词用于锚定已知主题。未传入时间输入时不应读取时间属性。
- `STS`：`sentiment_seed` 为文档级情感种子；输出主题流行率与情感话语两个维度，解释时应区分主题比例变化与情感措辞变化。
- `DMR`：`features` 为离散或连续设计矩阵；`offset` 用于暴露偏移。效应解释应结合链接函数与基准水平。
- `GDMR`：`degrees` 指定连续元数据每个维度的样条自由度；响应曲线用于描述分布形状，不直接等同于因果效应。
- `SAGE`：`groups` 标记文档所属分组；输出分组内容差异与措辞变化，适用于比较同一主题在不同群体中的用词差异。
- `DTM`、`DETM`、`TopicsOverTime`：均涉及时间结构。`DTM` 对离散时间片建模，`DETM` 还需要外部词嵌入，`TopicsOverTime` 适用于连续时间流行率。三者不提供内置主题比例后验抽样，需要区间估计时应传入 `external_draws`。
- `Scholar`：需要协变量或内容变量与嵌入输入，适用于嵌入正则化主题表示，不提供内置主题比例后验抽样。
- `SupervisedLDA`：`y` 为文档级监督结局；系数解释依赖结局尺度与验证设计。

## 拟合后的最小检查清单

1. 检查 `topic_word.shape == (K, V)` 与 `doc_topic.shape == (D, K)`。
2. 检查 `doc_topic` 行和接近 1 且不存在 NaN。
3. 检查收敛记录与迭代次数；存在 `converged` 或 `early_stopped` 字段时应显式读取。
4. 查看 `top_words(10)` 与代表文档；主题命名由研究者完成。
5. 使用 `tbci.viz.topic_health` 或 `tbci.viz.coherence_frontier` 检查空主题、重复主题与一致性。
6. 需要区间估计时，先调用 `causal.extract` 检查 `uncertainty`，不得根据 `model_family` 之外的假设生成置信带。
7. 结果导出使用 `tbci.export.export_model`，保留主题-词项分布、文档-主题分布与全精度矩阵。
## 扩展主题模型 `tbci.topics`

`tbci.topics` 与顶层 `tbci` 导出 40 个扩展模型。Rust 模型接受 `Corpus` 或原始 token 列表，接受 `Corpus` 的模型可复用 `from_dataframe` 的分片流式语料构建。常用构造函数签名与输入如下：

| 模型 | 构造函数关键参数 | 拟合输入 | 备注 |
|---|---|---|---|
| `OnlineLDA` | `num_topics, batch_size=256, inner_iters=100` | `fit(data, iters=100, progress=None)` | 支持 `partial_fit` 增量拟合 |
| `ProdLDA` | `num_topics, hidden_size=100, batch_size=200` | `fit(data, iters=None, progress=None)` | 变分自编码主题模型 |
| `HDP` | `alpha=0.1, gamma=0.1, beta=0.01` | `fit(data, iters=150)` | 自动推断主题数 |
| `NMF` | `num_topics, beta_loss='frobenius', init='nndsvd'` | `fit(data, iters=None)` | 确定性矩阵分解 |
| `AnchorLDA` | `num_topics, recover='kl', min_count=5` | `fit(data, iters=None, progress=None)` | 锚词谱方法，纯 Python 与 NumPy |
| `PolylingualLDA` | `num_topics, iters=1000` | `fit([lang_a_docs, lang_b_docs], progress=None)` | 多语言对齐文档元组 |
| `MGLDA` | `num_global_topics, num_local_topics` | `fit(doc_sentences, progress=None)` | 输入为文档到句子的嵌套列表 |
| `TopicalNGrams` | `num_topics, min_count=1` | `fit(data, progress=None)` | 短语与词项联合建模 |
| `TensorLDA` | `num_topics, n_iter_train=100, batch_size=10` | `fit(data, iters=None, progress=None)` | 在线张量分解主题模型 |
| `RTM` | `num_topics, inference='variational'` | `fit(data, links, progress=None)` | 文档对关系链接 |
| `FactorialLDA` | `factor_sizes, seed=13` | `fit(data, iters=2000, progress=None)` | 多因子稀疏主题 |
| `AuthorTopic` | `num_topics, beta=0.01` | `fit(data, authors, progress=None)` | `authors` 为每文档作者列表的列表 |
| `AuthorRecipientTopic` | `num_topics, beta=0.1, seed=13` | `fit(data, authors=..., recipients=..., progress=None)` | 寄件人与收件人对联合条件 |
| `SITS` | `num_topics, min_shift_tokens=5` | `fit(data, speakers=..., conversations=..., progress=None)` | 会话级主题分割 |
| `ART` | `num_topics, seed=13` | `fit(data, authors=..., recipients=..., progress=None)` | 作者与收件人主题模型 |
| `SeededLDA` | `seed_words, residual=0, sampler='sparse'` | `fit(data, progress=None)` | 种子词引导 |
| `GuidedNMF` | `num_topics, seed_words, guidance=3.0` | `fit(data, iters=None)` | 种子词引导非负矩阵分解 |
| `LabeledLDA` | `alpha=0.1, beta=0.01` | `fit(data, labels, iters=1000, progress=None)` | `labels` 为每文档标签列表 |
| `DiscLDA` | `k_class, k_shared` | `fit(data, y, iters=None, progress=None)` | 文档级类别标签 |
| `GSDMM` | `num_topics, alpha=0.1, beta=0.1` | `fit(data, iters=30, progress=None)` | 短文本聚类，硬分配读取 `doc_cluster` |
| `PT` | `num_topics, num_pseudo=100` | `fit(data, iters=1000, progress=None)` | 伪文档短文本主题模型 |
| `BTM` | `num_topics, window=15` | `fit(data, iters=None, progress=None)` | 词对共现主题模型 |
| `PA` | `num_super, num_sub` | `fit(data, iters=1000, progress=None)` | Pachinko Allocation 层级主题 |
| `ETM` | `num_topics, hidden_size=800` | `fit(data, word_embeddings, vocabulary, progress=None)` | 需要词嵌入与词表 |
| `GaussianLDA` | `num_topics, kappa=0.1` | `fit(data, word_embeddings, vocabulary, progress=None)` | 高斯词嵌入主题模型 |
| `KeyNMF` | `num_topics, top_n=25` | `fit(data, doc_embeddings, word_embeddings=..., vocabulary=...)` | 需要文档与词嵌入 |
| `FASTopic` | `num_topics, lr=0.002` | `fit(data, doc_embeddings, progress=None)` | 最优传输主题模型 |
| `CombinedTM` | `num_topics, hidden_size=100` | `fit(data, doc_embeddings, iters=None)` | 词袋与文档嵌入联合编码 |
| `ZeroShotTM` | `num_topics, hidden_size=100` | `fit(data, doc_embeddings, iters=None)` | 仅文档嵌入编码 |
| `InfoCTM` | `num_topics, languages=None` | `fit(data_a, data_b, dictionary=..., embeddings_a=..., embeddings_b=..., progress=None)` | 双语言跨语言主题模型 |
| `BERTopic` | `n_components=5, min_cluster_size=15, reducer='umap'` | `fit(data, doc_embeddings)` | 经典无监督聚类主题流程，`topic_word` 为 c-TF-IDF |
| `Top2Vec` | `n_components=5, min_cluster_size=15` | `fit(data, doc_embeddings, word_embeddings=None, vocabulary=None)` | `doc_topic` 为距离软成员，`topic_word` 为 c-TF-IDF |
| `SemanticSignalSeparation` | `num_topics, iters=200` | `fit(data, doc_embeddings, vocab_embeddings, vocabulary=None)` | `doc_topic` 为 ICA 正极方向的非负行归一化，`source_scores` 保留符号 |
| `TopicGPT` | `backend=callable, model=None, assignment='hard'` | `fit(data)` | 仅 `assignment='soft'` 时 `doc_topic` 为行归一化软分布，`topic_word` 为 c-TF-IDF |
| `MTM` | `num_topics, alpha=None, beta=0.01, iters=100, seed=13` | `fit(data, iters=None, progress=None)` | 多词项短文本主题模型，按相邻词对构成多词项后做坍缩吉布斯采样 |
| `RollingLDA` | `num_topics, memory_chunks=1, vocab_abs=1, vocab_fallback=0` | `fit(data, times=None, timestamps=None, chunks=None, num_chunks=None, progress=None)` | 固定主题编号的滚动时间块更新，`chunk_info` 记录每块词表与 memory 文档数 |
| `ECRTM` | `num_topics, hidden_size=200, iters=100, dropout=0.0, backend="rust", device="auto"` | `fit(data, epochs=None, progress=None)` | 嵌入聚类正则神经主题模型，默认 Rust 多核训练 |
| `TSCTM` | `num_topics, hidden_size=200, temperature=0.5, weight_contrast=0.1` | `fit(data, epochs=None, progress=None)` | 短文本主题语义对比学习神经主题模型 |
| `DecTM` | `num_topics, hidden_size=200, dropout=0.4` | `fit(data, epochs=None, progress=None)` | 长尾语料因果干预神经主题模型 |
| `CFDTM` | `num_topics, hidden_size=200, eta_hidden_size=100, eta_nlayers=3, delta=0.0` | `fit(data, times=None, timestamps=None, epochs=None, progress=None)` | 链式无关动态神经主题模型，读取 `topic_word_over_time` 获得 `T × K × V` 分布 |

神经主题模型 `ProdLDA`、`ETM`、`DETM`、`CombinedTM`、`ZeroShotTM`、`InfoCTM`、`FASTopic`、`ECRTM`、`TSCTM`、`DecTM`、`CFDTM` 均支持 `backend="rust"` 默认后端与 `backend="torch"` 可选 PyTorch 后端，`device` 默认 `auto` 并解析为 CUDA、MPS 或 CPU；torch 在拟合时才导入。`MTM`、`RollingLDA` 与神经模型均输出行归一化的 `topic_word` 与 `doc_topic`，随机种子固定时结果可复现。可视化与结果检查沿用 `tbci.viz` 与 `tbci.export`。`tbci.viz.capabilities(model)` 对 `BERTopic`、`Top2Vec` 与 `TopicGPT` 将 `prob_simplex_words` 设为 `False` 并将词权重标签显示为 c-TF-IDF，对 `GSDMM` 与 `TopicGPT` 标记 `hard_cluster`。需要嵌入但核心包仅依赖 NumPy，调用方需自备嵌入矩阵或通过外部适配器生成。

